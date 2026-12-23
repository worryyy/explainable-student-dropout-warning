"""Read, validate, partition and split the raw student dataset.

No preprocessing is fitted here: this module only establishes the immutable
data contract (raw schema, stage groups, encoding groups and the stratified
hold-out split).  All learned preprocessing lives inside model Pipelines.
"""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    BINARY_COLS,
    CV_STD_DDOF,
    DATA_PATH,
    ENCODING_KEYS,
    ENCODING_METHODS,
    EXPECTED_ENCODING_COUNTS,
    EXPECTED_N_COLUMNS_RAW,
    EXPECTED_N_FEATURES,
    EXPECTED_N_SAMPLES,
    EXPECTED_STAGE_COUNTS,
    EXPECTED_SUBSET_COUNTS,
    EXPECTED_TARGET_COUNTS,
    EXPECTED_TEST_CLASS_COUNTS,
    EXPECTED_TEST_SIZE,
    EXPECTED_TRAIN_CLASS_COUNTS,
    EXPECTED_TRAIN_SIZE,
    FIN_MACRO_COLS,
    NOMINAL_COLS,
    NUMERIC_COLS,
    RANDOM_STATE,
    SEM1_MARKER,
    SEM2_MARKER,
    STAGE_COMPONENTS,
    STAGE_ORDER,
    TARGET_COLUMN,
    TARGET_LABELS,
    TARGET_TO_INDEX,
    TEST_SIZE,
)

_DELIMITER_CANDIDATES: tuple[str, ...] = (";", ",")
_DELIMITER_SAMPLE_LINES: int = 25
_BINARY_DOMAIN: frozenset[float] = frozenset({0.0, 1.0})
_BINARY_TOLERANCE: float = 1e-12


@dataclass(frozen=True)
class PreparedDataset:
    """Validated full dataset with its locked feature partitions."""

    features: pd.DataFrame
    target: np.ndarray
    feature_names: tuple[str, ...]
    stage_groups: dict[str, tuple[str, ...]]
    encoding_groups: dict[str, tuple[str, ...]]
    feature_records: tuple[dict[str, Any], ...]
    target_counts: tuple[int, ...]
    delimiter: str
    raw_sha256: str
    n_samples: int
    n_features: int
    n_missing: int
    n_duplicate_rows: int


@dataclass(frozen=True)
class DatasetSplits:
    """Fixed stratified 8:2 train/test split with original row indices."""

    train_indices: np.ndarray
    test_indices: np.ndarray
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray


def _consistent_csv_width(text: str, delimiter: str) -> int | None:
    """Return the CSV width when sample rows agree, otherwise ``None``."""

    lines = [line for line in text.splitlines() if line.strip()]
    sample = lines[:_DELIMITER_SAMPLE_LINES]
    if len(sample) < 2:
        return None
    rows = list(csv.reader(sample, delimiter=delimiter))
    width = len(rows[0])
    if width <= 1 or any(len(row) != width for row in rows):
        return None
    return width


def detect_delimiter(raw_bytes: bytes) -> str:
    """Detect a semicolon or comma delimiter using consistent CSV widths."""

    text = raw_bytes.decode("utf-8-sig")
    candidates: list[tuple[int, str]] = []
    for delimiter in _DELIMITER_CANDIDATES:
        width = _consistent_csv_width(text, delimiter)
        if width is not None:
            candidates.append((width, delimiter))
    if not candidates:
        raise ValueError("Could not detect a consistent ';' or ',' delimiter.")
    # A valid candidate must yield the full table width; for ambiguous samples
    # prefer the delimiter that produces more fields (then the fixed order).
    return max(candidates, key=lambda item: (item[0], -_DELIMITER_CANDIDATES.index(item[1])))[1]


def _derive_stage_groups(feature_names: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Derive and strictly validate the four mutually exclusive stage groups."""

    sem1 = tuple(col for col in feature_names if SEM1_MARKER in col)
    sem2 = tuple(col for col in feature_names if SEM2_MARKER in col)
    fin_set = set(FIN_MACRO_COLS)
    assert fin_set.issubset(feature_names), "A locked financial/macro column is missing."
    fin = tuple(FIN_MACRO_COLS)
    used = set(sem1) | set(sem2) | fin_set
    entry = tuple(col for col in feature_names if col not in used)

    stage_groups: dict[str, tuple[str, ...]] = {
        "ENTRY_STRICT": entry,
        "FIN_MACRO": fin,
        "SEM1": sem1,
        "SEM2": sem2,
    }
    for group_name, group in stage_groups.items():
        assert len(group) == EXPECTED_STAGE_COUNTS[group_name], (
            f"{group_name}: expected {EXPECTED_STAGE_COUNTS[group_name]} columns, "
            f"found {len(group)}."
        )

    flattened = [col for group in stage_groups.values() for col in group]
    assert len(flattened) == len(set(flattened)) == len(feature_names)
    assert set(flattened) == set(feature_names)
    assert len(sem1) == 6 and all(SEM1_MARKER in col for col in sem1)
    assert len(sem2) == 6 and all(SEM2_MARKER in col for col in sem2)
    return stage_groups


def _derive_encoding_groups(
    features: pd.DataFrame,
    feature_names: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    """Validate the nominal/binary/numeric partition against the raw values."""

    configured_groups: dict[str, tuple[str, ...]] = {
        "NOMINAL": NOMINAL_COLS,
        "BINARY": BINARY_COLS,
        "NUMERIC": NUMERIC_COLS,
    }
    groups: dict[str, tuple[str, ...]] = {}
    for key in ENCODING_KEYS:
        configured = configured_groups[key]
        configured_set = set(configured)
        assert len(configured_set) == len(configured), f"Duplicate {key} column in config."
        assert configured_set.issubset(feature_names), (
            f"Configured {key} column not present after stripping headers."
        )
        ordered = tuple(col for col in feature_names if col in configured_set)
        assert set(ordered) == configured_set
        assert len(ordered) == EXPECTED_ENCODING_COUNTS[key], (
            f"{key}: expected {EXPECTED_ENCODING_COUNTS[key]} columns, found {len(ordered)}."
        )
        groups[key] = ordered

    flattened = [col for group in groups.values() for col in group]
    assert len(flattened) == len(set(flattened)) == len(feature_names)
    assert set(flattened) == set(feature_names)

    for col in groups["BINARY"]:
        values = features[col].dropna().to_numpy(dtype=np.float64)
        assert np.all(np.isin(values, np.fromiter(_BINARY_DOMAIN, dtype=np.float64)))
        assert np.all(np.abs(values - np.round(values)) <= _BINARY_TOLERANCE), (
            f"Binary column {col!r} contains non-integer values."
        )
        assert features[col].nunique(dropna=True) >= 1
    for col in groups["NOMINAL"]:
        values = features[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(values)), f"Nominal column {col!r} is non-finite."
    for col in groups["NUMERIC"]:
        values = features[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(values)), f"Numeric column {col!r} is non-finite."
    return groups


def _build_feature_records(
    features: pd.DataFrame,
    feature_names: tuple[str, ...],
    stage_groups: dict[str, tuple[str, ...]],
    encoding_groups: dict[str, tuple[str, ...]],
) -> tuple[dict[str, Any], ...]:
    """Build the auditable, feature-level dictionary stored in metrics.json."""

    stage_lookup = {col: group for group, cols in stage_groups.items() for col in cols}
    encoding_lookup = {
        col: key for key, cols in encoding_groups.items() for col in cols
    }
    records: list[dict[str, Any]] = []
    for index, col in enumerate(feature_names, start=1):
        encoding_key = encoding_lookup[col]
        record: dict[str, Any] = {
            "index": index,
            "raw_name": col,
            "stage_group": stage_lookup[col],
            "unique_count": int(features[col].nunique(dropna=True)),
            "encoding": encoding_key,
            "encoding_method": ENCODING_METHODS[encoding_key],
            "dtype": str(features[col].dtype),
        }
        if encoding_key == "BINARY":
            record["observed_values"] = sorted(
                int(value) for value in features[col].dropna().unique().tolist()
            )
        records.append(record)
    assert len(records) == EXPECTED_N_FEATURES
    return tuple(records)


def load_dataset(data_path: Path = DATA_PATH) -> PreparedDataset:
    """Read raw CSV, strip headers and enforce every data-contract assertion."""

    raw_bytes = data_path.read_bytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    delimiter = detect_delimiter(raw_bytes)
    frame = pd.read_csv(io.BytesIO(raw_bytes), sep=delimiter, encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()

    assert frame.columns.is_unique, "Duplicate column names after stripping headers."
    assert TARGET_COLUMN in frame.columns, "Target column is missing."
    assert len(frame.columns) == EXPECTED_N_COLUMNS_RAW
    assert len(frame) == EXPECTED_N_SAMPLES
    n_missing = int(frame.isna().sum().sum())
    n_duplicate_rows = int(frame.duplicated().sum())
    assert n_missing == 0, f"Expected zero missing values, found {n_missing}."
    assert n_duplicate_rows == 0, f"Expected zero duplicate rows, found {n_duplicate_rows}."
    assert list(frame[TARGET_COLUMN].value_counts().loc[list(TARGET_LABELS)].astype(int)) == list(
        EXPECTED_TARGET_COUNTS
    ), "Target labels or class counts do not match the locked contract."
    assert set(frame[TARGET_COLUMN].unique()) == set(TARGET_LABELS)

    feature_names = tuple(col for col in frame.columns if col != TARGET_COLUMN)
    assert len(feature_names) == EXPECTED_N_FEATURES
    features = frame.loc[:, feature_names].copy()
    for col in feature_names:
        assert pd.api.types.is_numeric_dtype(features[col].dtype), (
            f"Feature {col!r} is not numeric."
        )
    assert np.all(np.isfinite(features.to_numpy(dtype=np.float64)))
    target = frame[TARGET_COLUMN].map(TARGET_TO_INDEX)
    assert target.notna().all()
    target_array = target.astype(np.int64).to_numpy()
    assert np.bincount(target_array, minlength=len(TARGET_LABELS)).tolist() == list(
        EXPECTED_TARGET_COUNTS
    )

    stage_groups = _derive_stage_groups(feature_names)
    encoding_groups = _derive_encoding_groups(features, feature_names)
    feature_records = _build_feature_records(
        features, feature_names, stage_groups, encoding_groups
    )

    # Pre-registered subset counts must be derivable from the locked groups.
    subsets = make_feature_subsets(feature_names, stage_groups)
    assert {stage: len(cols) for stage, cols in subsets.items()} == EXPECTED_SUBSET_COUNTS

    return PreparedDataset(
        features=features,
        target=target_array,
        feature_names=feature_names,
        stage_groups=stage_groups,
        encoding_groups=encoding_groups,
        feature_records=feature_records,
        target_counts=tuple(EXPECTED_TARGET_COUNTS),
        delimiter=delimiter,
        raw_sha256=raw_sha256,
        n_samples=len(frame),
        n_features=len(feature_names),
        n_missing=n_missing,
        n_duplicate_rows=n_duplicate_rows,
    )


def make_feature_subsets(
    feature_names: tuple[str, ...],
    stage_groups: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    """Construct the five locked feature subsets in original column order."""

    subsets: dict[str, tuple[str, ...]] = {}
    for stage in STAGE_ORDER:
        selected = set().union(*(set(stage_groups[name]) for name in STAGE_COMPONENTS[stage]))
        ordered = tuple(col for col in feature_names if col in selected)
        assert len(ordered) == EXPECTED_SUBSET_COUNTS[stage]
        subsets[stage] = ordered
    assert subsets["A0"] == stage_groups["ENTRY_STRICT"]
    assert set(subsets["B1"]) == set(subsets["A1"]) | set(stage_groups["SEM1"])
    assert subsets["C"] == feature_names
    return subsets


def split_dataset(dataset: PreparedDataset) -> DatasetSplits:
    """Create the fixed stratified 8:2 split without touching test for fitting."""

    all_indices = np.arange(dataset.n_samples, dtype=np.int64)
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=dataset.target,
    )
    train_indices = np.sort(train_indices.astype(np.int64))
    test_indices = np.sort(test_indices.astype(np.int64))

    assert len(train_indices) == EXPECTED_TRAIN_SIZE
    assert len(test_indices) == EXPECTED_TEST_SIZE
    assert np.intersect1d(train_indices, test_indices).size == 0
    assert np.array_equal(
        np.sort(np.concatenate([train_indices, test_indices])), all_indices
    )
    train_counts = np.bincount(dataset.target[train_indices], minlength=len(TARGET_LABELS))
    test_counts = np.bincount(dataset.target[test_indices], minlength=len(TARGET_LABELS))
    assert train_counts.tolist() == list(EXPECTED_TRAIN_CLASS_COUNTS)
    assert test_counts.tolist() == list(EXPECTED_TEST_CLASS_COUNTS)
    assert np.array_equal(
        train_counts + test_counts, np.asarray(EXPECTED_TARGET_COUNTS)
    )

    X_train = dataset.features.iloc[train_indices].reset_index(drop=True)
    X_test = dataset.features.iloc[test_indices].reset_index(drop=True)
    y_train = dataset.target[train_indices].copy()
    y_test = dataset.target[test_indices].copy()
    assert len(X_train) == len(y_train) == EXPECTED_TRAIN_SIZE
    assert len(X_test) == len(y_test) == EXPECTED_TEST_SIZE

    return DatasetSplits(
        train_indices=train_indices,
        test_indices=test_indices,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )


def data_contract_metrics(dataset: PreparedDataset) -> dict[str, Any]:
    """Return JSON-ready data-contract facts derived from the validated dataset."""

    return {
        "source_file": f"{DATA_PATH.name}",
        "raw_sha256": dataset.raw_sha256,
        "delimiter": dataset.delimiter,
        "n_samples": dataset.n_samples,
        "n_features": dataset.n_features,
        "n_missing": dataset.n_missing,
        "n_duplicate_rows": dataset.n_duplicate_rows,
        "target_column": TARGET_COLUMN,
        "target_order": list(TARGET_LABELS),
        "target_counts": list(dataset.target_counts),
        "target_proportions": [
            float(count / dataset.n_samples) for count in dataset.target_counts
        ],
        "feature_groups": {
            name: list(cols) for name, cols in dataset.stage_groups.items()
        },
        "feature_group_counts": {
            name: len(cols) for name, cols in dataset.stage_groups.items()
        },
        "encoding_groups": {
            name: list(cols) for name, cols in dataset.encoding_groups.items()
        },
        "encoding_group_counts": {
            name: len(cols) for name, cols in dataset.encoding_groups.items()
        },
        "feature_dictionary": [dict(record) for record in dataset.feature_records],
        "cv_std_ddof": CV_STD_DDOF,
    }

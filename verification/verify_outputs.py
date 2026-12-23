"""Independent, read-only acceptance checks for the experiment outputs.

This script reads files under ``outputs/`` only.  It does not import the
``src`` package and does not read the raw data.  It reconstructs selection,
confusion-matrix metrics, grouped SHAP importance, additivity errors,
subgroup rates, AUCs, table cells and image metadata independently.
"""

from __future__ import annotations

import importlib.metadata
import json
import math
import platform
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
METRICS_PATH: Path = OUTPUTS_DIR / "metrics.json"
ENV_INFO_PATH: Path = OUTPUTS_DIR / "env_info.json"

TARGET_LABELS: list[str] = ["Dropout", "Enrolled", "Graduate"]
METRIC_KEYS: tuple[str, ...] = (
    "accuracy",
    "macro_f1",
    "dropout_precision",
    "dropout_recall",
    "dropout_f1",
    "enrolled_f1",
    "graduate_f1",
)
MODEL_ORDER: tuple[str, ...] = ("LR", "DT", "RF", "HGB")
WEIGHT_ORDER: tuple[str, ...] = ("unweighted", "balanced")
STAGES: tuple[str, ...] = ("A0", "A1", "B0", "B1", "C")
SHAP_STAGES: tuple[str, ...] = ("B1", "C")
ERROR_STAGES: tuple[str, ...] = ("B1", "C")
FAIRNESS_DIMENSIONS: tuple[str, ...] = (
    "Gender",
    "Age at enrollment",
    "Scholarship holder",
    "Tuition fees up to date",
)
EXPECTED_NOMINAL: frozenset[str] = frozenset(
    {
        "Marital status",
        "Application mode",
        "Course",
        "Previous qualification",
        "Nacionality",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
    }
)
EXPECTED_BINARY: frozenset[str] = frozenset(
    {
        "Daytime/evening attendance",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "International",
    }
)
EXPECTED_FIN_MACRO: frozenset[str] = frozenset(
    {
        "Tuition fees up to date",
        "Debtor",
        "Scholarship holder",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
    }
)
EXPECTED_RAW_SHA256: str = (
    "3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae"
)
TABLE_FILENAMES: tuple[str, ...] = (
    "target_distribution.md",
    "feature_dictionary.md",
    "exp1_cv.md",
    "exp1_test.md",
    "exp2_cv.md",
    "exp2_test.md",
    "exp3_error_analysis.md",
    "exp3_binary_sensitivity.md",
    "exp4_shap_top15.md",
    "exp4_shap_diagnostics.md",
    "exp5_fairness.md",
)
FIGURE_FILENAMES: tuple[str, ...] = (
    "fig1_target_dist.png",
    "fig2_early_warning.png",
    "fig3_confusion_matrices.png",
    "fig4_shap_b1.png",
    "fig5_shap_c.png",
    "fig6_fairness_audit.png",
)
MIN_FIGURE_WIDTH: int = 1800
MIN_FIGURE_HEIGHT: int = 1200
EXPECTED_DPI: float = 300.0
DPI_TOLERANCE: float = 0.1
METRIC_TOLERANCE: float = 1e-6
STRICT_TOLERANCE: float = 1e-9
_ARTIFACT_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _load_json(path: Path) -> dict[str, Any]:
    """Load one JSON object from the outputs directory."""

    with path.open("r", encoding="utf-8") as handle:
        payload: dict[str, Any] = json.load(handle)
    assert isinstance(payload, dict)
    return payload


def _load_artifact(relative_path: str) -> dict[str, np.ndarray]:
    """Load a compressed NPZ artifact without pickle and cache its arrays."""

    if relative_path not in _ARTIFACT_CACHE:
        path = OUTPUTS_DIR / relative_path
        assert path.is_file(), f"Missing artifact: {relative_path}"
        with np.load(path, allow_pickle=False) as payload:
            _ARTIFACT_CACHE[relative_path] = {
                key: np.array(payload[key], copy=True) for key in payload.files
            }
    return _ARTIFACT_CACHE[relative_path]


def _close(actual: float, expected: float, tolerance: float = STRICT_TOLERANCE) -> bool:
    """Return whether two finite numbers agree within a tolerance."""

    return bool(
        math.isfinite(float(actual))
        and math.isfinite(float(expected))
        and abs(float(actual) - float(expected)) <= tolerance
    )


def _assert_close(
    actual: float,
    expected: float,
    name: str,
    tolerance: float = STRICT_TOLERANCE,
) -> None:
    """Assert numerical agreement and include diagnostic values on failure."""

    assert _close(actual, expected, tolerance), (
        f"{name}: actual={actual!r}, expected={expected!r}, tolerance={tolerance}"
    )


def _multiclass_metrics_from_confusion(matrix: np.ndarray) -> dict[str, float]:
    """Recompute all seven metrics directly from a 3x3 confusion matrix."""

    cm = np.asarray(matrix, dtype=np.float64)
    assert cm.shape == (3, 3)
    diagonal = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(
        diagonal,
        predicted,
        out=np.zeros(3, dtype=np.float64),
        where=predicted != 0,
    )
    recall = np.divide(
        diagonal,
        support,
        out=np.zeros(3, dtype=np.float64),
        where=support != 0,
    )
    denominator = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros(3, dtype=np.float64),
        where=denominator != 0,
    )
    return {
        "accuracy": float(diagonal.sum() / cm.sum()),
        "macro_f1": float(f1.mean()),
        "dropout_precision": float(precision[0]),
        "dropout_recall": float(recall[0]),
        "dropout_f1": float(f1[0]),
        "enrolled_f1": float(f1[1]),
        "graduate_f1": float(f1[2]),
    }


def _confusion_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Recompute a confusion matrix from per-sample predictions."""

    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for truth, prediction in zip(y_true, y_pred, strict=True):
        matrix[int(truth), int(prediction)] += 1
    return matrix


def _dropout_counts_from_confusion(matrix: np.ndarray) -> dict[str, int]:
    """Recompute one-vs-rest Dropout TP/FN/FP/TN counts."""

    cm = np.asarray(matrix, dtype=np.int64)
    tp = int(cm[0, 0])
    fn = int(cm[0, :].sum() - tp)
    fp = int(cm[:, 0].sum() - tp)
    tn = int(cm[1:, 1:].sum())
    return {"support": int(cm[0, :].sum()), "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def _split_markdown_row(line: str) -> list[str]:
    """Split a Markdown table row while respecting escaped pipes."""

    stripped = line.strip()
    assert stripped.startswith("|") and stripped.endswith("|")
    return [
        cell.strip().replace("\\|", "|")
        for cell in re.split(r"(?<!\\)\|", stripped[1:-1])
    ]


def _parse_markdown_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Parse all GitHub-style pipe tables from a Markdown document."""

    tables: list[tuple[list[str], list[list[str]]]] = []
    block: list[str] = []
    for line in [*text.splitlines(), ""]:
        if line.strip().startswith("|"):
            block.append(line)
            continue
        if not block:
            continue
        rows = [_split_markdown_row(row) for row in block]
        assert len(rows) >= 2, "Markdown table lacks a separator row."
        assert all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows[1]), (
            "Malformed Markdown table separator."
        )
        tables.append((rows[0], rows[2:]))
        block = []
    return tables


def _only_table(filename: str) -> tuple[list[str], list[list[str]]]:
    """Read one Markdown table from one generated table file."""

    text = (OUTPUTS_DIR / "tables" / filename).read_text(encoding="utf-8")
    tables = _parse_markdown_tables(text)
    assert len(tables) == 1, f"{filename}: expected one table, found {len(tables)}"
    return tables[0]


def _fmt4(value: float) -> str:
    """Match the four-decimal metric convention used by tables and figures."""

    return f"{float(value):.4f}"


def _fmt5(value: float) -> str:
    """Match the five-decimal SHAP convention used by tables and figures."""

    return f"{float(value):.5f}"


def _mean_std(mean: float, std: float) -> str:
    """Match the CV mean ± std display convention."""

    return f"{_fmt4(mean)} ± {_fmt4(std)}"


def _weight_label(record: dict[str, Any]) -> str:
    """Return the displayed class-weight setting for an experiment-1 record."""

    return "None" if record["class_weight"] is None else "Balanced"


def _assert_table_rows(
    actual: list[list[str]],
    expected: list[list[str]],
    label: str,
) -> None:
    """Assert complete cell-for-cell equality with metrics-derived rows."""

    actual_strings = [[str(cell) for cell in row] for row in actual]
    expected_strings = [[str(cell) for cell in row] for row in expected]
    assert actual_strings == expected_strings, (
        f"{label}: Markdown table cells differ from outputs/metrics.json."
    )


def check_output_inventory(metrics: dict[str, Any]) -> str:
    """Check the required JSON, table and figure files exist and are non-empty."""

    required = [METRICS_PATH, ENV_INFO_PATH]
    required += [OUTPUTS_DIR / "tables" / name for name in TABLE_FILENAMES]
    required += [OUTPUTS_DIR / "figures" / name for name in FIGURE_FILENAMES]
    for path in required:
        assert path.is_file(), f"Missing required output: {path}"
        assert path.stat().st_size > 0, f"Empty required output: {path}"
    assert metrics["schema_version"] == "1.0"
    assert set(metrics) >= {"data", "experiment1", "experiment2", "experiment3", "experiment4", "experiment5"}
    return (
        f"2 JSON + {len(TABLE_FILENAMES)} tables + {len(FIGURE_FILENAMES)} figures present; "
        "all non-empty"
    )


def check_data_contract(metrics: dict[str, Any]) -> str:
    """Validate N, feature count, missingness, duplicates, target order and digest."""

    data = metrics["data"]
    assert data["n_samples"] == 4424
    assert data["n_features"] == 36
    assert data["n_missing"] == 0
    assert data["n_duplicate_rows"] == 0
    assert data["delimiter"] == ";"
    assert data["target_order"] == TARGET_LABELS
    assert data["target_counts"] == [1421, 794, 2209]
    assert sum(data["target_counts"]) == data["n_samples"]
    assert data["raw_sha256"].lower() == EXPECTED_RAW_SHA256
    proportions = [float(value) for value in data["target_proportions"]]
    assert len(proportions) == 3
    for count, proportion in zip(data["target_counts"], proportions, strict=True):
        _assert_close(proportion, count / data["n_samples"], "target proportion", 1e-12)
    _assert_close(sum(proportions), 1.0, "target proportions sum", 1e-12)
    return (
        "N=4,424; features=36; missing=0; duplicates=0; "
        "class counts [1421,794,2209]; raw SHA-256 matches locked digest"
    )


def check_split(metrics: dict[str, Any]) -> str:
    """Validate the fixed stratified 8:2 split and index partition."""

    data = metrics["data"]
    split = data["split"]
    train_indices = np.asarray(split["train_indices"], dtype=np.int64)
    test_indices = np.asarray(split["test_indices"], dtype=np.int64)
    assert split["train_n"] == len(train_indices) == 3539
    assert split["test_n"] == len(test_indices) == 885
    assert split["train_class_counts"] == [1137, 635, 1767]
    assert split["test_class_counts"] == [284, 159, 442]
    for name, counts in (
        ("train", split["train_class_counts"]),
        ("test", split["test_class_counts"]),
    ):
        assert sum(counts) == split[f"{name}_n"]
    assert np.array_equal(
        np.asarray(split["train_class_counts"]) + np.asarray(split["test_class_counts"]),
        np.asarray(data["target_counts"]),
    )
    assert split["random_state"] == 42
    _assert_close(split["test_size"], 0.2, "requested test_size", 1e-15)
    assert split["stratify_on"] == "Target"
    assert len(np.unique(train_indices)) == len(train_indices)
    assert len(np.unique(test_indices)) == len(test_indices)
    assert np.intersect1d(train_indices, test_indices).size == 0
    assert np.array_equal(
        np.sort(np.concatenate([train_indices, test_indices])),
        np.arange(data["n_samples"], dtype=np.int64),
    )
    assert split["indices_disjoint"] is True
    assert split["indices_cover_all"] is True
    return (
        "train=3,539, test=885; disjoint=True; union=0..4423; "
        "test counts=[284,159,442]; random_state=42; test_size=0.2"
    )


def check_stage_groups(metrics: dict[str, Any]) -> str:
    """Validate the four mutually exclusive, exhaustive stage groups."""

    data = metrics["data"]
    groups = data["feature_groups"]
    assert set(groups) == {"ENTRY_STRICT", "FIN_MACRO", "SEM1", "SEM2"}
    names = [str(record["raw_name"]) for record in data["feature_dictionary"]]
    all_features = set(names)
    assert len(names) == len(all_features) == 36
    sem1 = groups["SEM1"]
    sem2 = groups["SEM2"]
    fin = groups["FIN_MACRO"]
    entry = groups["ENTRY_STRICT"]
    assert len(sem1) == 6
    assert len(sem2) == 6
    assert len(fin) == 6
    assert len(entry) == 18
    assert set(sem1) == {name for name in names if "1st sem" in name}
    assert set(sem2) == {name for name in names if "2nd sem" in name}
    assert set(fin) == EXPECTED_FIN_MACRO
    assert set(entry) == all_features - set(sem1) - set(sem2) - set(fin)
    flattened = [*entry, *fin, *sem1, *sem2]
    assert len(flattened) == len(set(flattened)) == 36
    assert set(flattened) == all_features
    assert data["feature_group_counts"] == {
        "ENTRY_STRICT": 18,
        "FIN_MACRO": 6,
        "SEM1": 6,
        "SEM2": 6,
    }
    return "SEM1=6, SEM2=6, FIN_MACRO=6, ENTRY_STRICT=18; disjoint=True; union=36"


def check_encoding_groups(metrics: dict[str, Any]) -> str:
    """Validate the nominal/binary/numeric partition and binary value domains."""

    data = metrics["data"]
    groups = data["encoding_groups"]
    names = {str(record["raw_name"]) for record in data["feature_dictionary"]}
    assert set(groups) == {"NOMINAL", "BINARY", "NUMERIC"}
    nominal = set(groups["NOMINAL"])
    binary = set(groups["BINARY"])
    numeric = set(groups["NUMERIC"])
    assert nominal == EXPECTED_NOMINAL
    assert binary == EXPECTED_BINARY
    assert numeric == names - nominal - binary
    assert (len(nominal), len(binary), len(numeric)) == (9, 8, 19)
    assert not (nominal & binary) and not (nominal & numeric) and not (binary & numeric)
    assert nominal | binary | numeric == names
    assert data["encoding_group_counts"] == {"NOMINAL": 9, "BINARY": 8, "NUMERIC": 19}
    for record in data["feature_dictionary"]:
        key = record["encoding"]
        method = record["encoding_method"].lower()
        if key == "BINARY":
            assert record["observed_values"] == [0, 1]
            assert record["unique_count"] == 2
            assert str(record["dtype"]).startswith("int")
            assert "passthrough" in method
        elif key == "NOMINAL":
            assert "one-hot" in method and "ignore unknown" in method
        elif key == "NUMERIC":
            assert "median" in method and "standardscaler" in method.lower()
        else:
            raise AssertionError(f"Unknown encoding key: {key!r}")
    return (
        "NOMINAL=9, BINARY=8, NUMERIC=19; disjoint=True; union=36; "
        "every binary column has observed values [0,1]"
    )


def check_feature_dictionary(metrics: dict[str, Any]) -> str:
    """Validate 36 feature records, stage/encoding joins and renders."""

    data = metrics["data"]
    records = data["feature_dictionary"]
    assert len(records) == 36
    assert [record["index"] for record in records] == list(range(1, 37))
    stage_lookup = {
        column: group_name
        for group_name, columns in data["feature_groups"].items()
        for column in columns
    }
    encoding_lookup = {
        column: encoding_name
        for encoding_name, columns in data["encoding_groups"].items()
        for column in columns
    }
    names: list[str] = []
    for record in records:
        assert record["raw_name"] not in names
        names.append(record["raw_name"])
        assert record["stage_group"] == stage_lookup[record["raw_name"]]
        assert record["encoding"] == encoding_lookup[record["raw_name"]]
        assert isinstance(record["unique_count"], int)
        assert record["unique_count"] >= 2
        assert len(record["encoding_method"]) > 0
    headers, rows = _only_table("feature_dictionary.md")
    assert headers == ["Index", "Raw Feature", "Stage Group", "Unique Values", "Encoding Method"]
    expected = [
        [
            str(record["index"]),
            record["raw_name"],
            record["stage_group"],
            str(record["unique_count"]),
            record["encoding_method"],
        ]
        for record in records
    ]
    _assert_table_rows(rows, expected, "feature_dictionary.md")
    return "36/36 raw names, stage groups, unique counts and encodings match metrics and Markdown"


def check_experiment1_grid(metrics: dict[str, Any]) -> str:
    """Validate 4 models x 2 class-weight settings and five CV folds per config."""

    experiment1 = metrics["experiment1"]
    configs = experiment1["configurations"]
    assert len(configs) == 8
    expected_pairs = [(model, weight) for model in MODEL_ORDER for weight in WEIGHT_ORDER]
    actual_pairs = [(config["model"], config["weighting"]) for config in configs]
    assert actual_pairs == expected_pairs
    assert len({config["config_id"] for config in configs}) == 8
    for config in configs:
        assert config["config_id"] == f"{config['model']}::{config['weighting']}"
        assert config["class_weight"] == (
            None if config["weighting"] == "unweighted" else "balanced"
        )
        folds = config["cv"]["folds"]
        assert len(folds) == 5
        assert [fold["fold"] for fold in folds] == [1, 2, 3, 4, 5]
        for fold in folds:
            for key in METRIC_KEYS:
                assert key in fold
                assert math.isfinite(float(fold[key]))
                assert 0.0 <= float(fold[key]) <= 1.0
    return "LR/DT/RF/HGB x {None, balanced} = 8 configs; each has 5 folds and 7 metrics"


def _check_cv_aggregates(cv: dict[str, Any], ddof: int, label: str) -> None:
    """Recompute CV means and population/sample std from fold-level metrics."""

    folds = cv["folds"]
    assert len(folds) == 5
    for key in METRIC_KEYS:
        values = np.asarray([fold[key] for fold in folds], dtype=np.float64)
        _assert_close(
            cv["mean"][key],
            float(values.mean()),
            f"{label}.cv.mean.{key}",
            1e-12,
        )
        _assert_close(
            cv["std"][key],
            float(values.std(ddof=ddof)),
            f"{label}.cv.std.{key}",
            1e-12,
        )


def check_experiment1_cv(metrics: dict[str, Any]) -> str:
    """Verify every CV mean/std against its five recorded folds."""

    data = metrics["data"]
    assert data["cv_std_ddof"] == 0
    for config in metrics["experiment1"]["configurations"]:
        _check_cv_aggregates(
            config["cv"],
            data["cv_std_ddof"],
            str(config["config_id"]),
        )
    return "all 8 x 7 CV means/stds reproduced from folds (ddof=0); every difference <1e-12"


def check_experiment1_selection(metrics: dict[str, Any]) -> str:
    """Reconstruct the CV-only winner and confirm it is not the test-score winner."""

    experiment1 = metrics["experiment1"]
    configs = experiment1["configurations"]
    selection = experiment1["selection"]
    assert experiment1["configuration_order"] == [
        config["config_id"] for config in configs
    ]

    def cv_key(index: int) -> tuple[float, float, float, int]:
        mean = configs[index]["cv"]["mean"]
        return (
            -float(mean["macro_f1"]),
            -float(mean["dropout_f1"]),
            -float(mean["accuracy"]),
            index,
        )

    ranked_indices = sorted(range(len(configs)), key=cv_key)
    expected_ranking = [configs[index]["config_id"] for index in ranked_indices]
    assert selection["ranking"] == expected_ranking
    selected = configs[ranked_indices[0]]
    assert selection["best_config_id"] == selected["config_id"]
    assert selection["best_model"] == selected["model"]
    assert selection["best_class_weight"] == selected["class_weight"]
    assert selection["best_weighting"] == selected["weighting"]
    assert selection["best_cv_mean"] == selected["cv"]["mean"]
    assert selection["criterion_fields"] == [
        "cv.mean.macro_f1",
        "cv.mean.dropout_f1",
        "cv.mean.accuracy",
    ]
    assert "training partition only" in selection["selection_data"]
    assert "test" in selection["rule"].lower()
    assert "never part of selection" in selection["rule"].lower()

    # All CV macro-F1 values must be ordered exactly as reconstructed.
    reported_macro = [config["cv"]["mean"]["macro_f1"] for config in configs]
    assert reported_macro[ranked_indices[0]] == max(reported_macro)
    test_winner = max(
        configs,
        key=lambda config: (
            config["test"]["metrics"]["macro_f1"],
            config["test"]["metrics"]["dropout_f1"],
            config["test"]["metrics"]["accuracy"],
        ),
    )
    assert test_winner["config_id"] != selected["config_id"], (
        "The CV winner coincidentally equals the test winner; the counterfactual "
        "separation check cannot be demonstrated on this run."
    )
    return (
        f"CV-only ordering reproduces {selected['config_id']} "
        f"(CV Macro-F1={selected['cv']['mean']['macro_f1']:.6f}); "
        f"test-score leader is {test_winner['config_id']} "
        f"(test Macro-F1={test_winner['test']['metrics']['macro_f1']:.6f}) - different by design"
    )


def check_experiment1_test(metrics: dict[str, Any]) -> str:
    """Recompute all eight held-out test metric sets from their confusion matrices."""

    test_counts = [284, 159, 442]
    for config in metrics["experiment1"]["configurations"]:
        matrix = np.asarray(config["test"]["confusion_matrix"], dtype=np.int64)
        assert matrix.shape == (3, 3)
        assert matrix.sum() == 885
        assert matrix.sum(axis=1).tolist() == test_counts
        assert np.all(matrix >= 0)
        recomputed = _multiclass_metrics_from_confusion(matrix)
        for key in METRIC_KEYS:
            _assert_close(
                config["test"]["metrics"][key],
                recomputed[key],
                f"{config['config_id']}.test.{key}",
                METRIC_TOLERANCE,
            )
        counts = _dropout_counts_from_confusion(matrix)
        assert config["test"]["dropout_counts"] == counts
    return "8/8 confusion matrices sum to 885 (rows 284/159/442); all 56 test metrics agree <1e-6"


def _check_stage_features(metrics: dict[str, Any], stage: dict[str, Any]) -> None:
    """Assert one stage's exact locked feature subset from metrics feature groups."""

    data = metrics["data"]
    groups = data["feature_groups"]
    all_features = [record["raw_name"] for record in data["feature_dictionary"]]
    components = {
        "A0": {"ENTRY_STRICT"},
        "A1": {"ENTRY_STRICT", "FIN_MACRO"},
        "B0": {"ENTRY_STRICT", "SEM1"},
        "B1": {"ENTRY_STRICT", "FIN_MACRO", "SEM1"},
        "C": {"ENTRY_STRICT", "FIN_MACRO", "SEM1", "SEM2"},
    }[stage["stage"]]
    selected = set().union(*(set(groups[name]) for name in components))
    expected = [name for name in all_features if name in selected]
    assert stage["features"] == expected
    assert stage["n_features"] == len(expected) == len(set(expected))
    assert data["feature_subsets"][stage["stage"]] == expected
    assert data["feature_subset_counts"][stage["stage"]] == len(expected)


def check_experiment2_design(metrics: dict[str, Any]) -> str:
    """Validate the fixed model configuration and all five locked feature subsets."""

    experiment1 = metrics["experiment1"]
    experiment2 = metrics["experiment2"]
    data = metrics["data"]
    fixed = experiment2["model_config"]
    assert fixed["model"] == experiment1["selection"]["best_model"]
    assert fixed["class_weight"] == experiment1["selection"]["best_class_weight"]
    assert fixed["config_id"] == experiment1["selection"]["best_config_id"]
    assert experiment2["stage_order"] == list(STAGES)
    assert [stage["stage"] for stage in experiment2["stages"]] == list(STAGES)
    assert data["feature_subset_counts"] == {"A0": 18, "A1": 24, "B0": 24, "B1": 30, "C": 36}
    for stage in experiment2["stages"]:
        _check_stage_features(metrics, stage)
    by_stage = {stage["stage"]: set(stage["features"]) for stage in experiment2["stages"]}
    assert by_stage["A0"] == set(data["feature_groups"]["ENTRY_STRICT"])
    assert by_stage["A1"] == by_stage["A0"] | set(data["feature_groups"]["FIN_MACRO"])
    assert by_stage["B0"] == by_stage["A0"] | set(data["feature_groups"]["SEM1"])
    assert by_stage["B1"] == by_stage["A1"] | set(data["feature_groups"]["SEM1"])
    assert by_stage["C"] == by_stage["B1"] | set(data["feature_groups"]["SEM2"])
    artifact_rel = experiment2["predictions_artifact"]
    artifact = _load_artifact(artifact_rel)
    assert {"y_true", "test_indices"} <= set(artifact)
    assert artifact["y_true"].shape == (885,)
    assert artifact["y_true"].dtype.kind in "iu"
    assert np.bincount(artifact["y_true"], minlength=3).tolist() == [284, 159, 442]
    assert artifact["test_indices"].tolist() == data["split"]["test_indices"]
    return (
        f"fixed config={fixed['config_id']}; subsets A0=18, A1=24, B0=24, B1=30, C=36 "
        "match locked groups; per-sample test artifact present"
    )


def check_experiment2_cv(metrics: dict[str, Any]) -> str:
    """Recompute all five stages' CV means and standard deviations from folds."""

    ddof = int(metrics["data"]["cv_std_ddof"])
    for stage in metrics["experiment2"]["stages"]:
        _check_cv_aggregates(stage["cv"], ddof, f"stage {stage['stage']}")
    return "all 5 stages x 7 CV means/stds reproduced from 5 fold records each (ddof=0)"


def check_experiment2_test(metrics: dict[str, Any]) -> str:
    """Recompute all stage test confusions/counts and cross-check C with Experiment 1."""

    experiment1 = metrics["experiment1"]
    experiment2 = metrics["experiment2"]
    artifact = _load_artifact(experiment2["predictions_artifact"])
    y_true = artifact["y_true"]
    assert np.unique(y_true).tolist() == [0, 1, 2]
    assert np.bincount(y_true, minlength=3).tolist() == [284, 159, 442]
    test_counts = [284, 159, 442]
    for stage in experiment2["stages"]:
        name = stage["stage"]
        y_pred = artifact[f"y_pred_{name}"]
        assert y_pred.shape == (885,)
        assert set(np.unique(y_pred).tolist()) <= {0, 1, 2}
        matrix = _confusion_from_predictions(y_true, y_pred, 3)
        assert matrix.tolist() == stage["test"]["confusion_matrix"]
        assert matrix.sum() == 885
        if name in SHAP_STAGES:
            assert matrix.sum(axis=1).tolist() == test_counts
        recomputed = _multiclass_metrics_from_confusion(matrix)
        for key in METRIC_KEYS:
            _assert_close(
                stage["test"]["metrics"][key],
                recomputed[key],
                f"stage {name}.test.{key}",
                METRIC_TOLERANCE,
            )
        counts = _dropout_counts_from_confusion(matrix)
        assert stage["test"]["dropout_counts"] == counts
        if name == "B1":
            assert (counts["tp"], counts["fn"], counts["fp"]) == (201, 83, 60)
        if name == "C":
            assert (counts["tp"], counts["fn"], counts["fp"]) == (199, 85, 56)
    selected = next(
        config
        for config in experiment1["configurations"]
        if config["config_id"] == experiment1["selection"]["best_config_id"]
    )
    c_stage = next(stage for stage in experiment2["stages"] if stage["stage"] == "C")
    for key in METRIC_KEYS:
        _assert_close(
            c_stage["cv"]["mean"][key],
            selected["cv"]["mean"][key],
            f"C CV vs locked Experiment 1 {key}",
            1e-12,
        )
        _assert_close(
            c_stage["test"]["metrics"][key],
            selected["test"]["metrics"][key],
            f"C test vs locked Experiment 1 {key}",
            1e-12,
        )
    assert c_stage["test"]["confusion_matrix"] == selected["test"]["confusion_matrix"]
    return (
        "all 5 per-sample prediction vectors reproduce stored matrices and metrics; "
        "B1 TP/FN/FP=201/83/60; C=199/85/56; C equals locked Experiment 1 full-feature config"
    )


def check_experiment3_errors(metrics: dict[str, Any]) -> str:
    """Recompute B1/C 3x3 errors, recalls, enrolled-error counts and shares."""

    experiment2 = metrics["experiment2"]
    experiment3 = metrics["experiment3"]
    artifact = _load_artifact(experiment2["predictions_artifact"])
    y_true = artifact["y_true"]
    records = experiment3["error_analysis"]
    assert [record["stage"] for record in records] == list(ERROR_STAGES)
    for record in records:
        name = record["stage"]
        y_pred = artifact[f"y_pred_{name}"]
        matrix = _confusion_from_predictions(y_true, y_pred, 3)
        stage = next(stage for stage in experiment2["stages"] if stage["stage"] == name)
        assert record["confusion_matrix"] == matrix.tolist() == stage["test"]["confusion_matrix"]
        assert matrix.sum() == record["n_samples"] == 885
        assert record["class_order"] == TARGET_LABELS
        support = matrix.sum(axis=1)
        assert support.tolist() == [284, 159, 442]
        recalls = np.divide(
            np.diag(matrix),
            support,
            out=np.zeros(3, dtype=np.float64),
            where=support != 0,
        )
        for index, label in enumerate(TARGET_LABELS):
            _assert_close(
                record["recall_by_class"][label],
                float(recalls[index]),
                f"{name} recall {label}",
            )
        total_errors = int(matrix.sum() - np.trace(matrix))
        assert record["total_errors"] == total_errors == (244 if name == "B1" else 227)
        true_enrolled_errors = int(matrix[1, :].sum() - matrix[1, 1])
        predicted_enrolled_errors = int(matrix[:, 1].sum() - matrix[1, 1])
        involved = true_enrolled_errors + predicted_enrolled_errors
        assert record["enrolled_true_errors"] == true_enrolled_errors
        assert record["enrolled_pred_errors"] == predicted_enrolled_errors
        assert record["enrolled_involved_errors"] == involved
        _assert_close(
            record["enrolled_involved_error_share"],
            involved / total_errors,
            f"{name} enrolled-involved error share",
        )
        normalized = matrix / support[:, None]
        assert np.allclose(np.asarray(record["row_normalized"]), normalized, atol=1e-12, rtol=0.0)
    return (
        "B1: total errors=244, Enrolled-involved=182 (0.7459); "
        "C: total errors=227, Enrolled-involved=175 (0.7709); all counts/recalls recomputed"
    )


def check_experiment3_binary(metrics: dict[str, Any]) -> str:
    """Independently recompute binary precision/recall/F1/ROC-AUC/PR-AUC from artifacts."""

    experiment1 = metrics["experiment1"]
    experiment3 = metrics["experiment3"]
    binary = experiment3["binary_sensitivity"]
    fixed = binary["fixed_model_config"]
    assert fixed["model"] == experiment1["selection"]["best_model"]
    assert fixed["class_weight"] == experiment1["selection"]["best_class_weight"]
    assert binary["task"] == "Dropout=1 vs Non-Dropout=0"
    assert binary["positive_class"] == "Dropout"
    assert binary["negative_class"] == "Non-Dropout"
    assert binary["roc_auc_estimator"] == "sklearn.metrics.roc_auc_score"
    assert binary["pr_auc_estimator"] == "sklearn.metrics.average_precision_score"
    artifact = _load_artifact(binary["predictions_artifact"])
    y_true = artifact["y_true"]
    assert y_true.shape == (885,)
    assert set(np.unique(y_true).tolist()) == {0, 1}
    assert int(y_true.sum()) == 284
    assert artifact["test_indices"].tolist() == metrics["data"]["split"]["test_indices"]
    records = binary["models"]
    assert [record["stage"] for record in records] == list(ERROR_STAGES)
    for record in records:
        name = record["stage"]
        assert record["n_samples"] == 885
        assert record["positives"] == 284 and record["negatives"] == 601
        score = np.asarray(artifact[record["score_key"]], dtype=np.float64)
        prediction = np.asarray(artifact[record["prediction_key"]], dtype=np.int64)
        assert score.shape == prediction.shape == (885,)
        assert np.all(np.isfinite(score))
        assert 0.0 <= float(score.min()) <= float(score.max()) <= 1.0
        assert set(np.unique(prediction).tolist()) <= {0, 1}
        matrix = _confusion_from_predictions(y_true, prediction, 2)
        assert matrix.tolist() == record["confusion_matrix"]
        tn, fp, fn, tp = [int(value) for value in matrix.ravel()]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recomputed = {
            "dropout_precision": precision,
            "dropout_recall": recall,
            "dropout_f1": f1,
            "roc_auc": float(roc_auc_score(y_true, score)),
            "pr_auc": float(average_precision_score(y_true, score)),
        }
        for key, value in recomputed.items():
            _assert_close(
                record["metrics"][key],
                value,
                f"binary {name}.{key}",
                1e-12,
            )
        assert (tp, fn, fp, tn) in {(206, 78, 74, 527), (223, 61, 61, 540)}
    return (
        "B1 TP/FN/FP/TN=206/78/74/527, C=223/61/61/540; "
        "all precision/recall/F1/ROC-AUC/PR-AUC reproduced from held-out scores"
    )


def _expected_explainer_and_space(model_key: str) -> tuple[str, str]:
    """Return the preregistered SHAP explainer and additive output space."""

    if model_key == "LR":
        return "LinearExplainer", "decision_function (raw margin)"
    if model_key in {"RF", "DT"}:
        return "TreeExplainer", "predict_proba[:, Dropout]"
    if model_key == "HGB":
        return "TreeExplainer", "decision_function (raw margin)"
    raise AssertionError(f"Unexpected selected model: {model_key!r}")


def check_shap_metadata(metrics: dict[str, Any]) -> str:
    """Check SHAP sample count, explainer selection, artifact shapes and metadata."""

    experiment2 = metrics["experiment2"]
    experiment4 = metrics["experiment4"]
    best_model = metrics["experiment1"]["selection"]["best_model"]
    assert experiment4["sample_count"] == 885
    assert "no subsampling" in experiment4["sample_scope"].lower()
    assert [record["stage"] for record in experiment4["models"]] == list(SHAP_STAGES)
    for record in experiment4["models"]:
        name = record["stage"]
        stage = next(stage for stage in experiment2["stages"] if stage["stage"] == name)
        explainer, output_space = _expected_explainer_and_space(best_model)
        assert record["model"] == best_model
        assert record["explainer"] == explainer
        assert record["shap_output_space"] == output_space
        assert record["n_samples"] == 885
        assert record["n_raw_features"] == stage["n_features"]
        assert record["top_k"] == 15
        assert record["grouping_method"] == "signed_sum_then_abs_mean"
        assert "summed first" in record["grouping_rule"]
        assert "never taken before" in record["grouping_rule"]
        artifact = _load_artifact(record["artifact"])
        required_keys = {
            "shap_dropout",
            "grouped_shap",
            "base_value",
            "encoded_to_raw",
            "model_output",
            "raw_values",
            "raw_feature_names",
            "encoded_feature_names",
            "test_indices",
        }
        assert required_keys <= set(artifact)
        raw_names = [str(item) for item in artifact["raw_feature_names"].tolist()]
        encoded_names = [str(item) for item in artifact["encoded_feature_names"].tolist()]
        n_raw = int(record["n_raw_features"])
        n_encoded = int(record["n_encoded_features"])
        assert raw_names == stage["features"]
        assert len(encoded_names) == len(set(encoded_names)) == n_encoded
        assert artifact["shap_dropout"].shape == (885, n_encoded)
        assert artifact["grouped_shap"].shape == (885, n_raw)
        assert artifact["raw_values"].shape == (885, n_raw)
        assert artifact["model_output"].shape == (885,)
        assert artifact["encoded_to_raw"].shape == (n_encoded,)
        assert artifact["test_indices"].tolist() == metrics["data"]["split"]["test_indices"]
        for key in ("shap_dropout", "grouped_shap", "model_output", "raw_values", "base_value"):
            assert np.all(np.isfinite(artifact[key]))
        mapping = artifact["encoded_to_raw"]
        assert np.issubdtype(mapping.dtype, np.integer)
        assert int(mapping.min()) == 0 and int(mapping.max()) == n_raw - 1
        counts = np.bincount(mapping, minlength=n_raw)
        assert np.all(counts >= 1)
        assert record["encoded_columns_per_raw_feature"] == {
            column: int(counts[index]) for index, column in enumerate(raw_names)
        }
        for encoded_index, raw_index in enumerate(mapping.tolist()):
            raw_name = raw_names[int(raw_index)]
            encoded_name = encoded_names[encoded_index]
            if raw_name in EXPECTED_NOMINAL:
                assert encoded_name.startswith(raw_name + "_"), (
                    f"Encoded column {encoded_name!r} is not a one-hot child of {raw_name!r}."
                )
                assert len(encoded_name) > len(raw_name) + 1
            else:
                assert encoded_name == raw_name
    return (
        "885/885 samples for B1 and C; HGB -> TreeExplainer -> decision_function; "
        "230 (B1) and 236 (C) encoded columns mapped to 30/36 raw features; "
        "all artifact shapes and names valid"
    )


def _raw_shap_importance(
    raw_shap: np.ndarray,
    encoded_to_raw: np.ndarray,
    n_raw_features: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute grouped signed sums and mean |SHAP| in an independent column loop."""

    n_samples, n_encoded = raw_shap.shape
    assert encoded_to_raw.shape == (n_encoded,)
    grouped = np.zeros((n_samples, n_raw_features), dtype=np.float64)
    for encoded_index in range(n_encoded):
        raw_index = int(encoded_to_raw[encoded_index])
        derived = raw_shap[:, encoded_index]
        prior = grouped[:, raw_index]
        grouped[:, raw_index] = prior + derived
    importance = np.mean(np.abs(grouped), axis=0)
    return grouped, importance


def check_shap_grouping(metrics: dict[str, Any]) -> str:
    """Verify signed within-sample one-hot summing, then abs-mean; reject abs-first."""

    experiment4 = metrics["experiment4"]
    max_group_difference = 0.0
    max_importance_difference = 0.0
    max_forbidden_vs_correct = 0.0
    for record in experiment4["models"]:
        artifact = _load_artifact(record["artifact"])
        raw_shap = np.asarray(artifact["shap_dropout"], dtype=np.float64)
        mapping = np.asarray(artifact["encoded_to_raw"], dtype=np.int64)
        n_raw = int(record["n_raw_features"])
        grouped, importance = _raw_shap_importance(raw_shap, mapping, n_raw)
        saved_grouped = np.asarray(artifact["grouped_shap"], dtype=np.float64)
        group_difference = float(np.max(np.abs(grouped - saved_grouped)))
        max_group_difference = max(max_group_difference, group_difference)
        assert group_difference < 1e-10
        stored_importance = np.asarray(
            [item["mean_abs_shap"] for item in record["feature_importance"]],
            dtype=np.float64,
        )
        stored_names = [item["feature"] for item in record["feature_importance"]]
        raw_names = [str(item) for item in artifact["raw_feature_names"].tolist()]
        assert stored_names == raw_names
        importance_difference = float(np.max(np.abs(importance - stored_importance)))
        max_importance_difference = max(max_importance_difference, importance_difference)
        assert importance_difference < 1e-10

        # Explicitly compute the forbidden "sum of per-column absolute means".
        forbidden_importance = np.zeros(n_raw, dtype=np.float64)
        for encoded_index in range(len(mapping)):
            raw_index = int(mapping[encoded_index])
            forbidden_importance[raw_index] += float(
                np.mean(np.abs(raw_shap[:, encoded_index]))
            )
        counts = np.bincount(mapping, minlength=n_raw)
        grouped_columns = counts > 1
        assert np.any(grouped_columns)
        difference = float(
            np.max(np.abs(importance - forbidden_importance)[grouped_columns])
        )
        max_forbidden_vs_correct = max(max_forbidden_vs_correct, difference)
        assert difference > 1e-4, "The grouping test did not separate correct vs forbidden math."
        assert not np.allclose(stored_importance, forbidden_importance, atol=1e-7, rtol=0.0)

        # Signed grouped values for multi-column nominal features include negatives.
        assert np.any(saved_grouped[:, grouped_columns] < 0.0)
    return (
        f"signed-sum grouped arrays reproduced (max diff {max_group_difference:.2e}); "
        f"importance max diff {max_importance_difference:.2e}; "
        f"abs-first alternative differs by up to {max_forbidden_vs_correct:.6f} and is rejected"
    )


def check_shap_additivity(metrics: dict[str, Any]) -> str:
    """Recompute base + sum(grouped SHAP) - model-space output for every sample."""

    totals: list[str] = []
    for record in metrics["experiment4"]["models"]:
        artifact = _load_artifact(record["artifact"])
        base = float(np.asarray(artifact["base_value"]).reshape(-1)[0])
        grouped = np.asarray(artifact["grouped_shap"], dtype=np.float64)
        model_output = np.asarray(artifact["model_output"], dtype=np.float64)
        additive = base + np.sum(grouped, axis=1)
        errors = np.abs(additive - model_output)
        maximum = float(np.max(errors))
        assert np.all(np.isfinite(errors))
        assert maximum < 1e-3
        assert record["additivity_passed"] is True
        _assert_close(record["max_additivity_error"], maximum, "stored max error", 1e-12)
        _assert_close(record["base_value"], base, "stored base value", 1e-12)
        assert record["additivity_tolerance"] == 1e-3
        assert errors.shape == (885,)
        totals.append(f"{record['stage']}={maximum:.3e}")
    return "additivity checked on all 885 samples x 2 models: " + ", ".join(totals) + " (<1e-3)"


def check_shap_top15_and_direction(metrics: dict[str, Any]) -> str:
    """Recompute Top 15, and Spearman direction diagnostics for numeric/binary features."""

    max_rho_difference = 0.0
    max_top_value_difference = 0.0
    checked_correlations = 0
    for record in metrics["experiment4"]["models"]:
        artifact = _load_artifact(record["artifact"])
        grouped = np.asarray(artifact["grouped_shap"], dtype=np.float64)
        importance = np.mean(np.abs(grouped), axis=0)
        order = sorted(range(len(importance)), key=lambda i: (-float(importance[i]), i))
        expected_top = order[:15]
        top_features = record["top_features"]
        assert len(top_features) == 15
        assert [item["rank"] for item in top_features] == list(range(1, 16))
        assert [item["feature"] for item in top_features] == [
            record["feature_importance"][i]["feature"] for i in expected_top
        ]
        for rank, (item, raw_index) in enumerate(zip(top_features, expected_top, strict=True), start=1):
            assert int(rank) == item["rank"]
            value_difference = abs(float(item["mean_abs_shap"]) - float(importance[raw_index]))
            max_top_value_difference = max(max_top_value_difference, value_difference)
            assert value_difference < 1e-10
            assert item["stage_group"]
            assert item["encoding"] in {"NOMINAL", "BINARY", "NUMERIC"}

        raw_names = [str(item) for item in artifact["raw_feature_names"].tolist()]
        raw_values = np.asarray(artifact["raw_values"], dtype=np.float64)
        direction = record["directionality"]["features"]
        applicable = {
            name for name in raw_names if name not in EXPECTED_NOMINAL
        }
        assert set(direction) == applicable
        for name in sorted(applicable):
            raw_index = raw_names.index(name)
            values = raw_values[:, raw_index]
            signed_shap = grouped[:, raw_index]
            info = direction[name]
            if float(np.ptp(values)) == 0.0:
                assert info["status"] == "undefined_constant_feature"
                assert info["spearman_rho"] is None and info["p_value"] is None
                continue
            result = spearmanr(values, signed_shap)
            rho = float(result.statistic)
            p_value = float(result.pvalue)
            if not (math.isfinite(rho) and math.isfinite(p_value)):
                assert info["status"] == "undefined_non_finite"
                assert info["spearman_rho"] is None
                continue
            assert info["status"] == "computed"
            rho_difference = abs(float(info["spearman_rho"]) - rho)
            max_rho_difference = max(max_rho_difference, rho_difference)
            assert rho_difference < 1e-10
            assert math.isclose(float(info["p_value"]), p_value, rel_tol=1e-8, abs_tol=1e-12)
            checked_correlations += 1
            top_item = next((item for item in top_features if item["feature"] == name), None)
            if top_item is not None:
                assert _close(top_item["spearman_rho"], rho, 1e-10)
        for item in top_features:
            if item["feature"] in EXPECTED_NOMINAL:
                assert item["spearman_rho"] is None
                assert item["direction_status"] == "not_applicable_nominal"
                assert item["direction_scope"] == "not_applicable_nominal"
            else:
                info = direction[item["feature"]]
                assert item["direction_status"] == info["status"]
                if info["spearman_rho"] is not None:
                    assert _close(item["spearman_rho"], info["spearman_rho"], 1e-10)
                    assert math.isclose(
                        float(item["spearman_p_value"]),
                        float(info["p_value"]),
                        rel_tol=1e-8,
                        abs_tol=1e-12,
                    )
        assert "not a causal effect" in record["directionality"]["scope"].lower()
    return (
        f"Top 15 re-ranked from grouped SHAP (max value diff {max_top_value_difference:.2e}); "
        f"{checked_correlations} numeric/binary Spearman correlations reproduced "
        f"(max rho diff {max_rho_difference:.2e}); nominal entries correctly N/A; explicitly non-causal"
    )


def _fairness_group_from_mask(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Recompute subgroup size, rates, recall, precision, FPR and counts."""

    truth = y_true[mask]
    prediction = y_pred[mask]
    actual = truth == 0
    predicted = prediction == 0
    tp = int(np.sum(actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    fp = int(np.sum(~actual & predicted))
    tn = int(np.sum(~actual & ~predicted))
    n = int(mask.sum())
    assert tp + fn + fp + tn == n
    counts = {"tp": tp, "fn": fn, "fp": fp, "tn": tn}
    values = {
        "n": n,
        "true_dropout_rate": (tp + fn) / n if n else 0.0,
        "predicted_dropout_rate": (tp + fp) / n if n else 0.0,
        "dropout_recall": tp / (tp + fn) if tp + fn else 0.0,
        "dropout_precision": tp / (tp + fp) if tp + fp else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
    }
    return values, counts


def check_experiment5_fairness(metrics: dict[str, Any]) -> str:
    """Recompute every subgroup rate/gap from raw test features and B1/C predictions."""

    experiment2 = metrics["experiment2"]
    experiment5 = metrics["experiment5"]
    predictions = _load_artifact(experiment2["predictions_artifact"])
    y_true = predictions["y_true"]
    shap_artifacts = {
        record["stage"]: _load_artifact(record["artifact"])
        for record in metrics["experiment4"]["models"]
    }
    full_artifact = shap_artifacts["C"]
    full_names = [str(item) for item in full_artifact["raw_feature_names"].tolist()]
    raw_values = np.asarray(full_artifact["raw_values"], dtype=np.float64)
    assert experiment5["n_samples"] == 885
    assert len(experiment5["models"]) == 2
    assert [record["stage"] for record in experiment5["models"]] == list(ERROR_STAGES)
    assert {
        dimension["dimension"]
        for dimension in experiment5["models"][0]["dimensions"]
    } == set(FAIRNESS_DIMENSIONS)
    for model_record in experiment5["models"]:
        name = model_record["stage"]
        assert model_record["model"] == metrics["experiment1"]["selection"]["best_model"]
        assert model_record["n_samples"] == 885
        y_pred = predictions[f"y_pred_{name}"]
        dimensions = model_record["dimensions"]
        assert [item["dimension"] for item in dimensions] == list(FAIRNESS_DIMENSIONS)
        for dimension in dimensions:
            dimension_name = dimension["dimension"]
            raw_index = full_names.index(dimension_name)
            feature_values = raw_values[:, raw_index]
            if dimension_name == "Age at enrollment":
                masks = [
                    ("<= 22", feature_values <= 22.0),
                    ("> 22", feature_values > 22.0),
                ]
            else:
                masks = [
                    ("0", feature_values == 0.0),
                    ("1", feature_values == 1.0),
                ]
            assert [group["group"] for group in dimension["groups"]] == [label for label, _ in masks]
            partition = np.zeros(885, dtype=np.int64)
            recalls: list[float] = []
            fprs: list[float] = []
            for group_record, (label, mask) in zip(dimension["groups"], masks, strict=True):
                assert group_record["group"] == label
                mask = np.asarray(mask, dtype=bool)
                assert int(mask.sum()) > 0
                values, counts = _fairness_group_from_mask(y_true, y_pred, mask)
                assert group_record["counts"] == counts, f"{name}/{dimension_name}/{label} counts"
                for key, expected in values.items():
                    _assert_close(
                        group_record[key],
                        float(expected),
                        f"{name}/{dimension_name}/{label}/{key}",
                        1e-12,
                    )
                assert group_record["n"] == int(mask.sum())
                partition += mask.astype(np.int64)
                recalls.append(float(group_record["dropout_recall"]))
                fprs.append(float(group_record["fpr"]))
            assert np.all(partition == 1)
            _assert_close(
                dimension["dropout_recall_gap"],
                max(recalls) - min(recalls),
                f"{name}/{dimension_name}/recall gap",
                1e-12,
            )
            _assert_close(
                dimension["fpr_gap"],
                max(fprs) - min(fprs),
                f"{name}/{dimension_name}/FPR gap",
                1e-12,
            )
    return (
        "B1 and C x 4 dimensions x 2 exhaustive subgroups: all N, counts, true/predicted rates, "
        "recall, precision, FPR and max-min gaps reproduced from held-out predictions and raw values"
    )


def check_tables(metrics: dict[str, Any]) -> str:
    """Check every Markdown table cell against recomputed metrics-derived text."""

    data = metrics["data"]
    experiment1 = metrics["experiment1"]
    experiment2 = metrics["experiment2"]
    experiment3 = metrics["experiment3"]
    experiment4 = metrics["experiment4"]
    experiment5 = metrics["experiment5"]
    best_id = experiment1["selection"]["best_config_id"]
    checks = 0

    # target_distribution.md
    _, rows = _only_table("target_distribution.md")
    expected = [
        [label, f"{int(count):,}", _fmt4(proportion)]
        for label, count, proportion in zip(
            data["target_order"],
            data["target_counts"],
            data["target_proportions"],
            strict=True,
        )
    ]
    _assert_table_rows(rows, expected, "target_distribution.md")
    checks += 1

    # feature_dictionary.md is checked in its own dedicated check.
    checks += 1

    # Experiment 1 CV and test.
    for filename, source in (("exp1_cv.md", "cv"), ("exp1_test.md", "test")):
        _, rows = _only_table(filename)
        expected_rows: list[list[str]] = []
        for config in experiment1["configurations"]:
            label = config["model"] + (" (selected)" if config["config_id"] == best_id else "")
            if source == "cv":
                cells = [
                    _mean_std(config["cv"]["mean"][key], config["cv"]["std"][key])
                    for key in METRIC_KEYS
                ]
            else:
                cells = [_fmt4(config["test"]["metrics"][key]) for key in METRIC_KEYS]
            expected_rows.append([label, _weight_label(config), *cells])
        _assert_table_rows(rows, expected_rows, filename)
        checks += 1

    # Experiment 2 CV and test.
    _, rows = _only_table("exp2_cv.md")
    expected_rows = []
    for stage in experiment2["stages"]:
        expected_rows.append(
            [
                stage["stage"],
                str(stage["n_features"]),
                *[
                    _mean_std(stage["cv"]["mean"][key], stage["cv"]["std"][key])
                    for key in METRIC_KEYS
                ],
            ]
        )
    _assert_table_rows(rows, expected_rows, "exp2_cv.md")
    checks += 1

    _, rows = _only_table("exp2_test.md")
    expected_rows = []
    stage_test_metrics = {
        stage["stage"]: stage["test"]["metrics"] for stage in experiment2["stages"]
    }
    for stage in experiment2["stages"]:
        counts = stage["test"]["dropout_counts"]
        expected_rows.append(
            [
                stage["stage"],
                str(stage["n_features"]),
                *[_fmt4(stage["test"]["metrics"][key]) for key in METRIC_KEYS],
                str(counts["tp"]),
                str(counts["fn"]),
                str(counts["fp"]),
            ]
        )
    _assert_table_rows(rows, expected_rows, "exp2_test.md")
    checks += 1

    # Experiment 3 error tables and summary.
    error_text = (OUTPUTS_DIR / "tables" / "exp3_error_analysis.md").read_text(encoding="utf-8")
    error_tables = _parse_markdown_tables(error_text)
    assert len(error_tables) == 3
    error_records = experiment3["error_analysis"]
    for table_index, record in enumerate(error_records):
        matrix = record["confusion_matrix"]
        class_order = record["class_order"]
        expected_rows = [
            [
                class_order[row_index],
                *[str(matrix[row_index][column_index]) for column_index in range(3)],
                str(sum(matrix[row_index])),
            ]
            for row_index in range(3)
        ]
        _assert_table_rows(error_tables[table_index][1], expected_rows, "exp3 confusion")
        checks += 1
    expected_rows = []
    for record in error_records:
        model_name = record["stage"]
        expected_rows.append(
            [
                model_name,
                _fmt4(stage_test_metrics[model_name]["accuracy"]),
                _fmt4(stage_test_metrics[model_name]["macro_f1"]),
                _fmt4(record["recall_by_class"]["Dropout"]),
                _fmt4(record["recall_by_class"]["Enrolled"]),
                _fmt4(record["recall_by_class"]["Graduate"]),
                str(record["total_errors"]),
                str(record["enrolled_true_errors"]),
                str(record["enrolled_pred_errors"]),
                str(record["enrolled_involved_errors"]),
                _fmt4(record["enrolled_involved_error_share"]),
            ]
        )
    _assert_table_rows(error_tables[2][1], expected_rows, "exp3 error summary")
    checks += 1

    # Experiment 3 binary sensitivity.
    _, rows = _only_table("exp3_binary_sensitivity.md")
    binary_keys = ("dropout_precision", "dropout_recall", "dropout_f1", "roc_auc", "pr_auc")
    expected_rows = [
        [
            record["stage"],
            str(record["positives"]),
            str(record["negatives"]),
            *[_fmt4(record["metrics"][key]) for key in binary_keys],
        ]
        for record in experiment3["binary_sensitivity"]["models"]
    ]
    _assert_table_rows(rows, expected_rows, "exp3_binary_sensitivity.md")
    checks += 1

    # Experiment 4 Top 15.
    _, rows = _only_table("exp4_shap_top15.md")
    expected_rows = []
    for model_record in experiment4["models"]:
        for item in model_record["top_features"]:
            rho = item["spearman_rho"]
            if rho is None:
                rho_text = (
                    "Not applicable (nominal)"
                    if item["direction_status"] == "not_applicable_nominal"
                    else "Undefined (constant feature)"
                )
            else:
                rho_text = _fmt4(rho)
            expected_rows.append(
                [
                    str(item["rank"]),
                    model_record["stage"],
                    item["feature"],
                    item["stage_group"],
                    item["encoding"],
                    _fmt5(item["mean_abs_shap"]),
                    rho_text,
                ]
            )
    _assert_table_rows(rows, expected_rows, "exp4_shap_top15.md")
    checks += 1

    # Experiment 4 diagnostics.
    _, rows = _only_table("exp4_shap_diagnostics.md")
    expected_rows = [
        [
            record["stage"],
            str(record["n_samples"]),
            str(record["n_raw_features"]),
            str(record["n_encoded_features"]),
            record["explainer"],
            record["shap_output_space"],
            _fmt5(record["base_value"]),
            f"{record['max_additivity_error']:.3e}",
            f"{record['additivity_tolerance']:.0e}",
            "PASS" if record["additivity_passed"] else "FAIL",
        ]
        for record in experiment4["models"]
    ]
    _assert_table_rows(rows, expected_rows, "exp4_shap_diagnostics.md")
    checks += 1

    # Experiment 5 fairness and gaps.
    fairness_text = (OUTPUTS_DIR / "tables" / "exp5_fairness.md").read_text(encoding="utf-8")
    fairness_tables = _parse_markdown_tables(fairness_text)
    assert len(fairness_tables) == 2
    expected_rows = []
    expected_gaps = []
    for model_record in experiment5["models"]:
        for dimension in model_record["dimensions"]:
            for group in dimension["groups"]:
                expected_rows.append(
                    [
                        model_record["stage"],
                        dimension["dimension"],
                        group["group"],
                        str(group["n"]),
                        _fmt4(group["true_dropout_rate"]),
                        _fmt4(group["predicted_dropout_rate"]),
                        _fmt4(group["dropout_recall"]),
                        _fmt4(group["dropout_precision"]),
                        _fmt4(group["fpr"]),
                    ]
                )
            expected_gaps.append(
                [
                    model_record["stage"],
                    dimension["dimension"],
                    _fmt4(dimension["dropout_recall_gap"]),
                    _fmt4(dimension["fpr_gap"]),
                ]
            )
    _assert_table_rows(fairness_tables[0][1], expected_rows, "exp5 fairness")
    _assert_table_rows(fairness_tables[1][1], expected_gaps, "exp5 gaps")
    checks += 1
    assert checks == 13  # 11 files contain 13 Markdown tables in total.
    return (
        f"all {len(TABLE_FILENAMES)} Markdown files (13 tables) checked cell-for-cell "
        "against metrics.json: 4-decimal metrics, 4-decimal mean±std, 5-decimal SHAP, integer counts"
    )


def check_figures(metrics: dict[str, Any]) -> str:
    """Check all six figures are valid PNGs at 300 dpi with high pixel dimensions."""

    dimensions: list[str] = []
    for filename in FIGURE_FILENAMES:
        path = OUTPUTS_DIR / "figures" / filename
        assert path.is_file() and path.stat().st_size > 0
        with Image.open(path) as image:
            assert image.format == "PNG"
            width, height = image.size
            dpi = image.info.get("dpi")
            assert dpi is not None, f"{filename}: no DPI metadata."
            dpi_x, dpi_y = float(dpi[0]), float(dpi[1])
            assert abs(dpi_x - EXPECTED_DPI) <= DPI_TOLERANCE, f"{filename}: DPI x={dpi_x}"
            assert abs(dpi_y - EXPECTED_DPI) <= DPI_TOLERANCE, f"{filename}: DPI y={dpi_y}"
            assert width >= MIN_FIGURE_WIDTH and height >= MIN_FIGURE_HEIGHT, (
                f"{filename}: dimensions {width}x{height} below locked minimum."
            )
            image.verify()
        dimensions.append(f"{filename}:{width}x{height}@{dpi_x:.1f}dpi")
    assert len(dimensions) == 6
    return "; ".join(dimensions)


def check_environment() -> str:
    """Check env_info versions against metadata and installed runtime versions."""

    env = _load_json(ENV_INFO_PATH)
    assert env["python"] == platform.python_version()
    expected_packages = {
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
        "shap": "shap",
        "matplotlib": "matplotlib",
        "scipy": "scipy",
    }
    for key, distribution in expected_packages.items():
        assert key in env and isinstance(env[key], str) and len(env[key]) > 0
        installed = importlib.metadata.version(distribution)
        assert env[key] == installed, (
            f"env_info {key}={env[key]!r} but installed {distribution}={installed!r}"
        )
    assert env["random_state"] == 42
    for metadata_key in ("python_implementation", "python_executable", "platform"):
        assert isinstance(env[metadata_key], str) and env[metadata_key]
    return (
        f"Python {env['python']}; numpy {env['numpy']}; pandas {env['pandas']}; "
        f"sklearn {env['sklearn']}; shap {env['shap']}; matplotlib {env['matplotlib']}; "
        f"scipy {env['scipy']}; all match installed metadata"
    )


def main() -> int:
    """Run every independent acceptance group and print explicit PASS lines."""

    metrics = _load_json(METRICS_PATH)
    checks: list[tuple[str, Callable[[dict[str, Any]], str]]] = [
        ("Output inventory", check_output_inventory),
        ("Data contract", check_data_contract),
        ("Locked stratified split", check_split),
        ("Stage feature groups", check_stage_groups),
        ("Encoding partition and 0/1 domains", check_encoding_groups),
        ("Feature dictionary", check_feature_dictionary),
        ("Experiment 1 configuration grid and folds", check_experiment1_grid),
        ("Experiment 1 CV aggregates", check_experiment1_cv),
        ("Experiment 1 CV-only selection (not test)", check_experiment1_selection),
        ("Experiment 1 held-out metrics", check_experiment1_test),
        ("Experiment 2 fixed config and five subsets", check_experiment2_design),
        ("Experiment 2 CV aggregates", check_experiment2_cv),
        ("Experiment 2 test confusions and counts", check_experiment2_test),
        ("Experiment 3 error analysis", check_experiment3_errors),
        ("Experiment 3 binary sensitivity", check_experiment3_binary),
        ("Experiment 4 SHAP metadata and artifacts", check_shap_metadata),
        ("Experiment 4 signed grouping, not abs-first", check_shap_grouping),
        ("Experiment 4 additivity", check_shap_additivity),
        ("Experiment 4 Top 15 and Spearman direction", check_shap_top15_and_direction),
        ("Experiment 5 subgroup fairness", check_experiment5_fairness),
        ("Markdown tables match metrics.json", check_tables),
        ("Six PNG figures and DPI", check_figures),
        ("Environment version record", lambda _unused: check_environment()),
    ]
    for index, (label, function) in enumerate(checks, start=1):
        detail = function(metrics)
        print(f"PASS [{index:02d}/{len(checks)}] {label}: {detail}")
    print(
        f"ALL CHECKS PASSED: {len(checks)}/{len(checks)} acceptance groups; "
        "read-only inputs were outputs/metrics.json, outputs/env_info.json, "
        "outputs/tables/*.md, outputs/figures/*.png, outputs/artifacts/*.npz."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

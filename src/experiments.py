"""Core logic for Experiments 1–5, with leakage-safe preprocessing Pipelines.

The held-out test labels are accessed only for final evaluation after the
configuration has been locked by training-only cross-validation.  Experiment
1 evaluates all eight preregistered configurations on test after locking;
Experiment 2 refits the locked configuration from scratch on five feature
subsets; Experiments 3–5 reuse those locked-subset predictions or refit only
the already-fixed binary sensitivity family.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import (
    AGE_OLDER_LABEL,
    AGE_SPLIT_THRESHOLD,
    AGE_YOUNGER_LABEL,
    BINARY_ARTIFACT_RELATIVE,
    BINARY_COLS,
    BINARY_METRIC_KEYS,
    CV_STD_DDOF,
    DIRECTION_DISCLAIMER,
    DROPOUT_INDEX,
    ENROLLED_INDEX,
    ERROR_ANALYSIS_STAGES,
    FAIRNESS_DIMENSIONS,
    GAP_DEFINITION,
    GROUPING_RULE,
    MODEL_SPEC_BY_KEY,
    MODEL_SPECS,
    MULTICLASS_METRIC_KEYS,
    N_CV_SPLITS,
    NOMINAL_COLS,
    NUMERIC_COLS,
    RANDOM_STATE,
    SELECTION_RULE,
    SHAP_ADDITIVITY_TOLERANCE,
    SHAP_ARTIFACT_RELATIVES,
    SHAP_STAGES,
    SHAP_TOP_K,
    STAGE_ORDER,
    TARGET_LABELS,
    WEIGHT_SETTINGS,
)
from .data_prep import DatasetSplits

_CLASS_LABELS: tuple[int, ...] = tuple(range(len(TARGET_LABELS)))
_PROBABILITY_SPACE_MODELS: frozenset[str] = frozenset({"RF", "DT"})
_MARGIN_SPACE_MODELS: frozenset[str] = frozenset({"HGB", "LR"})
_TREE_EXPLAINER_MODELS: frozenset[str] = frozenset({"RF", "DT", "HGB"})
_NOMINAL_SET: frozenset[str] = frozenset(NOMINAL_COLS)
_BINARY_SET: frozenset[str] = frozenset(BINARY_COLS)
_NUMERIC_SET: frozenset[str] = frozenset(NUMERIC_COLS)
_BINARY_LABELS: tuple[int, int] = (0, 1)
_POSITIVE_BINARY_LABEL: int = 1


@dataclass
class StageRuntime:
    """Fitted locked-stage Pipeline and its held-out predictions."""

    stage: str
    features: tuple[str, ...]
    pipeline: Pipeline
    y_pred: np.ndarray


@dataclass
class Experiment1Output:
    """Experiment 1 metrics and the CV-selected configuration identity."""

    metrics: dict[str, Any]
    best_model: str
    best_class_weight: str | None
    best_config_id: str


@dataclass
class Experiment2Output:
    """Experiment 2 metrics and fitted pipelines reused by later experiments."""

    metrics: dict[str, Any]
    runtime: dict[str, StageRuntime]


@dataclass
class Experiment3Output:
    """Experiment 3 error-analysis metrics and per-sample binary scores."""

    metrics: dict[str, Any]
    binary_artifact: dict[str, np.ndarray]


@dataclass
class Experiment4Output:
    """Experiment 4 SHAP metrics and full per-sample artifacts for verification."""

    metrics: dict[str, Any]
    artifacts: dict[str, dict[str, np.ndarray]]


def build_preprocessor(features: Sequence[str]) -> ColumnTransformer:
    """Build a fresh, unfitted preprocessing ColumnTransformer for a subset."""

    feature_tuple = tuple(features)
    nominal = [col for col in feature_tuple if col in _NOMINAL_SET]
    binary = [col for col in feature_tuple if col in _BINARY_SET]
    numeric = [col for col in feature_tuple if col in _NUMERIC_SET]
    if not (nominal or binary or numeric):
        raise ValueError("At least one feature is required to build a preprocessor.")
    if len(nominal) + len(binary) + len(numeric) != len(feature_tuple):
        raise ValueError("Unknown feature encountered in the locked encoding partition.")

    transformers: list[tuple[str, Any, list[str]]] = []
    if nominal:
        nominal_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        dtype=np.float64,
                    ),
                ),
            ]
        )
        transformers.append(("nominal", nominal_pipeline, nominal))
    if binary:
        transformers.append(
            (
                "binary",
                SimpleImputer(strategy="most_frequent"),
                binary,
            )
        )
    if numeric:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def create_estimator(model_key: str, class_weight: str | None) -> Any:
    """Instantiate one of the four preregistered estimators with fixed settings."""

    if class_weight not in {None, "balanced"}:
        raise ValueError(f"Unsupported class_weight: {class_weight!r}.")
    spec = MODEL_SPEC_BY_KEY[model_key]
    params = dict(spec.params)
    if model_key == "LR":
        return LogisticRegression(**params, class_weight=class_weight)
    if model_key == "DT":
        return DecisionTreeClassifier(**params, class_weight=class_weight)
    if model_key == "RF":
        return RandomForestClassifier(**params, class_weight=class_weight)
    if model_key == "HGB":
        return HistGradientBoostingClassifier(**params, class_weight=class_weight)
    raise ValueError(f"Unknown model key: {model_key!r}.")


def build_pipeline(
    model_key: str,
    class_weight: str | None,
    features: Sequence[str],
) -> Pipeline:
    """Return an unfitted Pipeline whose preprocessing is fitted only on train."""

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(features)),
            ("model", create_estimator(model_key, class_weight)),
        ]
    )


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute the locked seven multiclass metrics in Dropout/Enrolled/Graduate order."""

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(_CLASS_LABELS),
        average=None,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "dropout_precision": float(precision[DROPOUT_INDEX]),
        "dropout_recall": float(recall[DROPOUT_INDEX]),
        "dropout_f1": float(f1[DROPOUT_INDEX]),
        "enrolled_f1": float(f1[ENROLLED_INDEX]),
        "graduate_f1": float(f1[len(TARGET_LABELS) - 1]),
    }
    assert tuple(metrics) == MULTICLASS_METRIC_KEYS
    assert all(np.isfinite(value) for value in metrics.values())
    return metrics


def cross_validate_config(
    split: DatasetSplits,
    features: Sequence[str],
    model_key: str,
    class_weight: str | None,
) -> dict[str, Any]:
    """Run 5-fold stratified CV using only the training partition."""

    feature_list = list(features)
    X_train = split.X_train.loc[:, feature_list]
    y_train = split.y_train
    splitter = StratifiedKFold(
        n_splits=N_CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds: list[dict[str, Any]] = []
    for fold_number, (fit_idx, valid_idx) in enumerate(
        splitter.split(X_train, y_train), start=1
    ):
        pipeline = build_pipeline(model_key, class_weight, feature_list)
        pipeline.fit(X_train.iloc[fit_idx], y_train[fit_idx])
        y_pred = pipeline.predict(X_train.iloc[valid_idx])
        scores = multiclass_metrics(y_train[valid_idx], y_pred)
        folds.append({"fold": fold_number, **scores})

    mean = {
        key: float(np.mean([fold[key] for fold in folds]))
        for key in MULTICLASS_METRIC_KEYS
    }
    std = {
        key: float(np.std([fold[key] for fold in folds], ddof=CV_STD_DDOF))
        for key in MULTICLASS_METRIC_KEYS
    }
    return {"folds": folds, "mean": mean, "std": std}


def _summarize_holdout(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute held-out metrics, confusion matrix, row shares and Dropout counts."""

    matrix = confusion_matrix(y_true, y_pred, labels=list(_CLASS_LABELS)).astype(np.int64)
    row_sums = matrix.sum(axis=1)
    row_normalized = np.divide(
        matrix,
        row_sums[:, None],
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums[:, None] != 0,
    )
    dropout_tp = int(matrix[DROPOUT_INDEX, DROPOUT_INDEX])
    dropout_fn = int(matrix[DROPOUT_INDEX, :].sum() - dropout_tp)
    dropout_fp = int(matrix[:, DROPOUT_INDEX].sum() - dropout_tp)
    # One-vs-rest true negatives: every actual non-Dropout sample predicted
    # as a non-Dropout class.
    dropout_tn = int(matrix[1:, 1:].sum())
    return {
        "metrics": multiclass_metrics(y_true, y_pred),
        "confusion_matrix": matrix.tolist(),
        "row_normalized": row_normalized.tolist(),
        "dropout_counts": {
            "support": int(row_sums[DROPOUT_INDEX]),
            "tp": dropout_tp,
            "fn": dropout_fn,
            "fp": dropout_fp,
            "tn": dropout_tn,
        },
    }


def _config_id(model_key: str, weight_name: str) -> str:
    """Return the stable identifier for a model/weight configuration."""

    return f"{model_key}::{weight_name}"


def run_experiment1(split: DatasetSplits) -> Experiment1Output:
    """Run CV for all eight configs, lock the CV winner, then evaluate test once."""

    all_features = tuple(split.X_train.columns)
    configurations: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        for class_weight, weight_name in WEIGHT_SETTINGS:
            cv_result = cross_validate_config(
                split, all_features, spec.key, class_weight
            )
            configurations.append(
                {
                    "config_id": _config_id(spec.key, weight_name),
                    "model": spec.key,
                    "model_display": spec.display_name,
                    "weighting": weight_name,
                    "class_weight": class_weight,
                    "cv": cv_result,
                }
            )
    assert len(configurations) == len(MODEL_SPECS) * len(WEIGHT_SETTINGS) == 8

    def _cv_rank_key(index: int) -> tuple[float, float, float, int]:
        """CV-only total ordering: Macro-F1, Dropout F1, Accuracy, config order."""

        cv_mean = configurations[index]["cv"]["mean"]
        return (
            -cv_mean["macro_f1"],
            -cv_mean["dropout_f1"],
            -cv_mean["accuracy"],
            index,
        )

    ranked_indices = sorted(range(len(configurations)), key=_cv_rank_key)
    best = configurations[ranked_indices[0]]
    selection = {
        "rule": SELECTION_RULE,
        "criterion_fields": [
            "cv.mean.macro_f1",
            "cv.mean.dropout_f1",
            "cv.mean.accuracy",
        ],
        "selection_data": "training partition only (StratifiedKFold, n_splits=5)",
        "ranking": [configurations[i]["config_id"] for i in ranked_indices],
        "best_config_id": best["config_id"],
        "best_model": best["model"],
        "best_model_display": best["model_display"],
        "best_class_weight": best["class_weight"],
        "best_weighting": best["weighting"],
        "best_cv_mean": dict(best["cv"]["mean"]),
    }

    # The configuration lock happened above using CV fields only.  Only now
    # do we fit all eight configurations on the full training partition and
    # touch the held-out test set, once per configuration.
    for configuration in configurations:
        pipeline = build_pipeline(
            configuration["model"],
            configuration["class_weight"],
            all_features,
        )
        pipeline.fit(split.X_train.loc[:, list(all_features)], split.y_train)
        y_pred = pipeline.predict(split.X_test.loc[:, list(all_features)])
        configuration["test"] = _summarize_holdout(split.y_test, y_pred)

    metrics = {
        "selection": selection,
        "configuration_order": [item["config_id"] for item in configurations],
        "configurations": configurations,
    }
    return Experiment1Output(
        metrics=metrics,
        best_model=best["model"],
        best_class_weight=best["class_weight"],
        best_config_id=best["config_id"],
    )


def run_experiment2(
    split: DatasetSplits,
    feature_subsets: Mapping[str, tuple[str, ...]],
    best_model: str,
    best_class_weight: str | None,
) -> Experiment2Output:
    """Refit the locked configuration from scratch on the five locked subsets."""

    stages: list[dict[str, Any]] = []
    runtime: dict[str, StageRuntime] = {}
    for stage in STAGE_ORDER:
        features = tuple(feature_subsets[stage])
        feature_list = list(features)
        cv_result = cross_validate_config(
            split, features, best_model, best_class_weight
        )
        pipeline = build_pipeline(best_model, best_class_weight, features)
        pipeline.fit(split.X_train.loc[:, feature_list], split.y_train)
        y_pred = pipeline.predict(split.X_test.loc[:, feature_list])
        test_result = _summarize_holdout(split.y_test, y_pred)
        stages.append(
            {
                "stage": stage,
                "n_features": len(features),
                "features": feature_list,
                "cv": cv_result,
                "test": test_result,
            }
        )
        runtime[stage] = StageRuntime(
            stage=stage,
            features=features,
            pipeline=pipeline,
            y_pred=np.asarray(y_pred, dtype=np.int64),
        )
    assert [stage["stage"] for stage in stages] == list(STAGE_ORDER)
    metrics = {
        "model_config": {
            "model": best_model,
            "class_weight": best_class_weight,
            "config_id": _config_id(
                best_model,
                "balanced" if best_class_weight == "balanced" else "unweighted",
            ),
        },
        "stage_order": list(STAGE_ORDER),
        "stages": stages,
    }
    return Experiment2Output(metrics=metrics, runtime=runtime)


def _error_analysis_record(
    stage: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Summarize a 3x3 confusion matrix, per-class recall and Enrolled errors."""

    matrix = confusion_matrix(y_true, y_pred, labels=list(_CLASS_LABELS)).astype(np.int64)
    row_sums = matrix.sum(axis=1)
    diagonal = np.diag(matrix)
    recall_by_class = {
        label: float(diagonal[index] / row_sums[index]) if row_sums[index] else 0.0
        for index, label in enumerate(TARGET_LABELS)
    }
    total_errors = int(matrix.sum() - diagonal.sum())
    enrolled_true_errors = int(
        matrix[ENROLLED_INDEX, :].sum() - matrix[ENROLLED_INDEX, ENROLLED_INDEX]
    )
    enrolled_pred_errors = int(
        matrix[:, ENROLLED_INDEX].sum() - matrix[ENROLLED_INDEX, ENROLLED_INDEX]
    )
    enrolled_involved_errors = enrolled_true_errors + enrolled_pred_errors
    row_normalized = np.divide(
        matrix,
        row_sums[:, None],
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums[:, None] != 0,
    )
    return {
        "stage": stage,
        "n_samples": int(matrix.sum()),
        "class_order": list(TARGET_LABELS),
        "confusion_matrix": matrix.tolist(),
        "row_normalized": row_normalized.tolist(),
        "recall_by_class": recall_by_class,
        "total_errors": total_errors,
        "enrolled_true_errors": enrolled_true_errors,
        "enrolled_pred_errors": enrolled_pred_errors,
        "enrolled_involved_errors": enrolled_involved_errors,
        "enrolled_involved_error_share": (
            float(enrolled_involved_errors / total_errors) if total_errors else 0.0
        ),
        "error_share_denominator": "all misclassified test samples (total_errors)",
    }


def _binary_target(target: np.ndarray) -> np.ndarray:
    """Collapse Enrolled and Graduate into Non-Dropout (0); Dropout remains 1."""

    return (target == DROPOUT_INDEX).astype(np.int64)


def run_experiment3(
    split: DatasetSplits,
    experiment2: Experiment2Output,
    feature_subsets: Mapping[str, tuple[str, ...]],
    best_model: str,
    best_class_weight: str | None,
) -> Experiment3Output:
    """Analyze B1/C errors and fit the two fixed-family binary sensitivity models."""

    error_records: list[dict[str, Any]] = []
    for stage in ERROR_ANALYSIS_STAGES:
        error_records.append(
            _error_analysis_record(
                stage, split.y_test, experiment2.runtime[stage].y_pred
            )
        )

    y_binary_train = _binary_target(split.y_train)
    y_binary_test = _binary_target(split.y_test)
    artifact: dict[str, np.ndarray] = {
        "y_true": y_binary_test.copy(),
        "test_indices": split.test_indices.copy(),
    }
    binary_records: list[dict[str, Any]] = []
    for stage in ERROR_ANALYSIS_STAGES:
        feature_list = list(feature_subsets[stage])
        pipeline = build_pipeline(best_model, best_class_weight, feature_list)
        pipeline.fit(split.X_train.loc[:, feature_list], y_binary_train)
        fitted_model = pipeline.named_steps["model"]
        assert np.array_equal(np.asarray(fitted_model.classes_), np.asarray(_BINARY_LABELS))
        y_score = np.asarray(
            pipeline.predict_proba(split.X_test.loc[:, feature_list])[
                :, _POSITIVE_BINARY_LABEL
            ],
            dtype=np.float64,
        )
        y_pred = np.asarray(pipeline.predict(split.X_test.loc[:, feature_list]), dtype=np.int64)
        binary_matrix = confusion_matrix(
            y_binary_test, y_pred, labels=list(_BINARY_LABELS)
        ).astype(np.int64)
        metric_values = {
            "dropout_precision": float(
                precision_score(
                    y_binary_test,
                    y_pred,
                    pos_label=_POSITIVE_BINARY_LABEL,
                    zero_division=0,
                )
            ),
            "dropout_recall": float(
                recall_score(
                    y_binary_test,
                    y_pred,
                    pos_label=_POSITIVE_BINARY_LABEL,
                    zero_division=0,
                )
            ),
            "dropout_f1": float(
                f1_score(
                    y_binary_test,
                    y_pred,
                    pos_label=_POSITIVE_BINARY_LABEL,
                    zero_division=0,
                )
            ),
            "roc_auc": float(roc_auc_score(y_binary_test, y_score)),
            "pr_auc": float(average_precision_score(y_binary_test, y_score)),
        }
        assert tuple(metric_values) == BINARY_METRIC_KEYS
        assert all(np.isfinite(value) for value in metric_values.values())
        score_key = f"y_score_{stage}"
        prediction_key = f"y_pred_{stage}"
        artifact[score_key] = y_score
        artifact[prediction_key] = y_pred
        binary_records.append(
            {
                "stage": stage,
                "n_samples": len(y_binary_test),
                "positives": int(y_binary_test.sum()),
                "negatives": int(len(y_binary_test) - y_binary_test.sum()),
                "metrics": metric_values,
                "confusion_matrix": binary_matrix.tolist(),
                "confusion_matrix_labels": ["Non-Dropout", "Dropout"],
                "score_key": score_key,
                "prediction_key": prediction_key,
            }
        )

    metrics = {
        "error_analysis": error_records,
        "binary_sensitivity": {
            "task": "Dropout=1 vs Non-Dropout=0",
            "positive_class": "Dropout",
            "negative_class": "Non-Dropout",
            "fixed_model_config": {
                "model": best_model,
                "class_weight": best_class_weight,
            },
            "roc_auc_estimator": "sklearn.metrics.roc_auc_score",
            "pr_auc_estimator": "sklearn.metrics.average_precision_score",
            "predictions_artifact": BINARY_ARTIFACT_RELATIVE,
            "models": binary_records,
        },
    }
    return Experiment3Output(metrics=metrics, binary_artifact=artifact)


def _encoded_layout(
    preprocessor: ColumnTransformer,
    features: Sequence[str],
) -> tuple[list[str], np.ndarray]:
    """Map every transformed column back to its raw feature by exact block layout."""

    feature_list = list(features)
    feature_position = {name: index for index, name in enumerate(feature_list)}
    encoded_names = [str(name) for name in preprocessor.get_feature_names_out()]
    encoded_to_raw = np.full(len(encoded_names), -1, dtype=np.int64)
    nominal_cols = [col for col in feature_list if col in _NOMINAL_SET]
    binary_cols = [col for col in feature_list if col in _BINARY_SET]
    numeric_cols = [col for col in feature_list if col in _NUMERIC_SET]
    indices = preprocessor.output_indices_

    if nominal_cols:
        nominal_pipeline = preprocessor.named_transformers_["nominal"]
        encoder = nominal_pipeline.named_steps["onehot"]
        cursor = indices["nominal"].start
        for col, categories in zip(nominal_cols, encoder.categories_, strict=True):
            count = len(categories)
            encoded_to_raw[cursor : cursor + count] = feature_position[col]
            cursor += count
        assert cursor == indices["nominal"].stop
    for block_name, cols in (("binary", binary_cols), ("numeric", numeric_cols)):
        if cols:
            block_slice = indices[block_name]
            assert block_slice.stop - block_slice.start == len(cols)
            encoded_to_raw[block_slice.start : block_slice.stop] = [
                feature_position[col] for col in cols
            ]
    assert np.all(encoded_to_raw >= 0)
    assert len(encoded_names) == len(encoded_to_raw)
    return encoded_names, encoded_to_raw


def _coerce_dropout_shap(
    raw_shap_values: Any,
    n_samples: int,
    n_encoded_features: int,
    dropout_index: int,
) -> np.ndarray:
    """Normalize old list and new (N, F, C) SHAP outputs to the Dropout class."""

    values = raw_shap_values
    if hasattr(values, "values") and not isinstance(values, np.ndarray):
        values = values.values
    if isinstance(values, list):
        if dropout_index >= len(values):
            raise ValueError("SHAP list does not contain the Dropout class.")
        class_values = np.asarray(values[dropout_index], dtype=np.float64)
        if class_values.ndim != 2:
            raise ValueError("Unexpected SHAP list element shape.")
    else:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 3:
            if array.shape[:2] != (n_samples, n_encoded_features):
                raise ValueError(
                    "Unexpected 3-D SHAP shape; expected (N, F, C) for new shap."
                )
            if dropout_index >= array.shape[2]:
                raise ValueError("SHAP array does not contain the Dropout class.")
            class_values = array[:, :, dropout_index]
        elif array.ndim == 2:
            # Some versions may already return a single-class matrix; accept
            # it only when its dimensions match the transformed test matrix.
            class_values = array
        else:
            raise ValueError("Unexpected SHAP output dimensionality.")
    if class_values.shape != (n_samples, n_encoded_features):
        raise ValueError(
            f"Unexpected Dropout SHAP shape {class_values.shape}; "
            f"expected {(n_samples, n_encoded_features)}."
        )
    return np.ascontiguousarray(class_values, dtype=np.float64)


def _shap_base_value(expected_value: Any, dropout_index: int) -> float:
    """Select the Dropout-class scalar expected value from shap's return value."""

    flat = np.asarray(expected_value, dtype=np.float64).reshape(-1)
    if flat.size == 1:
        return float(flat[0])
    if flat.size <= dropout_index:
        raise ValueError("SHAP expected_value does not contain the Dropout class.")
    return float(flat[dropout_index])


def _dropout_output_space(
    model_key: str,
    estimator: Any,
    X_encoded: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Compute the exact model output space required for SHAP additivity."""

    classes = np.asarray(estimator.classes_)
    if DROPOUT_INDEX not in classes:
        raise ValueError("Dropout class missing from fitted estimator classes.")
    class_column = int(np.flatnonzero(classes == DROPOUT_INDEX)[0])
    if model_key in _PROBABILITY_SPACE_MODELS:
        probabilities = np.asarray(estimator.predict_proba(X_encoded), dtype=np.float64)
        output = probabilities[:, class_column]
        space = "predict_proba[:, Dropout]"
    elif model_key in _MARGIN_SPACE_MODELS:
        scores = np.asarray(estimator.decision_function(X_encoded), dtype=np.float64)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        output = scores[:, class_column]
        space = "decision_function (raw margin)"
    else:
        raise ValueError(f"Unsupported model family for SHAP: {model_key!r}.")
    return np.asarray(output, dtype=np.float64).reshape(-1), space


def _direction_metrics(
    raw_test: pd.DataFrame,
    grouped_shap: np.ndarray,
    features: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Compute Spearman direction diagnostics only for numeric/binary raw features."""

    direction: dict[str, dict[str, Any]] = {}
    for column_index, col in enumerate(features):
        if col in _NOMINAL_SET:
            continue
        values = raw_test[col].to_numpy(dtype=np.float64)
        signed_shap = grouped_shap[:, column_index]
        if values.size < 2 or float(np.ptp(values)) == 0.0:
            direction[col] = {
                "spearman_rho": None,
                "p_value": None,
                "status": "undefined_constant_feature",
                "n": int(values.size),
            }
            continue
        result = spearmanr(values, signed_shap)
        rho = float(result.statistic)
        p_value = float(result.pvalue)
        if not (np.isfinite(rho) and np.isfinite(p_value)):
            direction[col] = {
                "spearman_rho": None,
                "p_value": None,
                "status": "undefined_non_finite",
                "n": int(values.size),
            }
            continue
        direction[col] = {
            "spearman_rho": rho,
            "p_value": p_value,
            "status": "computed",
            "n": int(values.size),
        }
    return direction


def run_experiment4(
    split: DatasetSplits,
    experiment2: Experiment2Output,
    best_model: str,
    feature_lookup: Mapping[str, Mapping[str, Any]],
) -> Experiment4Output:
    """Explain every held-out sample for B1 and C with signed-summed one-hot SHAP."""

    records: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, np.ndarray]] = {}
    for stage in SHAP_STAGES:
        runtime = experiment2.runtime[stage]
        features = runtime.features
        feature_list = list(features)
        preprocessor = runtime.pipeline.named_steps["preprocessor"]
        estimator = runtime.pipeline.named_steps["model"]
        X_train_raw = split.X_train.loc[:, feature_list]
        X_test_raw = split.X_test.loc[:, feature_list]
        X_train_encoded = np.asarray(
            preprocessor.transform(X_train_raw), dtype=np.float64
        )
        X_test_encoded = np.asarray(
            preprocessor.transform(X_test_raw), dtype=np.float64
        )
        encoded_names, encoded_to_raw = _encoded_layout(preprocessor, features)
        n_samples, n_encoded_features = X_test_encoded.shape
        assert n_samples == len(split.y_test)
        assert len(encoded_names) == n_encoded_features

        if best_model in _TREE_EXPLAINER_MODELS:
            explainer_name = "TreeExplainer"
            explainer = shap.TreeExplainer(
                estimator,
                feature_perturbation="tree_path_dependent",
                model_output="raw",
            )
        elif best_model == "LR":
            explainer_name = "LinearExplainer"
            background = shap.maskers.Independent(
                X_train_encoded, max_samples=X_train_encoded.shape[0]
            )
            explainer = shap.LinearExplainer(estimator, background)
        else:
            raise ValueError(f"SHAP explainer unavailable for model {best_model!r}.")

        raw_shap = explainer.shap_values(X_test_encoded)
        shap_dropout = _coerce_dropout_shap(
            raw_shap, n_samples, n_encoded_features, DROPOUT_INDEX
        )
        assert np.all(np.isfinite(shap_dropout))
        base_value = _shap_base_value(explainer.expected_value, DROPOUT_INDEX)

        # Core mathematical rule: signed within-sample sum over all encoded
        # columns belonging to one raw feature, and only then abs + mean.
        n_raw_features = len(features)
        grouped_shap = np.zeros((n_samples, n_raw_features), dtype=np.float64)
        for raw_index in range(n_raw_features):
            encoded_mask = encoded_to_raw == raw_index
            assert np.any(encoded_mask)
            grouped_shap[:, raw_index] = shap_dropout[:, encoded_mask].sum(axis=1)
        mean_abs_shap = np.mean(np.abs(grouped_shap), axis=0)
        assert mean_abs_shap.shape == (n_raw_features,)

        model_output, output_space = _dropout_output_space(
            best_model, estimator, X_test_encoded
        )
        additive_values = base_value + np.sum(grouped_shap, axis=1)
        max_additivity_error = float(
            np.max(np.abs(additive_values - model_output))
        )
        assert np.isfinite(max_additivity_error)
        assert max_additivity_error < SHAP_ADDITIVITY_TOLERANCE

        direction = _direction_metrics(X_test_raw, grouped_shap, features)
        ordered_indices = sorted(
            range(n_raw_features),
            key=lambda index: (-float(mean_abs_shap[index]), index),
        )
        top_indices = ordered_indices[:SHAP_TOP_K]
        top_features: list[dict[str, Any]] = []
        feature_importance: list[dict[str, Any]] = []
        for raw_index, col in enumerate(features):
            meta = feature_lookup[col]
            feature_importance.append(
                {
                    "feature": col,
                    "stage_group": meta["stage_group"],
                    "encoding": meta["encoding"],
                    "mean_abs_shap": float(mean_abs_shap[raw_index]),
                }
            )
        for rank, raw_index in enumerate(top_indices, start=1):
            col = features[raw_index]
            meta = feature_lookup[col]
            direction_info = direction.get(col)
            top_features.append(
                {
                    "rank": rank,
                    "feature": col,
                    "stage_group": meta["stage_group"],
                    "encoding": meta["encoding"],
                    "mean_abs_shap": float(mean_abs_shap[raw_index]),
                    "spearman_rho": (
                        direction_info["spearman_rho"] if direction_info else None
                    ),
                    "spearman_p_value": (
                        direction_info["p_value"] if direction_info else None
                    ),
                    "direction_status": (
                        direction_info["status"]
                        if direction_info
                        else "not_applicable_nominal"
                    ),
                    "direction_scope": (
                        "numeric_or_binary_raw_value_vs_signed_grouped_shap"
                        if direction_info
                        else "not_applicable_nominal"
                    ),
                }
            )

        encoded_counts = np.bincount(
            encoded_to_raw, minlength=n_raw_features
        ).astype(np.int64)
        record = {
            "stage": stage,
            "n_samples": int(n_samples),
            "model": best_model,
            "explainer": explainer_name,
            "shap_output_space": output_space,
            "n_raw_features": n_raw_features,
            "n_encoded_features": int(n_encoded_features),
            "base_value": float(base_value),
            "max_additivity_error": max_additivity_error,
            "additivity_tolerance": SHAP_ADDITIVITY_TOLERANCE,
            "additivity_passed": bool(
                max_additivity_error < SHAP_ADDITIVITY_TOLERANCE
            ),
            "grouping_method": "signed_sum_then_abs_mean",
            "grouping_rule": GROUPING_RULE,
            "encoded_columns_per_raw_feature": {
                col: int(encoded_counts[index])
                for index, col in enumerate(features)
            },
            "top_k": SHAP_TOP_K,
            "top_features": top_features,
            "feature_importance": feature_importance,
            "directionality": {
                "scope": DIRECTION_DISCLAIMER,
                "n_samples_per_computed_correlation": int(n_samples),
                "features": direction,
            },
            "artifact": SHAP_ARTIFACT_RELATIVES[stage],
        }
        records.append(record)
        artifacts[stage] = {
            "shap_dropout": np.asarray(shap_dropout, dtype=np.float64),
            "grouped_shap": np.asarray(grouped_shap, dtype=np.float64),
            "base_value": np.asarray(base_value, dtype=np.float64),
            "encoded_to_raw": np.asarray(encoded_to_raw, dtype=np.int64),
            "model_output": np.asarray(model_output, dtype=np.float64),
            "raw_values": np.asarray(X_test_raw.to_numpy(), dtype=np.float64),
            "raw_feature_names": np.asarray(feature_list, dtype=str),
            "encoded_feature_names": np.asarray(encoded_names, dtype=str),
            "test_indices": np.asarray(split.test_indices, dtype=np.int64),
        }

    metrics = {
        "sample_count": len(split.y_test),
        "sample_scope": "all held-out test samples; no subsampling",
        "grouping_rule": GROUPING_RULE,
        "direction_disclaimer": DIRECTION_DISCLAIMER,
        "additivity_tolerance": SHAP_ADDITIVITY_TOLERANCE,
        "models": records,
    }
    return Experiment4Output(metrics=metrics, artifacts=artifacts)


def _rate(numerator: int, denominator: int) -> float:
    """Return a zero-division-safe rate rounded only by JSON serialization."""

    return float(numerator / denominator) if denominator else 0.0


def _subgroup_record(
    label: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute subgroup composition, true/predicted rates, recall, precision, FPR."""

    actual_dropout = y_true == DROPOUT_INDEX
    predicted_dropout = y_pred == DROPOUT_INDEX
    tp = int(np.sum(actual_dropout & predicted_dropout))
    fn = int(np.sum(actual_dropout & ~predicted_dropout))
    fp = int(np.sum(~actual_dropout & predicted_dropout))
    tn = int(np.sum(~actual_dropout & ~predicted_dropout))
    n_samples = len(y_true)
    assert tp + fn + fp + tn == n_samples
    return {
        "group": label,
        "n": n_samples,
        "true_dropout_rate": _rate(tp + fn, n_samples),
        "predicted_dropout_rate": _rate(tp + fp, n_samples),
        "dropout_recall": _rate(tp, tp + fn),
        "dropout_precision": _rate(tp, tp + fp),
        "fpr": _rate(fp, fp + tn),
        "counts": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def run_experiment5(
    split: DatasetSplits,
    experiment2: Experiment2Output,
    best_model: str,
) -> dict[str, Any]:
    """Audit subgroup dropout recall and FPR for B1 (primary) and C on test."""

    X_test = split.X_test
    y_true = split.y_test
    models: list[dict[str, Any]] = []
    for stage in ERROR_ANALYSIS_STAGES:
        y_pred = experiment2.runtime[stage].y_pred
        dimensions: list[dict[str, Any]] = []
        for dimension in FAIRNESS_DIMENSIONS:
            values = X_test[dimension].to_numpy(dtype=np.float64)
            if dimension == "Gender":
                group_specs = [
                    ("0", values == 0.0),
                    ("1", values == 1.0),
                ]
            elif dimension == "Age at enrollment":
                group_specs = [
                    (
                        AGE_YOUNGER_LABEL,
                        values <= float(AGE_SPLIT_THRESHOLD),
                    ),
                    (
                        AGE_OLDER_LABEL,
                        values > float(AGE_SPLIT_THRESHOLD),
                    ),
                ]
            else:
                group_specs = [
                    ("0", values == 0.0),
                    ("1", values == 1.0),
                ]
            mask_sum = np.zeros(len(y_true), dtype=np.int64)
            groups: list[dict[str, Any]] = []
            for label, mask in group_specs:
                mask = np.asarray(mask, dtype=bool)
                assert int(mask.sum()) > 0, (
                    f"Empty subgroup: dimension={dimension!r}, group={label!r}."
                )
                mask_sum += mask.astype(np.int64)
                groups.append(
                    _subgroup_record(label, y_true[mask], y_pred[mask])
                )
            assert np.all(mask_sum == 1), (
                f"Subgroups do not partition the test set for {dimension!r}."
            )
            recalls = [group["dropout_recall"] for group in groups]
            fprs = [group["fpr"] for group in groups]
            dimensions.append(
                {
                    "dimension": dimension,
                    "raw_feature": dimension,
                    "groups": groups,
                    "dropout_recall_gap": float(max(recalls) - min(recalls)),
                    "fpr_gap": float(max(fprs) - min(fprs)),
                    "gap_definition": GAP_DEFINITION,
                }
            )
        models.append(
            {
                "stage": stage,
                "model": best_model,
                "n_samples": len(y_true),
                "dimensions": dimensions,
            }
        )
    return {
        "n_samples": len(y_true),
        "models": models,
        "fpr_definition": "FP / (FP + TN), where positive means predicted Dropout",
        "gap_definition": GAP_DEFINITION,
    }

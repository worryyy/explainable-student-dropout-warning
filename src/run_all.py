"""One-command experiment entry point.

Run with ``python src/run_all.py``.  The script validates the raw data,
executes Experiments 1–5 exactly once, writes ``outputs/metrics.json`` as the
single source of truth for aggregate results, exports full per-sample audit
artifacts, then generates every Markdown table and all six 300-dpi figures
from the serialized metrics and artifacts.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ARTIFACTS_DIR,
    BINARY_ARTIFACT_RELATIVE,
    DATA_PATH,
    ENV_INFO_PATH,
    METRIC_DECIMALS,
    METRICS_PATH,
    OUTPUTS_DIR,
    RANDOM_STATE,
    SHAP_ARTIFACT_RELATIVES,
    SHAP_DECIMALS,
    TABLE_FILES,
    TABLES_DIR,
    TARGET_COLUMN,
    TEST_PREDICTIONS_ARTIFACT_RELATIVE,
    TEST_SIZE,
    WEIGHT_DISPLAY,
)
from src.data_prep import (
    DatasetSplits,
    data_contract_metrics,
    load_dataset,
    make_feature_subsets,
    split_dataset,
)
from src.experiments import (
    Experiment1Output,
    Experiment2Output,
    Experiment3Output,
    Experiment4Output,
    run_experiment1,
    run_experiment2,
    run_experiment3,
    run_experiment4,
    run_experiment5,
)
from src.plotting import generate_all_figures

_SCHEMA_VERSION: str = "1.0"
_UTF8: str = "utf-8"
_JSON_INDENT: int = 2
_ENV_PACKAGE_NAMES: dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "shap": "shap",
    "matplotlib": "matplotlib",
    "scipy": "scipy",
}


def _to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into strict JSON values."""

    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _to_jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite float cannot be written to strict JSON.")
    return value


def _write_json(path: Path, payload: Any) -> None:
    """Atomically write strict UTF-8 JSON (no NaN/Infinity)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding=_UTF8, newline="\n") as handle:
        json.dump(
            _to_jsonable(payload),
            handle,
            ensure_ascii=False,
            allow_nan=False,
            indent=_JSON_INDENT,
        )
        handle.write("\n")
    temporary.replace(path)


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Atomically save an uncompressed-object-safe compressed NPZ artifact."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **{key: np.asarray(value) for key, value in arrays.items()})
    temporary.replace(path)


def collect_environment_info() -> dict[str, Any]:
    """Collect exact runtime and library versions without timestamps."""

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }
    for public_name, distribution_name in _ENV_PACKAGE_NAMES.items():
        info[public_name] = importlib.metadata.version(distribution_name)
    info["random_state"] = RANDOM_STATE
    return info


def _split_metrics(split: DatasetSplits) -> dict[str, Any]:
    """Assemble auditable split facts from the already validated arrays."""

    train_counts = np.bincount(split.y_train, minlength=3).astype(int).tolist()
    test_counts = np.bincount(split.y_test, minlength=3).astype(int).tolist()
    return {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "realized_test_fraction": float(
            len(split.test_indices) / (len(split.train_indices) + len(split.test_indices))
        ),
        "stratify_on": TARGET_COLUMN,
        "train_n": len(split.train_indices),
        "test_n": len(split.test_indices),
        "train_class_counts": train_counts,
        "test_class_counts": test_counts,
        "train_indices": split.train_indices.astype(int).tolist(),
        "test_indices": split.test_indices.astype(int).tolist(),
        "indices_disjoint": bool(
            np.intersect1d(split.train_indices, split.test_indices).size == 0
        ),
        "indices_cover_all": bool(
            np.array_equal(
                np.sort(np.concatenate([split.train_indices, split.test_indices])),
                np.arange(len(split.train_indices) + len(split.test_indices)),
            )
        ),
    }


def _markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> str:
    """Render a deterministic GitHub-flavoured Markdown table."""

    def clean(cell: Any) -> str:
        return str(cell).replace("|", "\\|").replace("\n", "<br>")

    lines = [
        "| " + " | ".join(clean(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(clean(cell) for cell in row) + " |" for row in rows
    )
    return "\n".join(lines)


def _fmt_metric(value: float) -> str:
    """Format metrics using exactly four decimals."""

    return f"{float(value):.{METRIC_DECIMALS}f}"


def _fmt_shap(value: float) -> str:
    """Format SHAP importance using exactly five decimals."""

    return f"{float(value):.{SHAP_DECIMALS}f}"


def _mean_std(mean: float, std: float) -> str:
    """Format a CV mean and population standard deviation as mean ± std."""

    return f"{_fmt_metric(mean)} ± {_fmt_metric(std)}"


def _class_weight_label(class_weight: str | None) -> str:
    """Map the estimator class_weight parameter to its display label."""

    if class_weight is None:
        return WEIGHT_DISPLAY["unweighted"]
    return WEIGHT_DISPLAY[class_weight]


def _write_table(tables_dir: Path, key: str, lines: Sequence[str]) -> Path:
    """Write one Markdown table generated exclusively from serialized metrics."""

    path = tables_dir / TABLE_FILES[key]
    path.write_text("\n".join(lines).rstrip() + "\n", encoding=_UTF8, newline="\n")
    return path


def generate_tables(
    metrics: Mapping[str, Any],
    tables_dir: Path = TABLES_DIR,
) -> list[Path]:
    """Generate every Markdown deliverable directly from metrics.json content."""

    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    data = metrics["data"]

    # ------------------------------------------------------------------
    # Target distribution
    # ------------------------------------------------------------------
    target_rows = [
        [
            label,
            f"{int(count):,}",
            _fmt_metric(share),
        ]
        for label, count, share in zip(
            data["target_order"],
            data["target_counts"],
            data["target_proportions"],
            strict=True,
        )
    ]
    written.append(
        _write_table(
            tables_dir,
            "target_distribution",
            [
                "# Target Class Distribution",
                "",
                (f"Full dataset: N = {int(data['n_samples']):,}; "
                f"missing values = {int(data['n_missing'])}; "
                f"duplicate rows = {int(data['n_duplicate_rows'])}."),
                "",
                _markdown_table(["Class", "Count", "Share"], target_rows),
                "",
                "Share is the class count divided by the full-dataset N; displayed with four decimals.",
            ],
        )
    )

    # ------------------------------------------------------------------
    # Feature dictionary (all 36 columns)
    # ------------------------------------------------------------------
    dictionary_rows = [
        [
            record["index"],
            record["raw_name"],
            record["stage_group"],
            record["unique_count"],
            record["encoding_method"],
        ]
        for record in data["feature_dictionary"]
    ]
    written.append(
        _write_table(
            tables_dir,
            "feature_dictionary",
            [
                "# Feature Dictionary: All 36 Raw Features",
                "",
                (f"Full dataset: N = {int(data['n_samples']):,}. "
                "Stage groups are mutually exclusive and exhaustive: "
                f"ENTRY_STRICT = {data['feature_group_counts']['ENTRY_STRICT']}, "
                f"FIN_MACRO = {data['feature_group_counts']['FIN_MACRO']}, "
                f"SEM1 = {data['feature_group_counts']['SEM1']}, "
                f"SEM2 = {data['feature_group_counts']['SEM2']}. "
                "Encoding groups are also mutually exclusive and exhaustive: "
                f"NOMINAL = {data['encoding_group_counts']['NOMINAL']}, "
                f"BINARY = {data['encoding_group_counts']['BINARY']}, "
                f"NUMERIC = {data['encoding_group_counts']['NUMERIC']}."),
                "",
                _markdown_table(
                    ["Index", "Raw Feature", "Stage Group", "Unique Values", "Encoding Method"],
                    dictionary_rows,
                ),
                "",
                ("Unique values are counted on the full raw dataset before splitting. "
                "Imputers remain inside each Pipeline as an inference fallback, although "
                "the observed dataset has zero missing values."),
            ],
        )
    )

    # ------------------------------------------------------------------
    # Experiment 1: 5-fold CV and held-out test
    # ------------------------------------------------------------------
    experiment1 = metrics["experiment1"]
    best_id = experiment1["selection"]["best_config_id"]
    cv_headers = [
        "Model",
        "Weighting",
        "Accuracy",
        "Macro-F1",
        "Dropout Precision",
        "Dropout Recall",
        "Dropout F1",
        "Enrolled F1",
        "Graduate F1",
    ]
    cv_metric_keys = [
        "accuracy",
        "macro_f1",
        "dropout_precision",
        "dropout_recall",
        "dropout_f1",
        "enrolled_f1",
        "graduate_f1",
    ]
    cv_rows = []
    for configuration in experiment1["configurations"]:
        selected = configuration["config_id"] == best_id
        cv = configuration["cv"]
        cv_rows.append(
            [
                configuration["model"] + (" (selected)" if selected else ""),
                _class_weight_label(configuration["class_weight"]),
                *[
                    _mean_std(cv["mean"][key], cv["std"][key])
                    for key in cv_metric_keys
                ],
            ]
        )
    fold_count = len(experiment1["configurations"][0]["cv"]["folds"])
    written.append(
        _write_table(
            tables_dir,
            "exp1_cv",
            [
                "# Experiment 1: Five-Fold Stratified Cross-Validation",
                "",
                (f"Training set only: N = {int(data['split']['train_n']):,}; "
                f"folds = {fold_count}; random_state = {int(metrics['random_state'])}; "
                f"standard deviation uses ddof = {int(data['cv_std_ddof'])} (population std)."),
                "",
                "Selection rule: " + str(experiment1["selection"]["rule"]),
                "",
                _markdown_table(cv_headers, cv_rows),
                "",
                ("Each cell is CV mean ± std. The row marked (selected) is the unique "
                "configuration chosen from these CV values before any test evaluation."),
            ],
        )
    )

    test_rows = []
    for configuration in experiment1["configurations"]:
        selected = configuration["config_id"] == best_id
        test_metrics = configuration["test"]["metrics"]
        test_rows.append(
            [
                configuration["model"] + (" (selected)" if selected else ""),
                _class_weight_label(configuration["class_weight"]),
                *[_fmt_metric(test_metrics[key]) for key in cv_metric_keys],
            ]
        )
    written.append(
        _write_table(
            tables_dir,
            "exp1_test",
            [
                "# Experiment 1: Held-Out Test Evaluation of All Eight Configurations",
                "",
                (f"Held-out test set: N = {int(data['split']['test_n']):,}. "
                "All eight configurations were refitted on the full training partition "
                "after the CV winner was locked. Test metrics were never used for selection."),
                "",
                _markdown_table(cv_headers, test_rows),
                "",
                ("The row marked (selected) is the CV-locked configuration; every value "
                "is read from outputs/metrics.json and displayed with four decimals."),
            ],
        )
    )

    # ------------------------------------------------------------------
    # Experiment 2: five-stage early warning
    # ------------------------------------------------------------------
    experiment2 = metrics["experiment2"]
    stage_cv_rows = []
    for stage in experiment2["stages"]:
        cv = stage["cv"]
        stage_cv_rows.append(
            [
                stage["stage"],
                stage["n_features"],
                *[
                    _mean_std(cv["mean"][key], cv["std"][key])
                    for key in cv_metric_keys
                ],
            ]
        )
    fixed = experiment2["model_config"]
    written.append(
        _write_table(
            tables_dir,
            "exp2_cv",
            [
                "# Experiment 2: Five-Stage Early-Warning Cross-Validation",
                "",
                (f"Fixed CV-selected configuration: {fixed['config_id']} "
                f"(model = {fixed['model']}, class_weight = {fixed['class_weight']}). "
                f"Training set only: N = {int(data['split']['train_n']):,}; "
                f"each stage is refitted from scratch with the same stratified folds "
                f"(random_state = {int(metrics['random_state'])})."),
                "",
                _markdown_table(["Stage", "Raw Features", *cv_headers[2:]], stage_cv_rows),
                "",
                ("Each cell is CV mean ± std. Stage definitions: A0 = ENTRY_STRICT; "
                "A1 = A0 + FIN_MACRO; B0 = A0 + SEM1; B1 = A1 + SEM1; C = all 36 raw features."),
            ],
        )
    )

    stage_test_rows = []
    for stage in experiment2["stages"]:
        test_metrics = stage["test"]["metrics"]
        counts = stage["test"]["dropout_counts"]
        stage_test_rows.append(
            [
                stage["stage"],
                stage["n_features"],
                *[_fmt_metric(test_metrics[key]) for key in cv_metric_keys],
                counts["tp"],
                counts["fn"],
                counts["fp"],
            ]
        )
    written.append(
        _write_table(
            tables_dir,
            "exp2_test",
            [
                "# Experiment 2: Five-Stage Early-Warning Held-Out Test Results",
                "",
                (f"Fixed configuration: {fixed['config_id']}; held-out test set: "
                f"N = {int(data['split']['test_n']):,}. "
                f"True Dropout support = {int(experiment2['stages'][0]['test']['dropout_counts']['support'])}. "
                "TP/FN/FP count actual Dropout students correctly detected, actual Dropout "
                "students missed, and non-Dropout students flagged as Dropout."),
                "",
                _markdown_table(
                    [
                        "Stage",
                        "Raw Features",
                        *cv_headers[2:],
                        "Dropout TP",
                        "Dropout FN",
                        "Dropout FP",
                    ],
                    stage_test_rows,
                ),
                "",
                ("All metrics and counts are read from outputs/metrics.json; "
                "the five subsets are locked in feature_subset definitions."),
            ],
        )
    )

    # ------------------------------------------------------------------
    # Experiment 3: error analysis and binary sensitivity
    # ------------------------------------------------------------------
    experiment3 = metrics["experiment3"]
    error_lines = [
        "# Experiment 3: Held-Out Error Analysis for B1 and C",
        "",
        (f"Held-out test set: N = {int(data['split']['test_n']):,}; "
        "rows are true classes and columns are predicted classes. "
        "Class order is Dropout, Enrolled, Graduate."),
        "",
    ]
    for record in experiment3["error_analysis"]:
        matrix = record["confusion_matrix"]
        class_order = record["class_order"]
        matrix_rows = []
        for row_index, class_name in enumerate(class_order):
            matrix_rows.append(
                [
                    class_name,
                    *[matrix[row_index][column_index] for column_index in range(len(class_order))],
                    sum(matrix[row_index]),
                ]
            )
        error_lines.extend(
            [
                f"## {record['stage']} Confusion Matrix",
                "",
                _markdown_table(
                    ["True Class", *[f"Predicted {name}" for name in class_order], "Support"],
                    matrix_rows,
                ),
                "",
            ]
        )
    stage_metric_lookup = {
        stage["stage"]: stage["test"]["metrics"] for stage in experiment2["stages"]
    }
    error_summary_rows = []
    for record in experiment3["error_analysis"]:
        stage_name = record["stage"]
        error_summary_rows.append(
            [
                stage_name,
                _fmt_metric(stage_metric_lookup[stage_name]["accuracy"]),
                _fmt_metric(stage_metric_lookup[stage_name]["macro_f1"]),
                _fmt_metric(record["recall_by_class"]["Dropout"]),
                _fmt_metric(record["recall_by_class"]["Enrolled"]),
                _fmt_metric(record["recall_by_class"]["Graduate"]),
                record["total_errors"],
                record["enrolled_true_errors"],
                record["enrolled_pred_errors"],
                record["enrolled_involved_errors"],
                _fmt_metric(record["enrolled_involved_error_share"]),
            ]
        )
    error_lines.extend(
        [
            "## Error Summary",
            "",
            _markdown_table(
                [
                    "Model",
                    "Accuracy",
                    "Macro-F1",
                    "Dropout Recall",
                    "Enrolled Recall",
                    "Graduate Recall",
                    "Total Errors",
                    "True-Enrolled Errors",
                    "Predicted-Enrolled Errors",
                    "Enrolled-Involved Errors",
                    "Share of Total Errors",
                ],
                error_summary_rows,
            ),
            "",
            ("\"True-Enrolled Errors\" are actual Enrolled students predicted as another class; "
            "\"Predicted-Enrolled Errors\" are non-Enrolled students predicted as Enrolled. "
            "Enrolled-Involved Errors is their disjoint sum, and its share uses Total Errors as denominator."),
        ]
    )
    written.append(
        _write_table(tables_dir, "exp3_error_analysis", error_lines)
    )

    binary = experiment3["binary_sensitivity"]
    binary_rows = []
    for record in binary["models"]:
        binary_rows.append(
            [
                record["stage"],
                record["positives"],
                record["negatives"],
                *[
                    _fmt_metric(record["metrics"][key])
                    for key in (
                        "dropout_precision",
                        "dropout_recall",
                        "dropout_f1",
                        "roc_auc",
                        "pr_auc",
                    )
                ],
            ]
        )
    written.append(
        _write_table(
            tables_dir,
            "exp3_binary_sensitivity",
            [
                "# Experiment 3: Binary Sensitivity Analysis",
                "",
                (f"Task: {binary['task']}; positive class = {binary['positive_class']}, "
                f"negative class = {binary['negative_class']}. "
                f"The same 8:2 split and fixed CV-selected configuration "
                f"({binary['fixed_model_config']['model']}, class_weight = "
                f"{binary['fixed_model_config']['class_weight']}) are used for B1 and C only; "
                "no further tuning or model search is performed."),
                "",
                _markdown_table(
                    [
                        "Stage",
                        "Positives (Dropout)",
                        "Negatives (Non-Dropout)",
                        "Dropout Precision",
                        "Dropout Recall",
                        "Dropout F1",
                        "ROC-AUC",
                        "PR-AUC (Average Precision)",
                    ],
                    binary_rows,
                ),
                "",
                (f"ROC-AUC uses {binary['roc_auc_estimator']}; "
                f"PR-AUC uses {binary['pr_auc_estimator']} (average precision)."),
            ],
        )
    )

    # ------------------------------------------------------------------
    # Experiment 4: SHAP top 15 and diagnostics
    # ------------------------------------------------------------------
    experiment4 = metrics["experiment4"]
    shap_rows = []
    for model_record in experiment4["models"]:
        for top in model_record["top_features"]:
            rho = top["spearman_rho"]
            if rho is None:
                rho_display = (
                    "Not applicable (nominal)"
                    if top["direction_status"] == "not_applicable_nominal"
                    else "Undefined (constant feature)"
                )
            else:
                rho_display = _fmt_metric(rho)
            shap_rows.append(
                [
                    top["rank"],
                    model_record["stage"],
                    top["feature"],
                    top["stage_group"],
                    top["encoding"],
                    _fmt_shap(top["mean_abs_shap"]),
                    rho_display,
                ]
            )
    written.append(
        _write_table(
            tables_dir,
            "exp4_shap_top15",
            [
                "# Experiment 4: Top 15 Raw Features by Grouped Dropout-Class Mean |SHAP|",
                "",
                f"All held-out test samples are explained: N = {int(experiment4['sample_count'])} "
                "per model; no subsampling. " + str(experiment4["grouping_rule"]),
                "",
                experiment4["direction_disclaimer"],
                "",
                _markdown_table(
                    [
                        "Rank",
                        "Model",
                        "Raw Feature",
                        "Stage Group",
                        "Encoding",
                        "Mean |SHAP|",
                        "Spearman rho (Directional, Not Causal)",
                    ],
                    shap_rows,
                ),
                "",
                ("Mean |SHAP| is displayed with five decimals. Spearman rho is computed "
                "only for numeric/binary raw features between the raw feature value and "
                "the signed grouped Dropout SHAP value; it is a directional reference, not causation."),
            ],
        )
    )

    diagnostic_rows = []
    for model_record in experiment4["models"]:
        diagnostic_rows.append(
            [
                model_record["stage"],
                model_record["n_samples"],
                model_record["n_raw_features"],
                model_record["n_encoded_features"],
                model_record["explainer"],
                model_record["shap_output_space"],
                _fmt_shap(model_record["base_value"]),
                f"{model_record['max_additivity_error']:.3e}",
                f"{model_record['additivity_tolerance']:.0e}",
                "PASS" if model_record["additivity_passed"] else "FAIL",
            ]
        )
    written.append(
        _write_table(
            tables_dir,
            "exp4_shap_diagnostics",
            [
                "# Experiment 4: SHAP Additivity Diagnostics",
                "",
                ("Additivity check: for every test sample, base_value + sum(grouped_shap) "
                "is compared with the model output in the stated space. "
                "The maximum absolute error must be below the locked tolerance."),
                "",
                _markdown_table(
                    [
                        "Model",
                        "Samples",
                        "Raw Features",
                        "Encoded Features",
                        "Explainer",
                        "SHAP Output Space",
                        "Base Value",
                        "Max |Additivity Error|",
                        "Tolerance",
                        "Result",
                    ],
                    diagnostic_rows,
                ),
                "",
                ("Per-sample raw SHAP, grouped SHAP, feature mappings and model-space "
                "outputs are stored in outputs/artifacts for independent verification."),
            ],
        )
    )

    # ------------------------------------------------------------------
    # Experiment 5: empirical subgroup fairness audit
    # ------------------------------------------------------------------
    experiment5 = metrics["experiment5"]
    fairness_rows = []
    gap_rows = []
    for model_record in experiment5["models"]:
        for dimension in model_record["dimensions"]:
            for group in dimension["groups"]:
                fairness_rows.append(
                    [
                        model_record["stage"],
                        dimension["dimension"],
                        group["group"],
                        group["n"],
                        _fmt_metric(group["true_dropout_rate"]),
                        _fmt_metric(group["predicted_dropout_rate"]),
                        _fmt_metric(group["dropout_recall"]),
                        _fmt_metric(group["dropout_precision"]),
                        _fmt_metric(group["fpr"]),
                    ]
                )
            gap_rows.append(
                [
                    model_record["stage"],
                    dimension["dimension"],
                    _fmt_metric(dimension["dropout_recall_gap"]),
                    _fmt_metric(dimension["fpr_gap"]),
                ]
            )
    written.append(
        _write_table(
            tables_dir,
            "exp5_fairness",
            [
                "# Experiment 5: Empirical Subgroup Fairness Audit",
                "",
                (f"Held-out test set: N = {int(experiment5['n_samples'])}. "
                "B1 is the primary early-warning model; C is the full-information comparator. "
                f"FPR definition: {experiment5['fpr_definition']}."),
                "",
                _markdown_table(
                    [
                        "Model",
                        "Dimension",
                        "Subgroup",
                        "N",
                        "True Dropout Rate",
                        "Predicted Dropout Rate",
                        "Dropout Recall",
                        "Dropout Precision",
                        "Non-Dropout FPR",
                    ],
                    fairness_rows,
                ),
                "",
                "## Between-Group Gaps",
                "",
                "Gap definition: " + str(experiment5["gap_definition"]) + ".",
                "",
                _markdown_table(
                    ["Model", "Dimension", "Dropout Recall Gap", "FPR Gap"],
                    gap_rows,
                ),
                "",
                "All subgroup metrics are empirical test-set estimates, not causal effects.",
            ],
        )
    )

    assert len(written) == len(TABLE_FILES)
    return written


def _sha256_file(path: Path) -> str:
    """Compute a SHA-256 digest for the raw-input immutability guard."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    """Run all experiments, persist outputs, and generate tables and figures."""

    for directory in (OUTPUTS_DIR, TABLES_DIR, ARTIFACTS_DIR, OUTPUTS_DIR / "figures"):
        directory.mkdir(parents=True, exist_ok=True)
    input_hash_before = _sha256_file(DATA_PATH)

    dataset = load_dataset()
    assert dataset.raw_sha256 == input_hash_before
    split = split_dataset(dataset)
    feature_subsets = make_feature_subsets(dataset.feature_names, dataset.stage_groups)
    print(
        f"[DATA] N={dataset.n_samples}, features={dataset.n_features}, "
        f"missing={dataset.n_missing}, duplicates={dataset.n_duplicate_rows}, "
        f"train={len(split.train_indices)}, test={len(split.test_indices)}"
    )

    experiment1: Experiment1Output = run_experiment1(split)
    best_cv = experiment1.metrics["selection"]["best_cv_mean"]
    print(
        f"[EXP1] CV-selected config={experiment1.best_config_id}; "
        f"CV Macro-F1={best_cv['macro_f1']:.6f}; "
        f"CV Dropout F1={best_cv['dropout_f1']:.6f}"
    )

    experiment2: Experiment2Output = run_experiment2(
        split,
        feature_subsets,
        experiment1.best_model,
        experiment1.best_class_weight,
    )
    experiment2_prediction_artifact: dict[str, np.ndarray] = {
        "y_true": split.y_test.copy(),
        "test_indices": split.test_indices.copy(),
    }
    for stage, runtime in experiment2.runtime.items():
        experiment2_prediction_artifact[f"y_pred_{stage}"] = runtime.y_pred.copy()
    experiment2.metrics["predictions_artifact"] = TEST_PREDICTIONS_ARTIFACT_RELATIVE
    print(
        "[EXP2] Five stages refitted from scratch; "
        + ", ".join(
            f"{stage['stage']}: Macro-F1={stage['test']['metrics']['macro_f1']:.6f}"
            for stage in experiment2.metrics["stages"]
        )
    )

    experiment3: Experiment3Output = run_experiment3(
        split,
        experiment2,
        feature_subsets,
        experiment1.best_model,
        experiment1.best_class_weight,
    )
    binary_metrics = {
        record["stage"]: record["metrics"] for record in experiment3.metrics["binary_sensitivity"]["models"]
    }
    print(
        "[EXP3] Binary sensitivity ROC-AUC: "
        + ", ".join(f"{stage}={values['roc_auc']:.6f}" for stage, values in binary_metrics.items())
    )

    feature_lookup = {
        record["raw_name"]: record for record in dataset.feature_records
    }
    experiment4: Experiment4Output = run_experiment4(
        split,
        experiment2,
        experiment1.best_model,
        feature_lookup,
    )
    for record in experiment4.metrics["models"]:
        print(
            f"[EXP4] {record['stage']} {record['explainer']} "
            f"N={record['n_samples']} encoded={record['n_encoded_features']} "
            f"max_additivity_error={record['max_additivity_error']:.3e} "
            f"passed={record['additivity_passed']}"
        )

    experiment5 = run_experiment5(split, experiment2, experiment1.best_model)
    print("[EXP5] B1/C subgroup audit computed for four dimensions.")

    data_metrics = data_contract_metrics(dataset)
    data_metrics["split"] = _split_metrics(split)
    data_metrics["feature_subsets"] = {
        stage: list(features) for stage, features in feature_subsets.items()
    }
    data_metrics["feature_subset_counts"] = {
        stage: len(features) for stage, features in feature_subsets.items()
    }
    metrics_payload: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "random_state": RANDOM_STATE,
        "data": data_metrics,
        "experiment1": experiment1.metrics,
        "experiment2": experiment2.metrics,
        "experiment3": experiment3.metrics,
        "experiment4": experiment4.metrics,
        "experiment5": experiment5,
        "display_precision": {
            "metric_decimals": METRIC_DECIMALS,
            "shap_decimals": SHAP_DECIMALS,
        },
    }

    _save_npz(
        OUTPUTS_DIR / BINARY_ARTIFACT_RELATIVE,
        experiment3.binary_artifact,
    )
    _save_npz(
        OUTPUTS_DIR / TEST_PREDICTIONS_ARTIFACT_RELATIVE,
        experiment2_prediction_artifact,
    )
    for stage, artifact in experiment4.artifacts.items():
        _save_npz(OUTPUTS_DIR / SHAP_ARTIFACT_RELATIVES[stage], artifact)

    _write_json(METRICS_PATH, metrics_payload)
    env_info = collect_environment_info()
    _write_json(ENV_INFO_PATH, env_info)

    # Re-read the persisted single source of truth before rendering anything.
    with METRICS_PATH.open("r", encoding=_UTF8) as handle:
        metrics_from_disk: dict[str, Any] = json.load(handle)
    table_paths = generate_tables(metrics_from_disk, TABLES_DIR)
    figure_paths = generate_all_figures(METRICS_PATH, OUTPUTS_DIR)
    assert len(table_paths) == len(TABLE_FILES)
    assert all(path.is_file() for path in table_paths)
    assert all(path.is_file() for path in figure_paths)

    input_hash_after = _sha256_file(DATA_PATH)
    assert input_hash_after == input_hash_before, "Raw data.csv was modified unexpectedly."
    print(
        f"[DONE] metrics={METRICS_PATH.relative_to(OUTPUTS_DIR).as_posix()}, "
        f"tables={len(table_paths)}, figures={len(figure_paths)}, "
        f"raw_sha256_unchanged={input_hash_after == input_hash_before}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

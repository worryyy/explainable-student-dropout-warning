"""Central configuration for the reproducible dropout-risk experiments.

Every path, random seed, feature partition, model hyperparameter, display
precision and colour used by the experiment suite is defined here.  Keeping
these values in one module prevents silent drift between experiments, tables
and figures.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

# ---------------------------------------------------------------------------
# Paths and reproducibility
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_PATH: Final[Path] = PROJECT_ROOT / "data" / "data.csv"
OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"
TABLES_DIR: Final[Path] = OUTPUTS_DIR / "tables"
FIGURES_DIR: Final[Path] = OUTPUTS_DIR / "figures"
ARTIFACTS_DIR: Final[Path] = OUTPUTS_DIR / "artifacts"
METRICS_PATH: Final[Path] = OUTPUTS_DIR / "metrics.json"
ENV_INFO_PATH: Final[Path] = OUTPUTS_DIR / "env_info.json"

RANDOM_STATE: Final[int] = 42
EXPECTED_N_SAMPLES: Final[int] = 4424
EXPECTED_N_FEATURES: Final[int] = 36
EXPECTED_N_COLUMNS_RAW: Final[int] = EXPECTED_N_FEATURES + 1
TEST_SIZE: Final[float] = 0.2
EXPECTED_TRAIN_SIZE: Final[int] = 3539
EXPECTED_TEST_SIZE: Final[int] = 885
N_CV_SPLITS: Final[int] = 5
CV_STD_DDOF: Final[int] = 0

# ---------------------------------------------------------------------------
# Target contract
# ---------------------------------------------------------------------------
TARGET_COLUMN: Final[str] = "Target"
TARGET_LABELS: Final[tuple[str, ...]] = ("Dropout", "Enrolled", "Graduate")
TARGET_TO_INDEX: Final[dict[str, int]] = {
    label: index for index, label in enumerate(TARGET_LABELS)
}
DROPOUT_INDEX: Final[int] = TARGET_TO_INDEX["Dropout"]
ENROLLED_INDEX: Final[int] = TARGET_TO_INDEX["Enrolled"]
EXPECTED_TARGET_COUNTS: Final[tuple[int, ...]] = (1421, 794, 2209)
EXPECTED_TRAIN_CLASS_COUNTS: Final[tuple[int, ...]] = (1137, 635, 1767)
EXPECTED_TEST_CLASS_COUNTS: Final[tuple[int, ...]] = (284, 159, 442)

# ---------------------------------------------------------------------------
# Locked stage groups
# ---------------------------------------------------------------------------
SEM1_MARKER: Final[str] = "1st sem"
SEM2_MARKER: Final[str] = "2nd sem"
FIN_MACRO_COLS: Final[tuple[str, ...]] = (
    "Tuition fees up to date",
    "Debtor",
    "Scholarship holder",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)
EXPECTED_STAGE_COUNTS: Final[dict[str, int]] = {
    "ENTRY_STRICT": 18,
    "FIN_MACRO": 6,
    "SEM1": 6,
    "SEM2": 6,
}

STAGE_ORDER: Final[tuple[str, ...]] = ("A0", "A1", "B0", "B1", "C")
STAGE_COMPONENTS: Final[dict[str, tuple[str, ...]]] = {
    "A0": ("ENTRY_STRICT",),
    "A1": ("ENTRY_STRICT", "FIN_MACRO"),
    "B0": ("ENTRY_STRICT", "SEM1"),
    "B1": ("ENTRY_STRICT", "FIN_MACRO", "SEM1"),
    "C": ("ENTRY_STRICT", "FIN_MACRO", "SEM1", "SEM2"),
}
EXPECTED_SUBSET_COUNTS: Final[dict[str, int]] = {
    "A0": 18,
    "A1": 24,
    "B0": 24,
    "B1": 30,
    "C": 36,
}

# ---------------------------------------------------------------------------
# Locked encoding partition
# ---------------------------------------------------------------------------
NOMINAL_COLS: Final[tuple[str, ...]] = (
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
)
BINARY_COLS: Final[tuple[str, ...]] = (
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
)
NUMERIC_COLS: Final[tuple[str, ...]] = (
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)
ENCODING_KEYS: Final[tuple[str, ...]] = ("NOMINAL", "BINARY", "NUMERIC")
ENCODING_METHODS: Final[dict[str, str]] = {
    "NOMINAL": "Most-frequent imputation + one-hot encoding (ignore unknown)",
    "BINARY": "Most-frequent imputation + native numeric 0/1 passthrough",
    "NUMERIC": "Median imputation + StandardScaler",
}
EXPECTED_ENCODING_COUNTS: Final[dict[str, int]] = {
    "NOMINAL": 9,
    "BINARY": 8,
    "NUMERIC": 19,
}

# ---------------------------------------------------------------------------
# Locked model specifications: exactly four models by two weight settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Immutable model family specification with preregistered parameters."""

    key: str
    display_name: str
    params: dict[str, Any]


MODEL_SPECS: Final[tuple[ModelSpec, ...]] = (
    ModelSpec(
        key="LR",
        display_name="Logistic Regression",
        params={"max_iter": 5000, "random_state": RANDOM_STATE},
    ),
    ModelSpec(
        key="DT",
        display_name="Decision Tree",
        params={"random_state": RANDOM_STATE},
    ),
    ModelSpec(
        key="RF",
        display_name="Random Forest",
        params={
            "n_estimators": 200,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
    ),
    ModelSpec(
        key="HGB",
        display_name="Histogram Gradient Boosting",
        params={"max_iter": 100, "random_state": RANDOM_STATE},
    ),
)
MODEL_SPEC_BY_KEY: Final[dict[str, ModelSpec]] = {
    spec.key: spec for spec in MODEL_SPECS
}
WEIGHT_SETTINGS: Final[tuple[tuple[str | None, str], ...]] = (
    (None, "unweighted"),
    ("balanced", "balanced"),
)
WEIGHT_DISPLAY: Final[dict[str, str]] = {
    "unweighted": "None",
    "balanced": "Balanced",
}

MULTICLASS_METRIC_KEYS: Final[tuple[str, ...]] = (
    "accuracy",
    "macro_f1",
    "dropout_precision",
    "dropout_recall",
    "dropout_f1",
    "enrolled_f1",
    "graduate_f1",
)
BINARY_METRIC_KEYS: Final[tuple[str, ...]] = (
    "dropout_precision",
    "dropout_recall",
    "dropout_f1",
    "roc_auc",
    "pr_auc",
)
SELECTION_RULE: Final[str] = (
    "Highest 5-fold CV Macro-F1 mean; ties successively by higher CV "
    "Dropout F1 mean and CV Accuracy mean; any residual tie is broken by "
    "the preregistered configuration order (LR, DT, RF, HGB; within model: "
    "unweighted, balanced). The test set is never part of selection."
)

# ---------------------------------------------------------------------------
# SHAP and fairness settings
# ---------------------------------------------------------------------------
SHAP_STAGES: Final[tuple[str, ...]] = ("B1", "C")
ERROR_ANALYSIS_STAGES: Final[tuple[str, ...]] = ("B1", "C")
SHAP_TOP_K: Final[int] = 15
SHAP_ADDITIVITY_TOLERANCE: Final[float] = 1e-3
AGE_SPLIT_THRESHOLD: Final[int] = 22
AGE_YOUNGER_LABEL: Final[str] = "<= 22"
AGE_OLDER_LABEL: Final[str] = "> 22"
FAIRNESS_DIMENSIONS: Final[tuple[str, ...]] = (
    "Gender",
    "Age at enrollment",
    "Scholarship holder",
    "Tuition fees up to date",
)
GAP_DEFINITION: Final[str] = (
    "max(subgroup metric) - min(subgroup metric) across the two subgroups"
)
DIRECTION_DISCLAIMER: Final[str] = (
    "Spearman correlation between raw feature values and signed grouped "
    "Dropout SHAP values is a directional reference only and is not a "
    "causal effect."
)
GROUPING_RULE: Final[str] = (
    "For each sample and each raw feature, signed SHAP values of all "
    "one-hot encoded columns are summed first: grouped_shap[i, raw_feature] "
    "= sum_j shap_dropout[i, encoded_j]. Importance is then "
    "mean_i(abs(grouped_shap[i, raw_feature])) across all 885 test samples. "
    "Absolute values are never taken before the within-sample sum."
)

BINARY_ARTIFACT_RELATIVE: Final[str] = "artifacts/exp3_binary_predictions.npz"
TEST_PREDICTIONS_ARTIFACT_RELATIVE: Final[str] = (
    "artifacts/exp2_test_predictions.npz"
)
SHAP_ARTIFACT_RELATIVES: Final[dict[str, str]] = {
    "B1": "artifacts/shap_b1.npz",
    "C": "artifacts/shap_c.npz",
}

# ---------------------------------------------------------------------------
# Output naming and display conventions
# ---------------------------------------------------------------------------
TABLE_FILES: Final[dict[str, str]] = {
    "target_distribution": "target_distribution.md",
    "feature_dictionary": "feature_dictionary.md",
    "exp1_cv": "exp1_cv.md",
    "exp1_test": "exp1_test.md",
    "exp2_cv": "exp2_cv.md",
    "exp2_test": "exp2_test.md",
    "exp3_error_analysis": "exp3_error_analysis.md",
    "exp3_binary_sensitivity": "exp3_binary_sensitivity.md",
    "exp4_shap_top15": "exp4_shap_top15.md",
    "exp4_shap_diagnostics": "exp4_shap_diagnostics.md",
    "exp5_fairness": "exp5_fairness.md",
}
FIGURE_FILENAMES: Final[tuple[str, ...]] = (
    "fig1_target_dist.png",
    "fig2_early_warning.png",
    "fig3_confusion_matrices.png",
    "fig4_shap_b1.png",
    "fig5_shap_c.png",
    "fig6_fairness_audit.png",
)

METRIC_DECIMALS: Final[int] = 4
SHAP_DECIMALS: Final[int] = 5
PERCENT_DECIMALS: Final[int] = 1
FIGURE_DPI: Final[int] = 300

PALETTE: Final[dict[str, str]] = {
    "primary": "#1B365D",
    "secondary": "#3A7CA5",
    "accent": "#D97706",
    "deep_green": "#2E7D64",
    "ink": "#1F2937",
    "muted": "#667085",
    "grid": "#D8DEE6",
    "light": "#E9EEF4",
    "white": "#FFFFFF",
}
TARGET_COLORS: Final[dict[str, str]] = {
    "Dropout": PALETTE["primary"],
    "Enrolled": PALETTE["secondary"],
    "Graduate": PALETTE["deep_green"],
}
EARLY_WARNING_COLORS: Final[dict[str, str]] = {
    "accuracy": PALETTE["primary"],
    "macro_f1": PALETTE["secondary"],
    "dropout_recall": PALETTE["accent"],
    "dropout_precision": PALETTE["deep_green"],
}

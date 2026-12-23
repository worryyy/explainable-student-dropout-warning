"""Publication-quality figures driven only by metrics.json and SHAP artifacts.

All numeric annotations are formatted from ``metrics.json`` using the shared
four-decimal metric convention (five decimals for SHAP importance).  Figure
geometry and style constants are named to keep plotting deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .config import (
    EARLY_WARNING_COLORS,
    ERROR_ANALYSIS_STAGES,
    FAIRNESS_DIMENSIONS,
    FIGURE_DPI,
    FIGURE_FILENAMES,
    METRIC_DECIMALS,
    METRICS_PATH,
    OUTPUTS_DIR,
    PALETTE,
    PERCENT_DECIMALS,
    SHAP_DECIMALS,
    TARGET_COLORS,
)

_FONT_FAMILY: str = "DejaVu Sans"
_BASE_FONT_SIZE: float = 10.5
_LABEL_FONT_SIZE: float = 11.0
_TITLE_FONT_SIZE: float = 15.0
_SUPTITLE_FONT_SIZE: float = 16.0
_SMALL_FONT_SIZE: float = 9.0
_BAR_LABEL_FONT_SIZE: float = 8.6
_FOOTNOTE_FONT_SIZE: float = 9.0
_LINE_WIDTH: float = 0.8
_GRID_LINE_WIDTH: float = 0.8
_GRID_ALPHA: float = 0.6
_SAVE_PAD_INCHES: float = 0.12
_METRIC_Y_LIMIT: float = 1.19
_METRIC_Y_TICKS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
_FIG1_SIZE: tuple[float, float] = (9.2, 5.9)
_FIG1_BAR_WIDTH: float = 0.62
_FIG1_Y_HEADROOM: float = 1.24
_FIG2_SIZE: tuple[float, float] = (15.0, 8.7)
_FIG2_BAR_WIDTH: float = 0.19
_FIG2_LABEL_PAD: float = 5.0
_FIG2_MARGINS: dict[str, float] = {
    "left": 0.065,
    "right": 0.985,
    "bottom": 0.135,
    "top": 0.84,
}
_FIG2_TITLE_Y: float = 0.98
_FIG2_LEGEND_ANCHOR_Y: float = 1.10
_FIG3_SIZE: tuple[float, float] = (14.8, 6.9)
_HEATMAP_LABEL_DARK_THRESHOLD: float = 0.56
_SHAP_FIG_SIZE: tuple[float, float] = (13.6, 8.9)
_SHAP_BAR_HEIGHT: float = 0.68
_SHAP_X_HEADROOM: float = 1.26
_SHAP_LABEL_GAP_FRACTION: float = 0.012
_SHAP_LABEL_FONT_SIZE: float = 9.4
_FIG6_SIZE: tuple[float, float] = (15.2, 10.0)
_FIG6_BAR_WIDTH: float = 0.35
_FIG6_MARGINS: dict[str, float] = {
    "left": 0.065,
    "right": 0.985,
    "bottom": 0.085,
    "top": 0.855,
    "wspace": 0.16,
    "hspace": 0.28,
}
_FIG6_TITLE_Y: float = 0.985
_FIG6_LEGEND_ANCHOR_Y: float = 0.94
_FIG6_FOOTNOTE_Y: float = 0.012
_FAIRNESS_METRICS: tuple[tuple[str, str, str], ...] = (
    ("dropout_recall", "Dropout Recall", PALETTE["accent"]),
    ("fpr", "FPR", PALETTE["secondary"]),
)
_FAIRNESS_TITLES: dict[str, str] = {
    "Gender": "Gender",
    "Age at enrollment": "Age at Enrollment",
    "Scholarship holder": "Scholarship Holder",
    "Tuition fees up to date": "Tuition Fees up to Date",
}
_HEATMAP_CMAP: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "academic_navy",
    [
        PALETTE["white"],
        "#E5EDF5",
        "#A9C3DB",
        PALETTE["secondary"],
        PALETTE["primary"],
    ],
)
_BASE_RC: dict[str, Any] = {
    "font.family": _FONT_FAMILY,
    "font.size": _BASE_FONT_SIZE,
    "axes.titlesize": _TITLE_FONT_SIZE,
    "axes.titleweight": "bold",
    "axes.labelsize": _LABEL_FONT_SIZE,
    "axes.labelweight": "bold",
    "axes.edgecolor": PALETTE["ink"],
    "axes.linewidth": _LINE_WIDTH,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": PALETTE["white"],
    "figure.facecolor": PALETTE["white"],
    "savefig.facecolor": PALETTE["white"],
    "text.color": PALETTE["ink"],
    "axes.labelcolor": PALETTE["ink"],
    "xtick.color": PALETTE["ink"],
    "ytick.color": PALETTE["ink"],
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.dpi": FIGURE_DPI,
    "savefig.dpi": FIGURE_DPI,
}


def _load_metrics(metrics_path: Path) -> dict[str, Any]:
    """Read the single-source-of-truth metrics file from disk."""

    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics: dict[str, Any] = json.load(handle)
    return metrics


def _style_xy_axes(ax: Axes) -> None:
    """Apply the shared academic style to a Cartesian axis."""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=0.0, pad=5.0)
    ax.yaxis.grid(
        True,
        color=PALETTE["grid"],
        linewidth=_GRID_LINE_WIDTH,
        alpha=_GRID_ALPHA,
        zorder=0,
    )
    ax.xaxis.grid(False)


def _format_metric(value: float) -> str:
    """Format a non-SHAP metric with the locked four-decimal convention."""

    return f"{value:.{METRIC_DECIMALS}f}"


def _format_shap(value: float) -> str:
    """Format a SHAP importance with the locked five-decimal convention."""

    return f"{value:.{SHAP_DECIMALS}f}"


def _save_figure(fig: Figure, path: Path) -> None:
    """Save one 300-dpi PNG and release the matplotlib figure."""

    fig.savefig(
        path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        pad_inches=_SAVE_PAD_INCHES,
    )
    plt.close(fig)


def _plot_target_distribution(metrics: dict[str, Any], path: Path) -> None:
    """Plot the three-class target distribution with counts and shares."""

    data = metrics["data"]
    labels = list(data["target_order"])
    counts = [int(value) for value in data["target_counts"]]
    proportions = [float(value) for value in data["target_proportions"]]
    fig, ax = plt.subplots(figsize=_FIG1_SIZE, layout="constrained")
    positions = np.arange(len(labels))
    bars = ax.bar(
        positions,
        counts,
        width=_FIG1_BAR_WIDTH,
        color=[TARGET_COLORS[label] for label in labels],
        edgecolor=PALETTE["white"],
        linewidth=_LINE_WIDTH,
        zorder=3,
    )
    ax.set_xticks(positions, labels)
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Number of Students")
    ax.set_title(f"Target Class Distribution (N = {data['n_samples']:,})")
    ax.set_ylim(0.0, max(counts) * _FIG1_Y_HEADROOM)
    ax.set_yticks(np.arange(0.0, max(counts) * _FIG1_Y_HEADROOM, 500.0))
    _style_xy_axes(ax)
    for bar, count, proportion in zip(bars, counts, proportions, strict=True):
        label = (
            f"{count:,}\n"
            f"({proportion * 100.0:.{METRIC_DECIMALS}f}%)"
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            count + max(counts) * 0.025,
            label,
            ha="center",
            va="bottom",
            fontsize=_LABEL_FONT_SIZE,
            fontweight="bold",
            color=PALETTE["ink"],
        )
    _save_figure(fig, path)


def _plot_early_warning(metrics: dict[str, Any], path: Path) -> None:
    """Plot the five-stage test-set comparison of four locked metrics."""

    stages = metrics["experiment2"]["stages"]
    metric_keys = (
        "accuracy",
        "macro_f1",
        "dropout_recall",
        "dropout_precision",
    )
    metric_labels = (
        "Accuracy",
        "Macro-F1",
        "Dropout Recall",
        "Dropout Precision",
    )
    fig, ax = plt.subplots(figsize=_FIG2_SIZE)
    fig.subplots_adjust(**_FIG2_MARGINS)
    positions = np.arange(len(stages))
    offsets = (
        np.arange(len(metric_keys)) - (len(metric_keys) - 1) / 2.0
    ) * _FIG2_BAR_WIDTH
    for offset, metric_key, metric_label in zip(
        offsets, metric_keys, metric_labels, strict=True
    ):
        values = [
            float(stage["test"]["metrics"][metric_key]) for stage in stages
        ]
        bars = ax.bar(
            positions + offset,
            values,
            width=_FIG2_BAR_WIDTH,
            color=EARLY_WARNING_COLORS[metric_key],
            edgecolor=PALETTE["white"],
            linewidth=_LINE_WIDTH,
            label=metric_label,
            zorder=3,
        )
        ax.bar_label(
            bars,
            labels=[_format_metric(value) for value in values],
            padding=_FIG2_LABEL_PAD,
            fontsize=_BAR_LABEL_FONT_SIZE,
            rotation=90.0,
            color=PALETTE["ink"],
        )
    ax.set_xticks(positions, [f"{stage['stage']} ({stage['n_features']})" for stage in stages])
    ax.set_xlabel(
        "Feature Set (Number of Raw Features)\n"
        f"Held-out test set, N = {metrics['data']['split']['test_n']:,} samples."
    )
    ax.set_ylabel("Test Metric Value")
    ax.set_ylim(0.0, _METRIC_Y_LIMIT)
    ax.set_yticks(_METRIC_Y_TICKS)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, _FIG2_LEGEND_ANCHOR_Y),
        ncol=4,
        fontsize=_BASE_FONT_SIZE,
        columnspacing=1.4,
        handlelength=1.4,
    )
    fig.suptitle(
        "Five-Stage Early-Warning Performance on the Held-Out Test Set",
        y=_FIG2_TITLE_Y,
        fontsize=_SUPTITLE_FONT_SIZE,
        fontweight="bold",
    )
    _style_xy_axes(ax)
    _save_figure(fig, path)


def _plot_confusion_matrices(metrics: dict[str, Any], path: Path) -> None:
    """Plot the B1 and C 3x3 confusion matrices with counts and row percentages."""

    records = {
        record["stage"]: record
        for record in metrics["experiment3"]["error_analysis"]
    }
    selected = [records[stage] for stage in ERROR_ANALYSIS_STAGES]
    class_order = list(records[ERROR_ANALYSIS_STAGES[0]]["class_order"])
    global_max = max(
        max(max(row) for row in record["confusion_matrix"]) for record in selected
    )
    fig, axes = plt.subplots(
        1,
        len(selected),
        figsize=_FIG3_SIZE,
        layout="constrained",
    )
    for ax, record in zip(np.atleast_1d(axes), selected, strict=True):
        matrix = np.asarray(record["confusion_matrix"], dtype=np.float64)
        row_normalized = np.asarray(record["row_normalized"], dtype=np.float64)
        image = ax.imshow(
            matrix,
            cmap=_HEATMAP_CMAP,
            vmin=0.0,
            vmax=float(max(global_max, 1)),
            aspect="auto",
        )
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                count = int(matrix[row_index, column_index])
                share = row_normalized[row_index, column_index] * 100.0
                text_color = (
                    PALETTE["white"]
                    if matrix[row_index, column_index]
                    > global_max * _HEATMAP_LABEL_DARK_THRESHOLD
                    else PALETTE["ink"]
                )
                ax.text(
                    column_index,
                    row_index,
                    f"{count}\n({share:.{PERCENT_DECIMALS}f}%)",
                    ha="center",
                    va="center",
                    fontsize=_LABEL_FONT_SIZE,
                    fontweight="bold",
                    color=text_color,
                )
        ax.set_xticks(np.arange(len(class_order)), class_order)
        ax.set_yticks(np.arange(len(class_order)), class_order)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title(f"{record['stage']} ({record['n_samples']} Test Samples)")
        ax.tick_params(axis="both", length=0.0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
        colorbar.set_label("Number of Test Samples", fontsize=_LABEL_FONT_SIZE)
        colorbar.outline.set_visible(False)
    fig.suptitle(
        "Test-Set Confusion Matrices: B1 and C Models",
        fontweight="bold",
    )
    fig.supxlabel(
        "Each cell displays the number of held-out test samples and its row percentage.",
        fontsize=_FOOTNOTE_FONT_SIZE,
        color=PALETTE["muted"],
    )
    _save_figure(fig, path)


def _plot_shap_top15(
    metrics: dict[str, Any],
    output_root: Path,
    stage: str,
    path: Path,
) -> None:
    """Plot one model's Top 15 raw features by grouped Mean |SHAP|."""

    record = {
        item["stage"]: item for item in metrics["experiment4"]["models"]
    }[stage]
    top_features = sorted(
        record["top_features"], key=lambda item: int(item["rank"])
    )
    artifact_path = output_root / record["artifact"]
    with np.load(artifact_path, allow_pickle=False) as artifact:
        assert artifact["grouped_shap"].shape == (
            int(record["n_samples"]),
            int(record["n_raw_features"]),
        )
    display_features = list(reversed(top_features))
    values = [float(item["mean_abs_shap"]) for item in display_features]
    positions = np.arange(len(display_features))
    bar_color = (
        PALETTE["deep_green"] if stage == "B1" else PALETTE["primary"]
    )
    fig, ax = plt.subplots(figsize=_SHAP_FIG_SIZE, layout="constrained")
    bars = ax.barh(
        positions,
        values,
        height=_SHAP_BAR_HEIGHT,
        color=bar_color,
        edgecolor=PALETTE["white"],
        linewidth=_LINE_WIDTH,
        zorder=3,
    )
    ax.set_yticks(
        positions,
        [item["feature"] for item in display_features],
        fontsize=_BASE_FONT_SIZE,
    )
    ax.set_xlabel("Mean |SHAP| (Dropout Class)")
    ax.set_title(f"{stage} Model: Top 15 Raw Features by Mean |SHAP|")
    ax.set_xlim(0.0, max(values) * _SHAP_X_HEADROOM)
    ax.xaxis.grid(
        True,
        color=PALETTE["grid"],
        linewidth=_GRID_LINE_WIDTH,
        alpha=_GRID_ALPHA,
        zorder=0,
    )
    ax.yaxis.grid(False)
    ax.tick_params(axis="both", length=0.0, pad=5.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, item in zip(bars, display_features, strict=True):
        ax.text(
            bar.get_width() + max(values) * _SHAP_LABEL_GAP_FRACTION,
            bar.get_y() + bar.get_height() / 2.0,
            _format_shap(float(item["mean_abs_shap"])),
            ha="left",
            va="center",
            fontsize=_SHAP_LABEL_FONT_SIZE,
            fontweight="bold",
            color=PALETTE["ink"],
        )
    fig.supxlabel(
        f"N = {record['n_samples']} held-out test samples (all samples, no subsampling). "
        "Signed one-hot SHAP values are summed per raw feature before absolute averaging. "
        "Importance is not a causal effect.",
        fontsize=_FOOTNOTE_FONT_SIZE,
        color=PALETTE["muted"],
    )
    _save_figure(fig, path)


def _plot_fairness_audit(metrics: dict[str, Any], path: Path) -> None:
    """Plot B1 subgroup Dropout Recall and FPR across four audit dimensions."""

    record = {
        item["stage"]: item for item in metrics["experiment5"]["models"]
    }["B1"]
    dimension_lookup = {
        item["dimension"]: item for item in record["dimensions"]
    }
    dimensions = [dimension_lookup[name] for name in FAIRNESS_DIMENSIONS]
    fig, axes = plt.subplots(2, 2, figsize=_FIG6_SIZE)
    fig.subplots_adjust(**_FIG6_MARGINS)
    for ax, dimension in zip(np.asarray(axes).ravel(), dimensions, strict=True):
        groups = dimension["groups"]
        positions = np.arange(len(groups))
        offsets = (
            np.arange(len(_FAIRNESS_METRICS)) - (len(_FAIRNESS_METRICS) - 1) / 2.0
        ) * _FIG6_BAR_WIDTH
        for offset, (metric_key, metric_label, color) in zip(
            offsets, _FAIRNESS_METRICS, strict=True
        ):
            values = [float(group[metric_key]) for group in groups]
            bars = ax.bar(
                positions + offset,
                values,
                width=_FIG6_BAR_WIDTH,
                color=color,
                edgecolor=PALETTE["white"],
                linewidth=_LINE_WIDTH,
                label=metric_label,
                zorder=3,
            )
            ax.bar_label(
                bars,
                labels=[_format_metric(value) for value in values],
                padding=_FIG2_LABEL_PAD,
                fontsize=_BAR_LABEL_FONT_SIZE,
                color=PALETTE["ink"],
            )
        ax.set_xticks(positions, [group["group"] for group in groups])
        ax.set_xlabel("Subgroup")
        ax.set_ylabel("Rate")
        ax.set_ylim(0.0, _METRIC_Y_LIMIT)
        ax.set_yticks(_METRIC_Y_TICKS)
        ax.set_title(_FAIRNESS_TITLES[dimension["dimension"]])
        _style_xy_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, _FIG6_LEGEND_ANCHOR_Y),
        ncol=2,
        fontsize=_LABEL_FONT_SIZE,
        columnspacing=2.0,
        handlelength=1.5,
    )
    fig.suptitle(
        "Fairness Audit of the B1 Model: Dropout Recall and FPR by Subgroup",
        y=_FIG6_TITLE_Y,
        fontsize=_SUPTITLE_FONT_SIZE,
        fontweight="bold",
    )
    fig.text(
        0.5,
        _FIG6_FOOTNOTE_Y,
        f"Held-out test set, N = {record['n_samples']}. Rates are computed within each subgroup; "
        "FPR = FP / (FP + TN).",
        ha="center",
        va="bottom",
        fontsize=_FOOTNOTE_FONT_SIZE,
        color=PALETTE["muted"],
    )
    _save_figure(fig, path)


def generate_all_figures(
    metrics_path: Path = METRICS_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
) -> list[Path]:
    """Generate all six 300-dpi figures from metrics.json and SHAP artifacts."""

    metrics = _load_metrics(metrics_path)
    figures_dir = outputs_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    target_paths = {
        name: figures_dir / name for name in FIGURE_FILENAMES
    }
    with plt.rc_context(_BASE_RC):
        _plot_target_distribution(metrics, target_paths["fig1_target_dist.png"])
        _plot_early_warning(metrics, target_paths["fig2_early_warning.png"])
        _plot_confusion_matrices(metrics, target_paths["fig3_confusion_matrices.png"])
        _plot_shap_top15(
            metrics,
            outputs_dir,
            "B1",
            target_paths["fig4_shap_b1.png"],
        )
        _plot_shap_top15(
            metrics,
            outputs_dir,
            "C",
            target_paths["fig5_shap_c.png"],
        )
        _plot_fairness_audit(metrics, target_paths["fig6_fairness_audit.png"])
    return [target_paths[name] for name in FIGURE_FILENAMES]

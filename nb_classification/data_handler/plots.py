from __future__ import annotations
import math
from pathlib import Path
import warnings
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

from typing import Sequence, Tuple, Optional, List

from nb_classification.utils.file_utils import ensure_dir
from nb_classification.settings.settings import TARGET_VARIABLE, NOMINAL_VARS, DataDirs


def read_value_pct_csv(csv_path):
    df = pd.read_csv(csv_path, index_col=0).apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any(): warnings.warn("NaNs found; shown as blank tiles.")
    if df.min().min() < 0 or df.max().max() > 100:
        warnings.warn("Values outside [0,100]; clipping."); df = df.clip(0, 100)
    return df

def plot_value_pct_heatmap(df, out_path, *, title=None, cmap="turbo", gamma=0.6, show_labels=True):
    out_path = Path(out_path); ensure_dir(out_path.parent)
    sns.set_theme(style="white")
    h = max(4, min(30, df.shape[0]*0.35)); w = max(6, min(20, df.shape[1]*0.6))
    fig, ax = plt.subplots(figsize=(w, h))
    if show_labels:
        fmt = lambda x: "" if pd.isna(x) or int(round(float(x))) == 0 else f"{int(round(float(x)))}%"
        labels = df.map(fmt) if hasattr(pd.DataFrame, "map") else df.applymap(fmt)
    else: labels = False
    norm = PowerNorm(gamma=gamma, vmin=0, vmax=100) if gamma else None
    sns.heatmap(df, ax=ax, cmap=cmap, norm=norm, vmin=None if gamma else 0, vmax=None if gamma else 100,
                annot=labels, fmt="", annot_kws={"fontsize":8},
                cbar_kws={"label": "Percentage (%)"}, linewidths=0.5, linecolor="white")
    ax.set_xlabel("Class"); ax.set_ylabel("Feature")
    if title: ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=45)
    for t in ax.get_xticklabels(): t.set_horizontalalignment("right"); t.set_rotation_mode("anchor")
    fig.tight_layout(); fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)
    return out_path

def save_heatmap_from_csv(csv_path, out_dir="artifacts", filename=None, **kwargs):
    csv_path = Path(csv_path); filename = filename or f"{csv_path.stem}_heatmap.png"
    return plot_value_pct_heatmap(read_value_pct_csv(csv_path), Path(out_dir)/filename, **kwargs)


def plot_save_correlation_heatmap(
    input_data: pd.DataFrame, 
    nominal_vars: List = None,
    target_variable: str = None
):
    if not nominal_vars:
        nominal_vars = NOMINAL_VARS
    target_variable = target_variable or TARGET_VARIABLE
    plot_data = input_data.copy().drop(columns=nominal_vars)
    plot_name = f"{target_variable}_Correlation_Heatmap"

    plt.figure(figsize=(15, 8))
    ax = sns.heatmap(
        plot_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )
    
    plt.xticks(rotation=45, ha="right")
    plt.suptitle(plot_name, fontsize=20)
    plt.savefig(DataDirs.FIGURES / f"{plot_name}.png", dpi=300, bbox_inches="tight")
    plt.close()



def _row_labels_from_multiindex(columns: pd.MultiIndex) -> list[str]:
    return [f"{a} / {b}" for a, b in columns.to_list()]


def _class_labels_from_columns(cols) -> list[str]:
    return _row_labels_from_multiindex(cols) if isinstance(cols, pd.MultiIndex) else [str(c) for c in cols]


def _autopct_formatter(values, value_type: str):
    """Return a Matplotlib autopct function based on counts or pct, skipping zeros."""
    total = float(sum(values)) if len(values) else 0.0

    def _fmt(pct):
        if value_type == "count":
            val = int(round(pct * total / 100.0))
            if val == 0:
                return ""
            return f"{val:d}"
        else:
            if pct < 0.05:
                return ""
            return f"{pct:.1f}%"

    return _fmt


def _plot_pie_with_legend(ax, values, class_labels, value_type: str, title: str,
                          sort_by: str = "label") -> None:
    """Plot a pie; wedges show values; class labels are in a legend.

    sort_by: "label" (alphabetical) or "value" (descending by value).
    """
    if not len(values) or float(sum(values)) <= 0:
        ax.axis("off")
        ax.set_title(f"{title} (no data)")
        return


    pairs = list(zip(class_labels, values))
    if sort_by == "label":
        pairs.sort(key=lambda x: x[0])
    elif sort_by == "value":
        pairs.sort(key=lambda x: x[1], reverse=True)

    sorted_labels, sorted_values = zip(*pairs)

    wedges, _texts, _autotexts = ax.pie(
        sorted_values, startangle=90, autopct=_autopct_formatter(sorted_values, value_type)
    )
    ax.set_title(title)
    ax.legend(wedges, sorted_labels, loc="center left", bbox_to_anchor=(1.0, 0.5), title="Classes")


def _save_figure(fig, out_path: Path, suptitle: str) -> None:
    fig.suptitle(suptitle, fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_single(summary_data: pd.DataFrame, columns, value_type: str, out_path: Path, suptitle: str) -> Path:
    values = summary_data.iloc[:, 0].to_numpy()
    class_labels = [str(idx) for idx in summary_data.index]
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    _plot_pie_with_legend(ax, values, class_labels, value_type, title=str(columns[0]))
    _save_figure(fig, out_path, suptitle)
    return out_path


def _plot_two(summary_data: pd.DataFrame, value_type: str, out_path: Path, suptitle: str) -> Path:
    row_index = summary_data.index
    class_labels = _class_labels_from_columns(summary_data.columns)
    n_pies = min(2, len(row_index))
    fig, axes = plt.subplots(1, n_pies, figsize=(6 * n_pies, 5))
    axes = [axes] if n_pies == 1 else axes
    for ax, row_label in zip(axes, row_index[:n_pies]):
        row = summary_data.loc[row_label]
        _plot_pie_with_legend(ax, row.to_numpy(), class_labels, value_type, title=str(row_label))
    _save_figure(fig, out_path, suptitle)
    return out_path


def _plot_three(summary_data: pd.DataFrame, axes_width: int, value_type: str, out_path: Path, suptitle: str) -> Path:
    row_index = summary_data.index
    class_labels = _class_labels_from_columns(summary_data.columns)
    n_rows = len(row_index)
    grid_w = max(1, int(axes_width))
    grid_h = math.ceil(n_rows / grid_w)
    fig, axes = plt.subplots(grid_h, grid_w, figsize=(5 * grid_w, 5 * grid_h))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for i, row_label in enumerate(row_index):
        row = summary_data.loc[row_label]
        _plot_pie_with_legend(axes[i], row.to_numpy(), class_labels, value_type, title=str(row_label))
    for j in range(n_rows, grid_w * grid_h):
        axes[j].axis("off")
    _save_figure(fig, out_path, suptitle)
    return out_path


def get_categorical_summary_plot(
    summary_data: pd.DataFrame,
    columns: Sequence[str],
    axes_width: int = 3,
    output_dir: str | None = None,
    filename_stem: str | None = None,
    value_type: str = "pct",
) -> Path:
    """Save pie charts (PNG) where wedges show values and class labels are legends.

    Layout:
      - 1 col: one pie for the distribution.
      - 2 cols: single figure with up to two pies (first two rows).
      - 3 cols: grid of pies (width=axes_width), one per row.

    value_type: 'count' → integer counts; 'pct' → percentage labels with %.
    """
    if value_type not in {"count", "pct"}:
        raise ValueError("value_type must be 'count' or 'pct'.")
    if not isinstance(summary_data, pd.DataFrame):
        raise ValueError("summary_data must be a pandas DataFrame.")
    if not columns or not (1 <= len(columns) <= 3):
        raise ValueError("columns must be a sequence of 1 to 3 names used in the summary.")
    if axes_width < 1:
        raise ValueError("axes_width must be >= 1.")

    stem = filename_stem or f"categorical_plot__{'__'.join(columns)}"
    out_dir = Path(output_dir) if output_dir else DataDirs.FIGURES
    out_path = out_dir / f"{stem}.png"
    suptitle = f"Categorical Summary — {' • '.join(columns)}"

    if len(columns) == 1:
        return _plot_single(summary_data, columns, value_type, out_path, suptitle)
    if len(columns) == 2:
        return _plot_two(summary_data, value_type, out_path, suptitle)
    return _plot_three(summary_data, axes_width, value_type, out_path, suptitle)


def _validate_bar_inputs(input_data: pd.Series, value_type: str, output_dir: Optional[str], file_name: str) -> Path:
    """Validate common inputs and return the resolved output path."""
    if not isinstance(input_data, pd.Series):
        raise ValueError("input_data must be a pandas Series.")
    if value_type not in {"count", "pct"}:
        raise ValueError("value_type must be 'count' or 'pct'.")
    if not file_name:
        raise ValueError("file_name must be provided.")
    out_dir = Path(output_dir) if output_dir else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (file_name if file_name.lower().endswith(".png") else f"{file_name}.png")
    return out_path


def _format_value_label(val: float, value_type: str) -> str:
    """Return integer counts or percentage with % (one decimal)."""
    if value_type == "count":
        return f"{int(round(float(val))):d}"
    return f"{float(val):.1f}%"


def _finalize_and_save(fig, out_path: Path, title: Optional[str]) -> Path:
    """Apply a big title and save the figure to PNG."""
    if title:
        fig.suptitle(str(title), fontsize=16)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_save_bar_chart(
    input_data: pd.Series,
    value_type: str,
    output_dir: Optional[str],
    file_name: str,
    title: Optional[str] = None,
    sort_by: Optional[str] = 'value',
    ascending: bool = False,
    drop_zeros: bool = True,
    zero_threshold: float = 0.0,
) -> Path:
    """Save a labeled bar chart from a Series; returns the PNG path.

    - Bars are labeled with values (counts or percentages).
    - Bars may be sorted by value/label and zeros can be dropped.
    - The order otherwise follows the Series index order.
    - If no bars remain (empty or dropped), saves a '(no data)' placeholder.
    """
    out_path = _validate_bar_inputs(input_data, value_type, output_dir, file_name)


    data = pd.DataFrame({"label": input_data.index.astype(str), "value": input_data.astype(float).values})

    if drop_zeros:
        data = data[abs(data["value"]) > float(zero_threshold)]

    if sort_by == "value":
        data = data.sort_values("value", ascending=ascending, kind="mergesort")
    elif sort_by == "label":
        data = data.sort_values("label", ascending=ascending, kind="mergesort")

    labels = data["label"].tolist()
    values = data["value"].to_numpy()

    fig, ax = plt.subplots(1, 1, figsize=(max(5, len(labels) * 0.9), 5))

    if len(values) == 0 or (not any(map(lambda x: abs(x) > 0, values))):
        ax.axis("off")
        ax.text(0.5, 0.5, "(no data)", ha="center", va="center")
        return _finalize_and_save(fig, out_path, title)

    bars = ax.bar(range(len(values)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")


    ymax = max(values) if len(values) else 1.0
    ax.set_ylim(0, ymax * 1.15)


    formatted = [_format_value_label(v, value_type) for v in values]
    ax.bar_label(bars, labels=formatted, padding=3)

    return _finalize_and_save(fig, out_path, title)
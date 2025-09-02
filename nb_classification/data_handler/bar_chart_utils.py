
from __future__ import annotations

from pathlib import Path
from typing import Optional
import pandas as pd
import matplotlib.pyplot as plt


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
) -> Path:
    """Save a labeled bar chart from a Series; returns the PNG path.

    - Bars are labeled with values (counts or percentages).
    - The order of bars follows the Series index order.
    - If the series is empty or sums to 0, an empty chart is saved with '(no data)'.
    """
    out_path = _validate_bar_inputs(input_data, value_type, output_dir, file_name)

    # Prepare data
    values = input_data.astype(float).to_numpy()
    labels = [str(i) for i in input_data.index]

    fig, ax = plt.subplots(1, 1, figsize=(max(5, len(labels) * 0.9), 5))

    if len(values) == 0 or (not any(map(lambda x: abs(x) > 0, values))):
        ax.axis("off")
        ax.text(0.5, 0.5, "(no data)", ha="center", va="center")
        return _finalize_and_save(fig, out_path, title)

    bars = ax.bar(range(len(values)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")

    # Slight headroom for labels
    ymax = max(values) if len(values) else 1.0
    ax.set_ylim(0, ymax * 1.15)

    # Attach labels
    formatted = [_format_value_label(v, value_type) for v in values]
    ax.bar_label(bars, labels=formatted, padding=3)

    return _finalize_and_save(fig, out_path, title)

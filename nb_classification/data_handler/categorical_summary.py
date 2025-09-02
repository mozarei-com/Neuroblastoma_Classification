from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple, Optional
import pandas as pd

from nb_classification.settings.settings import DataDirs, TARGET_VARIABLE


def _prepare_categoricals(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Copy selected columns, fill missing as 'Missing', and cast to ordered Categoricals."""
    data = df.loc[:, list(cols)].copy()
    data = data.fillna("Missing")
    for c in cols:
        order = pd.unique(data[c])  # preserve first-seen order
        data[c] = pd.Categorical(data[c].astype(object), categories=order, ordered=True)
    return data


def _compute_counts(data: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Compute counts in the required layout using efficient groupby+unstack."""
    if len(cols) == 1:
        s = data.groupby(cols[0], observed=True).size()
        return s.to_frame("count")
    if len(cols) == 2:
        s = data.groupby([cols[0], cols[1]], observed=True).size()
        return s.unstack(cols[1], fill_value=0)
    s = data.groupby([cols[0], cols[1], cols[2]], observed=True).size()
    return s.unstack([1, 2], fill_value=0)


def _compute_percentages(counts: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Percentages: one column → overall; two/three columns → row-wise (sum to 100)."""
    if len(cols) == 1:
        total = counts["count"].sum()
        pct = counts["count"].astype(float) / total * 100 if total else counts["count"].astype(float)
        return pct.to_frame("percent")
    row_totals = counts.sum(axis=1)
    with pd.option_context("mode.use_inf_as_na", True):
        return counts.div(row_totals.replace({0: pd.NA}), axis=0) * 100


def _validate_inputs(input_data: pd.DataFrame, columns: Sequence[str]) -> None:
    """Basic validation for common issues; raises ValueError with clear message."""
    if not isinstance(input_data, pd.DataFrame):
        raise ValueError("input_data must be a pandas DataFrame.")
    if not columns or not (1 <= len(columns) <= 3):
        raise ValueError("columns must be a sequence of 1 to 3 column names.")
    missing = [c for c in columns if c not in input_data.columns]
    if missing:
        raise ValueError(f"columns not found in input_data: {missing}")


def get_categorical_summary(
    input_data: pd.DataFrame,
    columns: Sequence[str],
    save_csv: bool = False,
    output_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary_counts, summary_pcts) for up to three categorical columns.

    Layout:
      - 1 col: index=unique of col1, single column ["count"] / ["percent"].
      - 2 cols: rows=unique of col1, columns=unique of col2.
      - 3 cols: rows=unique of col1, columns is a MultiIndex (col2, col3).

    Missing values are shown as the literal "Missing".
    If save_csv=True, CSVs are written into output_dir.
    """
    _validate_inputs(input_data, columns)
    data = _prepare_categoricals(input_data, columns)
    summary_counts = _compute_counts(data, columns)
    summary_pcts = _compute_percentages(summary_counts, columns)

    if save_csv:
        if not output_dir:
            output_dir = DataDirs.ANALYSIS
        out = Path(output_dir)
        stem = "_".join(columns)
        summary_counts.to_csv(out / f"categorical_counts__{stem}.csv", index=True)
        summary_pcts.to_csv(out / f"categorical_pcts__{stem}.csv", index=True)

    return summary_counts, summary_pcts

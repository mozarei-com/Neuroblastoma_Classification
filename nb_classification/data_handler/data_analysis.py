from pathlib import Path
from typing import Optional, Union
import numpy as np
import pandas as pd


def value_counts_wide(
    df: pd.DataFrame,
    nan_label: str = "NaN",
    sort_columns: bool = True
) -> pd.DataFrame:
    """Column-wise value counts pivoted to wide format."""
    counts = pd.DataFrame.from_dict(
        {c: df[c].value_counts(dropna=False) for c in df.columns},
        orient="index"
    )
    counts.rename(columns=lambda x: nan_label if pd.isna(x) else x, inplace=True)
    counts = counts.T.groupby(level=0).sum().T  # collapse possible duplicate labels
    counts.fillna(0, inplace=True)
    counts = counts.astype(int)
    if sort_columns:
        counts = counts.reindex(
            sorted(counts.columns, key=lambda k: (k == nan_label, str(k))), axis=1
        )
    return counts


def row_percentages(
    counts_wide: pd.DataFrame,
    drop_col: Optional[Union[str, list]] = "NaN",
    decimals: int = 2
) -> pd.DataFrame:
    """Row-wise percentages from a wide counts table."""
    drop_col = [] if drop_col is None else ([drop_col] if isinstance(drop_col, str) else drop_col)
    numer = counts_wide.drop(columns=drop_col, errors="ignore")
    denom = numer.sum(axis=1).replace(0, np.nan)
    pct = (numer.div(denom, axis=0) * 100).round(decimals)
    return pct.fillna(0)


def save_csv(df: pd.DataFrame, path: Union[str, Path]) -> Path:
    """Save a DataFrame to CSV, ensuring the directory exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return path

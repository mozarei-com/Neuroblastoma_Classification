from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from typing import List, Dict
from sklearn.model_selection import train_test_split


from nb_classification.settings.settings import BASE_DATA_DIR, RAW_DATA_TYPE, TARGET_VARIABLE, RANDOM_STATE

def _resolved_stem(path: str | Path | None, base_dir: str | Path, target: str) -> Path:
    """Return a Path to the file stem (no extension)."""
    return Path(path) if path else Path(base_dir) / "raw_data" / target

def load_raw_data(
    path: str | Path | None = None,
    *,
    data_type: str | None = None,
    base_dir: str | Path = BASE_DATA_DIR,
    target: str = TARGET_VARIABLE,
    sheet: str | None = None,
    dtype=None,
) -> pd.DataFrame:
    """Load CSV/Excel raw data; columns are stripped of leading/trailing spaces."""
    kind = (data_type or RAW_DATA_TYPE).lower().strip()
    stem = _resolved_stem(path, base_dir, target)
    sheet = sheet or target
    if kind == "csv":
        df = pd.read_csv(stem.with_suffix(".csv"), dtype=dtype)
    elif kind == "excel":
        df = pd.read_excel(stem.with_suffix(".xlsx"), sheet_name=sheet, dtype=dtype)
    else:
        raise ValueError(f"Unsupported data_type: {kind!r} (use 'csv' or 'excel')")
    df.columns = df.columns.str.strip()
    return df

def split_data(input_data, test_size = 0.25, target_variable = TARGET_VARIABLE, 
               random_state = RANDOM_STATE):

    data = input_data.copy()

    X = data.drop(columns = [target_variable], axis = 1)
    y = data[target_variable]

    return train_test_split(X, y, test_size = test_size, 
                            random_state = random_state,
                            stratify = y)

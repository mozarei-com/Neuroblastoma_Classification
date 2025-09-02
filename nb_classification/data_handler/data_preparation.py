from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from typing import List, Dict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

from nb_classification.settings.settings import DataDirs, RAW_DATA_TYPE, \
    TARGET_VARIABLE, RANDOM_STATE, NOMINAL_VARS, ORDINAL_VARS
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()


def _resolved_stem(path: str | Path | None, base_dir: str | Path, target: str) -> Path:
    """Return a Path to the file stem (no extension)."""
    return Path(path) if path else Path(base_dir) / "raw_data" / target


def load_raw_data(
    path: str | Path | None = None,
    *,
    data_type: str | None = None,
    base_dir: str | Path = DataDirs.BASE,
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
    df = perform_custom_preprocessing(df, target_variable=target)
    return df


def get_variable_types(input_data: pd.DataFrame = pd.DataFrame(), 
                       exclude_target: bool = True):
    if input_data.empty:
        data = load_raw_data()
    else:
        data = input_data.copy()
    
    if exclude_target:
        data.drop(columns = [TARGET_VARIABLE], inplace = True)
    
    var_types = [
    'nominal' if col in NOMINAL_VARS
    else 'ordinal' if col in ORDINAL_VARS
    else 'binary'
    for col in data.columns
    ]
    return var_types


def perform_custom_preprocessing(input_data: pd.DataFrame, 
                                  target_variable: str = TARGET_VARIABLE) -> pd.DataFrame:
    data = input_data.copy()

    data['Primary Tumor Site'] = data['Primary Tumor Site'].replace(5, 4)

    data.drop(columns = ['Lymphovascular invasion'], inplace = True)

    # data['Stage'] = data['Stage'].replace(5, 4)

    if target_variable == 'Relapse':
        data.drop(columns = ['Relapse Site'], inplace = True)
    elif target_variable == 'Relapse Site':
        data.drop(columns = ['Relapse'], inplace = True)
    
    return data


def split_data(input_data, test_size = 0.25, target_variable = TARGET_VARIABLE, 
               random_state = RANDOM_STATE):

    data = input_data.copy()

    X = data.drop(columns = [target_variable], axis = 1)
    y = data[target_variable]

    return train_test_split(X, y, test_size = test_size, 
                            random_state = random_state,
                            stratify = y)


def load_imputed_data(imputation_method: str, target_variable: str = TARGET_VARIABLE):
    
    data_dict = {'train': {}, 'test': {}}

    for set_name in data_dict.keys():
        imp_file_name = f"{target_variable}_{set_name}_imputed_{imputation_method}.csv"
        imputed_data = pd.read_csv(DataDirs.IMPUTATION / imp_file_name)

        if set_name == 'test':
            _, X_test, _, y_test = split_data(imputed_data, 
                                              target_variable=target_variable)
            imputed_data = pd.concat([X_test, y_test], axis = 1)
        logger.info(f"Imputed data for {TARGET_VARIABLE} - {imputation_method} - {set_name} loaded with shape {imputed_data.shape}")
        data_dict[set_name]['X'] = imputed_data.drop(columns = [target_variable])
        data_dict[set_name]['y'] = imputed_data[target_variable]

    return data_dict


def get_onehot_transformer(var_types: List[str], passthrough: False):
    if not passthrough:
        nominal_vars_idx = [idx for idx, var in enumerate(var_types) if (var.lower() == 'nominal')]
        onehot_transformer = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", 
                                  sparse_output=False), 
                                  nominal_vars_idx)
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    else:
        onehot_transformer = "passthrough"
    return onehot_transformer

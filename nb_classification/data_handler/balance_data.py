from __future__ import annotations

from collections import Counter
from typing import Sequence, Tuple, Optional, Union

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler

from nb_classification.settings.settings import RANDOM_STATE
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()


def _categorical_mask(var_types: Sequence[str]) -> np.ndarray:
    """Return boolean mask for SMOTENC from a var_type list."""
    cats = {"nominal", "binary", "ordinal"}
    return np.array([str(t).lower() in cats for t in var_types], dtype=bool)


def _safe_k_neighbors(y: Union[Sequence, pd.Series]) -> int:
    """Choose k in [1,5] based on the smallest class size."""
    counts = Counter(pd.Series(y).tolist())
    min_count = min(counts.values())
    return max(1, min(5, min_count - 1))


def balance_data(
    X_train: Union[pd.DataFrame, np.ndarray],
    y_train: Union[pd.Series, np.ndarray, Sequence],
    var_types: Sequence[str],
    passthrough: bool = False,
    random_state: Optional[int] = RANDOM_STATE,
) -> Tuple[Union[pd.DataFrame, np.ndarray], Union[pd.Series, np.ndarray]]:
    """
    Balance the training set using SMOTENC; preserves pandas types when possible.
    Treats 'nominal', 'binary', and 'ordinal' as categorical for SMOTENC.
    """
    if passthrough:
        return X_train, y_train
    n_features = X_train.shape[1] if hasattr(X_train, "shape") else len(X_train[0])
    if len(var_types) != n_features:
        logger.info(f"Balancing: n_features: {n_features}, n_var_types: {len(var_types)}")
        raise ValueError("var_types length must match number of features.")

    is_df = isinstance(X_train, pd.DataFrame)
    columns = X_train.columns if is_df else None
    cat_mask = _categorical_mask(var_types)
    k = _safe_k_neighbors(y_train)

    logger.info("Class distribution before: %s", dict(Counter(pd.Series(y_train).tolist())))
    logger.info("Using SMOTENC(k_neighbors=%d). Categorical cols: %s", k, list(np.where(cat_mask)[0]))

    try:
        smote = SMOTENC(
            categorical_features=cat_mask,
            random_state=random_state,
            k_neighbors=k
        )
        X_res, y_res = smote.fit_resample(X_train, y_train)
    except ValueError as e:
        logger.warning("SMOTENC failed (%s). Falling back to RandomOverSampler.", e)
        ros = RandomOverSampler(random_state=random_state)
        X_res, y_res = ros.fit_resample(X_train, y_train)

    if is_df:
        X_res = pd.DataFrame(X_res, columns=columns)
    if isinstance(y_train, pd.Series):
        y_res = pd.Series(y_res, name=y_train.name)

    logger.info("Class distribution after: %s", dict(Counter(pd.Series(y_res).tolist())))
    return X_res, y_res

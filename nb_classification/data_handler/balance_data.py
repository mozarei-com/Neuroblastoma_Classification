from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Iterable, List, Sequence, Tuple, Union, Optional

from imblearn.over_sampling import SMOTENC
from collections import Counter

from nb_classification.settings.settings import RANDOM_STATE
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()

ArrayLike = Union["pd.DataFrame", "pd.Series", np.ndarray, Sequence]


def _indices_for(var_types: Sequence[str], kinds: set) -> List[int]:
    """Return feature indices whose type is in `kinds`."""
    return [i for i, t in enumerate(var_types) if t in kinds]


def _safe_k_neighbors(y: ArrayLike) -> Optional[int]:
    """
    Pick a SMOTE k_neighbors that won't exceed (minority_count - 1).
    Return None if oversampling is impossible (any class has < 2 samples).
    """
    y_arr = y.values if (pd and isinstance(y, pd.Series)) else np.asarray(y)
    counts = Counter(y_arr)
    min_count = min(counts.values())
    if min_count < 2:
        return None
    return max(1, min(5, min_count - 1))


def _postprocess_round_cast(
    X_res: np.ndarray, X_orig: ArrayLike, var_types: Sequence[str]
) -> np.ndarray:
    """
    Round categorical & ordinal columns; clip to original observed bounds for stability.
    Cast nominal/binary back to int; leave numeric as-is.
    """
    X0 = X_orig.values if (pd and isinstance(X_orig, pd.DataFrame)) else np.asarray(X_orig)
    Xr = np.array(X_res, copy=True)
    mins, maxs = X0.min(axis=0), X0.max(axis=0)

    for j, t in enumerate(var_types):
        if t in {"nominal", "binary", "ordinal"}:
            Xr[:, j] = np.clip(np.rint(Xr[:, j]), mins[j], maxs[j])
            if t in {"nominal", "binary"}:
                Xr[:, j] = Xr[:, j].astype(int, copy=False)
    return Xr


def _reconstruct_like(
    X: ArrayLike, X_res: np.ndarray, y: ArrayLike, y_res: np.ndarray
) -> Tuple[ArrayLike, ArrayLike]:
    """Return resampled X/y in the same container types as inputs when feasible."""
    X_out, y_out = X_res, y_res
    if pd and isinstance(X, pd.DataFrame):
        X_out = pd.DataFrame(X_res, columns=X.columns)
    if pd and isinstance(y, pd.Series):
        y_out = pd.Series(y_res, name=y.name)
    return X_out, y_out


def balance_data_smotenc(
    X_train: ArrayLike,
    y_train: ArrayLike,
    var_types: Sequence[str],
    passthrough: bool = False,
    random_state: Optional[int] = RANDOM_STATE,
) -> Tuple[ArrayLike, ArrayLike]:
    """
    Balance X_train/y_train using SMOTENC with mixed feature types.

    Parameters
    ----------
    X_train : array-like (n_samples, n_features) or DataFrame
    y_train : array-like (n_samples,) or Series
    var_types : list[str] of length n_features with values in
                {'numeric', 'nominal', 'ordinal', 'binary'}.
                Ordinal is treated as numeric during SMOTE and rounded afterward.
    passthrough : if True, skip balancing and return inputs unchanged
    random_state : int | None, for reproducibility

    Returns
    -------
    (X_train_balanced, y_train_balanced) with the same container types as inputs.
    """
    if passthrough:
        logger.info("Passthrough=True; returning inputs unchanged.")
        return X_train, y_train

    cat_idx = _indices_for(var_types, {"nominal", "binary"})
    k = _safe_k_neighbors(y_train)
    if k is None:
        logger.warning("Minority class has <2 samples; cannot apply SMOTENC. Returning inputs.")
        return X_train, y_train

    logger.info(f"Running SMOTENC with {len(cat_idx)} categorical features, k_neighbors={k}.")
    X_arr = X_train.values if (pd and isinstance(X_train, pd.DataFrame)) else np.asarray(X_train)
    y_arr = y_train.values if (pd and isinstance(y_train, pd.Series)) else np.asarray(y_train)

    logger.info(f"y distribution before balancing: {Counter(y_arr)}")

    smote = SMOTENC(
        categorical_features=cat_idx,
        k_neighbors=k,
        sampling_strategy="auto",
        random_state=random_state,
    )

    X_res, y_res = smote.fit_resample(X_arr, y_arr)
    X_res = _postprocess_round_cast(X_res, X_train, var_types)
    logger.info(f"y distribution after balancing: {Counter(y_res)}")
    return _reconstruct_like(X_train, X_res, y_train, y_res)
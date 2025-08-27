from __future__ import annotations
import logging
from typing import Iterable, Optional, Sequence, Tuple
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from nb_classification.settings.settings import RANDOM_STATE
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()


def _as_numpy(X) -> np.ndarray:
    """Return X as a float ndarray (to allow NaNs) without copying when possible."""
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D.")
    return X


def _resolve_cat_mask(
    X: np.ndarray,
    cat_features: Optional[Iterable[int] | Sequence[bool]],
    max_cat_unique: int,
) -> np.ndarray:
    """Return boolean mask for categorical columns."""
    n_features = X.shape[1]
    if cat_features is None:
        # Heuristic: integer-like columns with small unique set -> categorical
        cat = np.zeros(n_features, dtype=bool)
        for j in range(n_features):
            col = X[:, j]
            vals = col[~np.isnan(col)]
            if vals.size and np.all(np.equal(np.mod(vals, 1), 0)) and np.unique(vals).size <= max_cat_unique:
                cat[j] = True
        return cat
    cat = np.zeros(n_features, dtype=bool)
    if isinstance(cat_features, (list, tuple, np.ndarray)) and np.array(cat_features).dtype == bool:
        cat[:] = np.array(cat_features, dtype=bool)
    else:
        cat[list(cat_features)] = True
    return cat


def _num_ranges(X: np.ndarray, cat_mask: np.ndarray) -> np.ndarray:
    """Compute (max-min) per numeric column; 0 if no variance or if categorical."""
    rng = np.zeros(X.shape[1], dtype=float)
    num_idx = ~cat_mask
    if np.any(num_idx):
        data = X[:, num_idx]
        with np.errstate(all="ignore"):
            rng[num_idx] = np.nanmax(data, axis=0) - np.nanmin(data, axis=0)
        rng[~np.isfinite(rng)] = 0.0
    return rng


def _safe_mode(arr: np.ndarray) -> float:
    """Mode ignoring NaNs; returns np.nan if no valid values."""
    vals = arr[~np.isnan(arr)]
    if vals.size == 0:
        return np.nan
    u, inv = np.unique(vals, return_inverse=True)
    counts = np.bincount(inv)
    return u[np.argmax(counts)]


def _safe_median(arr: np.ndarray) -> float:
    """Median ignoring NaNs; returns np.nan if no valid values."""
    vals = arr[~np.isnan(arr)]
    return np.nan if vals.size == 0 else float(np.median(vals))


def _gower_distances(
    A: np.ndarray, B: np.ndarray, cat_mask: np.ndarray, num_ranges: np.ndarray
) -> np.ndarray:
    """Pairwise Gower distance between A (n_a,p) and B (n_b,p)."""
    n_a, n_b, p = A.shape[0], B.shape[0], A.shape[1]
    sums = np.zeros((n_a, n_b), dtype=float)
    counts = np.zeros((n_a, n_b), dtype=float)
    for j in range(p):
        a, b = A[:, j], B[:, j]
        valid = (~np.isnan(a))[:, None] & (~np.isnan(b))[None, :]
        if cat_mask[j]:
            diff = (a[:, None] != b[None, :]).astype(float)
        else:
            r = num_ranges[j]
            diff = np.zeros((n_a, n_b)) if r == 0 else np.abs(a[:, None] - b[None, :]) / r
        sums += diff * valid
        counts += valid
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.where(counts > 0, sums / counts, np.inf)
    return D


def _weighted_impute(values: np.ndarray, weights: np.ndarray, is_cat: bool) -> float:
    """Weighted mean for numeric; weighted mode for categorical."""
    mask = ~np.isnan(values) & np.isfinite(weights)
    if not np.any(mask):
        return np.nan
    v, w = values[mask], weights[mask]
    if is_cat:
        u, inv = np.unique(v, return_inverse=True)
        wsum = np.bincount(inv, weights=w, minlength=u.size)
        return float(u[np.argmax(wsum)])
    return float(np.average(v, weights=w))


def _column_fallback(col: np.ndarray, is_cat: bool) -> float:
    """Fallback value if no neighbors exist."""
    return _safe_mode(col) if is_cat else _safe_median(col)


class GowerKNNImputer(BaseEstimator, TransformerMixin):
    """
    KNN imputer using Gower distance (supports mixed data incl. purely categorical).
    - cat_features: indices or boolean mask of categorical columns (optional).
    - weights: 'uniform' or 'distance'.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        cat_features: Optional[Iterable[int] | Sequence[bool]] = None,
        weights: str = "distance",
        max_cat_unique: int = 20,
        verbose: int = 0,
        random_state: Optional[int] = RANDOM_STATE,
    ):
        self.n_neighbors = n_neighbors
        self.cat_features = cat_features
        self.weights = weights
        self.max_cat_unique = max_cat_unique
        self.verbose = verbose
        self.random_state = random_state


    def fit(self, X, y=None):
        X = _as_numpy(X)
        self._cat_mask = _resolve_cat_mask(X, self.cat_features, self.max_cat_unique)
        self._num_ranges = _num_ranges(X, self._cat_mask)
        self._is_cat_col = self._cat_mask  # alias for readability
        # Precompute per-column fallback statistics
        self._fallbacks_ = np.array(
            [_column_fallback(X[:, j], self._is_cat_col[j]) for j in range(X.shape[1])],
            dtype=float,
        )
        self._fit_X = X.copy()
        if self.verbose:
            n_cat = int(self._cat_mask.sum())
            logger.setLevel(logging.INFO)
            logger.info("Fitted on shape=%s, categorical=%d, numeric=%d", X.shape, n_cat, X.shape[1] - n_cat)
        return self

    def transform(self, X):
        X = _as_numpy(X).copy()
        D = _gower_distances(X, self._fit_X, self._cat_mask, self._num_ranges)
        for j in range(X.shape[1]):
            missing_idx = np.isnan(X[:, j])
            if not np.any(missing_idx):
                continue
            candidates = ~np.isnan(self._fit_X[:, j])
            if not np.any(candidates):
                # Entire column missing in fit set -> use fallback column-wide
                X[missing_idx, j] = self._fallbacks_[j]
                continue
            d_sub = D[:, candidates]
            vals = self._fit_X[candidates, j]
            for i in np.where(missing_idx)[0]:
                drow = d_sub[i]
                finite = np.isfinite(drow)
                if not np.any(finite):
                    X[i, j] = self._fallbacks_[j]
                    continue
                order = np.argsort(drow[finite])[: self.n_neighbors]
                nn_dist = drow[finite][order]
                nn_vals = vals[finite][order]
                if self.weights == "uniform":
                    w = np.ones_like(nn_dist)
                else:
                    w = 1.0 / (nn_dist + 1e-12)
                X[i, j] = _weighted_impute(nn_vals, w, self._is_cat_col[j])
        return X

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y).transform(X)

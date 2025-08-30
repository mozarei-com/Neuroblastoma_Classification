from __future__ import annotations
from typing import Iterable, Optional, Sequence, Dict
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from nb_classification.settings.settings import RANDOM_STATE
from nb_classification.utils.logging_setup import get_logger 
logger = get_logger()


def _as_numpy(X) -> np.ndarray:
    """Return X as float ndarray (allows NaNs)."""
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D.")
    return X


def _resolve_mask(n_features: int, feats: Optional[Iterable[int] | Sequence[bool]]) -> np.ndarray:
    """Convert indices/bool list/None into a boolean mask of length n_features."""
    if feats is None:
        return np.zeros(n_features, dtype=bool)
    arr = np.array(list(feats)) if not isinstance(feats, np.ndarray) else feats
    mask = np.zeros(n_features, dtype=bool)
    if arr.dtype == bool:
        mask[:] = arr.astype(bool)
    else:
        mask[list(arr)] = True
    return mask


def _infer_cat_mask(X: np.ndarray, cat_features, max_cat_unique: int) -> np.ndarray:
    """If cat_features is None: integer-like & low-cardinality columns are categorical."""
    p = X.shape[1]
    if cat_features is not None:
        return _resolve_mask(p, cat_features)
    cat = np.zeros(p, dtype=bool)
    for j in range(p):
        col = X[:, j]
        v = col[~np.isnan(col)]
        if v.size and np.all(np.equal(np.mod(v, 1), 0)) and np.unique(v).size <= max_cat_unique:
            cat[j] = True
    return cat


def _num_ranges(X: np.ndarray, cat_mask: np.ndarray) -> np.ndarray:
    """Robust numeric scale per column: IQR; fallback to (max-min)."""
    rng = np.zeros(X.shape[1], dtype=float)
    num = ~cat_mask
    if np.any(num):
        data = X[:, num]
        with np.errstate(all="ignore"):
            q75 = np.nanpercentile(data, 75, axis=0)
            q25 = np.nanpercentile(data, 25, axis=0)
            iqr = q75 - q25
            alt = np.nanmax(data, axis=0) - np.nanmin(data, axis=0)
        rng[num] = np.where(iqr > 0, iqr, alt)
        rng[~np.isfinite(rng)] = 0.0
    return rng


def _column_weights(X: np.ndarray, cat_mask: np.ndarray, min_entropy: float = 1e-6) -> np.ndarray:
    """Down-weight near-constant or highly-missing columns; normalize to mean 1."""
    n, p = X.shape
    w = np.ones(p, dtype=float)
    miss = np.mean(np.isnan(X), axis=0)
    w *= (1.0 - miss)  # columns that overlap more get larger weight
    for j in range(p):
        col = X[:, j]
        col = col[~np.isnan(col)]
        if col.size == 0:
            w[j] = 0.0
            continue
        if cat_mask[j]:
            vals, cnt = np.unique(col, return_counts=True)
            prob = cnt / cnt.sum()
            ent = -np.sum(prob * np.log(prob + 1e-12)) / max(np.log(len(vals)), 1e-12)
            w[j] *= max(ent, min_entropy)
        else:
            iqr = np.percentile(col, 75) - np.percentile(col, 25)
            w[j] *= 1.0 if iqr > 0 else min_entropy
    m = w.mean() if w.size else 1.0
    return w / max(m, 1e-12)


def _gower_distances(A: np.ndarray, B: np.ndarray, cat: np.ndarray,
                     ranges: np.ndarray, col_w: np.ndarray,
                     overlap_penalty: float = 0.1) -> np.ndarray:
    """Gower distance with column weights and a tiny penalty for low-overlap pairs."""
    n_a, n_b, p = A.shape[0], B.shape[0], A.shape[1]
    sums = np.zeros((n_a, n_b), dtype=float)
    counts = np.zeros((n_a, n_b), dtype=float)
    for j in range(p):
        a, b, wj = A[:, j], B[:, j], col_w[j]
        valid = (~np.isnan(a))[:, None] & (~np.isnan(b))[None, :]
        if cat[j]:
            diff = (a[:, None] != b[None, :]).astype(float)
        else:
            r = ranges[j]
            diff = np.zeros((n_a, n_b)) if r == 0 else np.abs(a[:, None] - b[None, :]) / r
        sums += wj * diff * valid
        counts += wj * valid
    base = np.where(counts > 0, sums / counts, np.inf)
    adj = base + overlap_penalty / np.maximum(counts, 1.0)
    adj[~np.isfinite(adj)] = np.inf
    return adj


def _safe_mode(arr: np.ndarray) -> float:
    v = arr[~np.isnan(arr)]
    if v.size == 0:
        return np.nan
    u, inv = np.unique(v, return_inverse=True)
    cnt = np.bincount(inv)
    return float(u[np.argmax(cnt)])


def _safe_median(arr: np.ndarray) -> float:
    v = arr[~np.isnan(arr)]
    return np.nan if v.size == 0 else float(np.median(v))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    m = ~np.isnan(values) & np.isfinite(weights)
    if not np.any(m):
        return np.nan
    v, w = values[m], weights[m]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(v[np.searchsorted(cdf, 0.5)])


def _smoothed_weighted_mode(values: np.ndarray,
                            weights: np.ndarray,
                            prior: Dict[float, float],
                            alpha: float = 0.15,
                            rebalance_gamma: float = 0.0) -> float:
    """Weighted mode + tiny prior smoothing; optional inverse-frequency rebalancing."""
    m = ~np.isnan(values) & np.isfinite(weights)
    if not np.any(m):
        return float(max(prior.items(), key=lambda kv: kv[1])[0]) if prior else np.nan
    v, w = values[m], weights[m]
    u, inv = np.unique(v, return_inverse=True)
    vote = np.bincount(inv, weights=w, minlength=u.size).astype(float)
    if rebalance_gamma > 0 and prior:
        p = np.array([prior.get(float(c), 0.0) for c in u])
        vote /= np.power(np.clip(p, 1e-6, 1.0), rebalance_gamma)
    vote += alpha * np.array([prior.get(float(c), 0.0) for c in u])
    return float(u[int(np.argmax(vote))])


def _compute_priors(X: np.ndarray, cat: np.ndarray) -> list[dict[float, float]]:
    priors = []
    for j in range(X.shape[1]):
        if cat[j]:
            vals = X[~np.isnan(X[:, j]), j]
            if vals.size:
                u, cnt = np.unique(vals, return_counts=True)
                priors.append({float(u[k]): float(cnt[k] / cnt.sum()) for k in range(u.size)})
            else:
                priors.append({})
        else:
            priors.append({})
    return priors



class GowerKNNImputer(BaseEstimator, TransformerMixin):
    """
    KNN imputer for mixed data using Gower distance with small but effective tweaks:
    - Robust numeric scaling via IQR (fallback to range).
    - Column weights (entropy/variance × observed-rate).
    - Overlap penalty to avoid neighbors built on too-few overlapping features.
    - Prior-smoothed mode for categoricals (reduces majority collapse).
    - Weighted median for ordinal columns.
    Compatible with purely-categorical datasets.
    """
    def __init__(
        self,
        n_neighbors: Optional[int] = None,            # backward-compat alias
        n_neighbors_num: int = 5,
        n_neighbors_cat: int = 7,
        cat_features: Optional[Iterable[int] | Sequence[bool]] = None,
        ordinal_features: Optional[Iterable[int] | Sequence[bool]] = None,
        weights: str = "distance",
        overlap_penalty: float = 0.15,
        alpha_prior: float = 0.15,
        rebalance_gamma: float = 0.0,
        use_column_weights: bool = True,
        max_cat_unique: int = 20,
        random_state: Optional[int] = RANDOM_STATE,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.n_neighbors_num = int(n_neighbors_num)
        self.n_neighbors_cat = int(n_neighbors_cat)
        self.cat_features = cat_features
        self.ordinal_features = ordinal_features
        self.weights = weights
        self.overlap_penalty = float(overlap_penalty)
        self.alpha_prior = float(alpha_prior)
        self.rebalance_gamma = float(rebalance_gamma)
        self.use_column_weights = bool(use_column_weights)
        self.max_cat_unique = int(max_cat_unique)
        self.random_state = random_state


    def fit(self, X, y=None):
        X = _as_numpy(X)
        p = X.shape[1]
        self._is_cat_col = _infer_cat_mask(X, self.cat_features, self.max_cat_unique)
        self._is_ord_col = _resolve_mask(p, self.ordinal_features)
        self._num_ranges = _num_ranges(X, self._is_cat_col)
        self._col_weights = _column_weights(X, self._is_cat_col) if self.use_column_weights else np.ones(p)
        self._cat_priors = _compute_priors(X, self._is_cat_col)

        if self.n_neighbors is not None:
            self._k_num = int(self.n_neighbors)
            self._k_cat = int(self.n_neighbors)
        else:
            self._k_num = int(self.n_neighbors_num)
            self._k_cat = int(self.n_neighbors_cat)

        self._fallbacks = np.empty(p)
        for j in range(p):
            if self._is_cat_col[j] or self._is_ord_col[j]:
                self._fallbacks[j] = _safe_mode(X[:, j]) if self._is_cat_col[j] else _safe_median(X[:, j])
            else:
                self._fallbacks[j] = _safe_median(X[:, j])
        self._fit_X = X.copy()
        return self

    def _impute_one(self, nn_vals, nn_dist, j):
        if self.weights == "uniform":
            w = np.ones_like(nn_dist)
        else:
            w = 1.0 / (nn_dist + 1e-12)
        if self._is_cat_col[j]:
            return _smoothed_weighted_mode(nn_vals, w, self._cat_priors[j],
                                           alpha=self.alpha_prior, rebalance_gamma=self.rebalance_gamma)
        if self._is_ord_col[j]:
            return _weighted_median(nn_vals, w)
        ok = ~np.isnan(nn_vals)
        return float(np.average(nn_vals[ok], weights=w[ok])) if np.any(ok) else np.nan

    def transform(self, X):
        X = _as_numpy(X).copy()
        D = _gower_distances(X, self._fit_X, self._is_cat_col, self._num_ranges,
                             self._col_weights, overlap_penalty=self.overlap_penalty)
        for j in range(X.shape[1]):
            miss = np.isnan(X[:, j])
            if not np.any(miss):
                continue
            candidates = ~np.isnan(self._fit_X[:, j])
            if not np.any(candidates):
                X[miss, j] = self._fallbacks[j]
                continue
            d_sub = D[:, candidates]
            vals = self._fit_X[candidates, j]
            k = self._k_cat if self._is_cat_col[j] else self._k_num
            for i in np.where(miss)[0]:
                drow = d_sub[i]
                finite = np.isfinite(drow)
                if not np.any(finite):
                    X[i, j] = self._fallbacks[j]
                    continue
                order = np.argsort(drow[finite])[:k]
                nn_dist = drow[finite][order]
                nn_vals = vals[finite][order]
                val = self._impute_one(nn_vals, nn_dist, j)
                if np.isnan(val):
                    val = self._fallbacks[j]
                X[i, j] = val
        return X

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y).transform(X)

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, accuracy_score,
    f1_score, cohen_kappa_score, matthews_corrcoef,
)
from scipy.stats import ks_2samp, wasserstein_distance
from typing import Tuple, Optional, Dict, List
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()


def _to_numpy_dfaware(x):
    if isinstance(x, pd.DataFrame):
        return x.values, {"columns": x.columns, "index": x.index, "is_df": True}
    x = np.asarray(x)
    return (x.reshape(-1, 1), {"is_df": False}) if x.ndim == 1 else (x, {"is_df": False})

def _from_numpy_dfaware(arr: np.ndarray, meta):
    return pd.DataFrame(arr, index=meta["index"], columns=meta["columns"]) if meta.get("is_df", False) else arr

def _validate_inputs_missing(x: np.ndarray, missing_rate: float, mechanism: str) -> None:
    if not (0 <= missing_rate < 1):
        raise ValueError("missing_rate must be in [0, 1).")
    if mechanism not in {"mcar", "mar", "mnar", "block", "monotone"}:
        raise ValueError("Unsupported mechanism. Choose from {'mcar','mar','mnar','block','monotone'}.")
    if x.ndim != 2:
        raise ValueError("Input data must be 2D (n_samples x n_features).")

def _available_mask(x: np.ndarray) -> np.ndarray:
    return ~pd.isna(x)

def _standardize(col: np.ndarray) -> np.ndarray:
    m = np.nanmean(col); s = np.nanstd(col)
    return (col - m) / s if s > 0 else np.zeros_like(col)

def _calibrate_intercept(scores: np.ndarray, target_mean: float, eligible: np.ndarray, max_iter: int = 30) -> float:
    s = scores[eligible]
    if s.size == 0: return 0.0
    lo, hi = -12.0, 12.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        p = (1 / (1 + np.exp(-(s + mid)))).mean()
        hi, lo = (mid, lo) if p > target_mean else (hi, mid)
    return (lo + hi) / 2.0

def _top_up_to_rate(mask: np.ndarray, eligible: np.ndarray, missing_rate: float, rng: np.random.Generator) -> np.ndarray:
    target = int(round(missing_rate * int(eligible.sum())))
    current = int((mask & eligible).sum())
    shortfall = max(0, target - current)
    if shortfall == 0: return mask
    candidates = np.flatnonzero(eligible & ~mask)
    shortfall = min(shortfall, candidates.size)
    if shortfall > 0:
        chosen = rng.choice(candidates, size=shortfall, replace=False)
        flat = mask.ravel(); flat[chosen] = True; mask = flat.reshape(mask.shape)
    return mask

def _mechanism_mcar(x, eligible, missing_rate, rng):
    return (rng.random(x.shape) < missing_rate) & eligible

def _mechanism_mnar(x, eligible, missing_rate, rng):
    n, p = x.shape
    mask = np.zeros_like(x, dtype=bool)
    for j in range(p):
        s = _standardize(x[:, j])
        b = _calibrate_intercept(np.abs(s), missing_rate, eligible[:, j])
        probs = 1 / (1 + np.exp(-(np.abs(s) + b)))
        mask[:, j] = (rng.random(n) < probs) & eligible[:, j]
    return mask

def _mechanism_mar(x, eligible, missing_rate, rng, k_pred: int = 3):
    n, p = x.shape
    mask = np.zeros((n, p), dtype=bool)
    std = np.column_stack([_standardize(x[:, j]) for j in range(p)])
    std = np.where(np.isnan(std), 0.0, std)
    for j in range(p):
        others = [i for i in range(p) if i != j]
        if not others: continue
        preds = rng.choice(others, size=min(k_pred, len(others)), replace=False)
        w = rng.normal(0, 1, size=preds.size)
        scores = std[:, preds] @ w
        b = _calibrate_intercept(scores, missing_rate, eligible[:, j])
        probs = 1 / (1 + np.exp(-(scores + b)))
        mask[:, j] = (rng.random(n) < probs) & eligible[:, j]
    return mask

def _mechanism_block(x, eligible, missing_rate, rng, row_frac: Optional[float] = None, col_frac: Optional[float] = None):
    n, p = x.shape
    if row_frac is None or col_frac is None:
        f = np.sqrt(missing_rate); row_frac = f; col_frac = f
    n_rows = max(0, min(n, int(round(row_frac * n))))
    n_cols = max(0, min(p, int(round(col_frac * p))))
    rows = rng.choice(n, size=n_rows, replace=False) if n_rows > 0 else np.array([], dtype=int)
    cols = rng.choice(p, size=n_cols, replace=False) if n_cols > 0 else np.array([], dtype=int)
    mask = np.zeros((n, p), dtype=bool)
    if rows.size and cols.size: mask[np.ix_(rows, cols)] = True
    mask &= eligible
    return _top_up_to_rate(mask, eligible, missing_rate, rng)

def _mechanism_monotone(x, eligible, missing_rate, rng):
    n, p = x.shape
    mask = np.zeros((n, p), dtype=bool)
    miss_counts = rng.binomial(p, missing_rate, size=n)
    for i, k in enumerate(miss_counts):
        if k > 0: mask[i, p-k:p] = True
    mask &= eligible
    return _top_up_to_rate(mask, eligible, missing_rate, rng)

def _mask_stratified(x: np.ndarray, eligible: np.ndarray, var_types, missing_rate, rng, min_per_class: int = 1):
    n, p = x.shape
    mask = np.zeros((n, p), dtype=bool)
    for j, t in enumerate(var_types or []):
        col_elig = np.flatnonzero(eligible[:, j])
        if not col_elig.size: continue
        k = int(round(missing_rate * col_elig.size))
        if k <= 0: continue
        if t in {"nominal", "binary", "ordinal"}:
            vals = x[col_elig, j]
            classes = np.unique(vals)
            chosen = []
            for c in classes:
                idx = col_elig[vals == c]
                rng.shuffle(idx); chosen.extend(list(idx[:min_per_class]))
            chosen = list(dict.fromkeys(chosen))
            remain = [i for i in col_elig if i not in chosen]
            rng.shuffle(remain)
            chosen = np.array((chosen + remain)[:k], dtype=int)
        else:
            chosen = rng.choice(col_elig, size=k, replace=False)
        mask[chosen, j] = True
    return mask

def create_missing_pattern(original_data, missing_rate: float = 0.2, mechanism: str = "mcar",
                           random_state: Optional[int] = None,
                           var_types: Optional[List[str]] = None,
                           stratify_categorical: bool = True,
                           min_per_class: int = 1, **kwargs):
    x, meta = _to_numpy_dfaware(original_data)
    _validate_inputs_missing(x, missing_rate, mechanism)
    rng = np.random.default_rng(random_state)
    eligible = _available_mask(x)
    if missing_rate == 0.0:
        return _from_numpy_dfaware(x.copy(), meta), np.zeros_like(x, dtype=bool)
    if mechanism == "mcar" and stratify_categorical and var_types is not None:
        mask = _mask_stratified(x, eligible, var_types, missing_rate, rng, min_per_class)
    else:
        mask = {
            "mcar": lambda: _mechanism_mcar(x, eligible, missing_rate, rng),
            "mar": lambda: _mechanism_mar(x, eligible, missing_rate, rng, **{k: kwargs[k] for k in ["k_pred"] if k in kwargs}),
            "mnar": lambda: _mechanism_mnar(x, eligible, missing_rate, rng),
            "block": lambda: _mechanism_block(x, eligible, missing_rate, rng, **{k: kwargs[k] for k in ["row_frac","col_frac"] if k in kwargs}),
            "monotone": lambda: _mechanism_monotone(x, eligible, missing_rate, rng),
        }[mechanism]()
    x_missing = x.copy().astype(float); x_missing[mask] = np.nan
    created = int(mask.sum()); total_eligible = int(eligible.sum())
    logger.info("Mechanism=%s rate=%.3f → masked %d/%d (%.2f%%)", mechanism, missing_rate, created, total_eligible, 100*created/max(1,total_eligible))
    return _from_numpy_dfaware(x_missing, meta), mask

def _to_numpy_array(x) -> np.ndarray:
    if isinstance(x, pd.DataFrame): return x.values
    x = np.asarray(x)
    return x.reshape(-1, 1) if x.ndim == 1 else x

def _validate_inputs_eval(orig: np.ndarray, imp: np.ndarray, mask: np.ndarray, var_types: List[str]) -> None:
    if orig.shape != imp.shape or orig.shape != mask.shape:
        raise ValueError("original, imputed, and missing_mask must have identical shapes.")
    if len(var_types) != orig.shape[1]:
        raise ValueError("var_types length must equal number of columns.")
    if mask.dtype != bool:
        raise ValueError("missing_mask must be boolean.")
    if np.any(mask & pd.isna(orig)):
        raise ValueError("missing_mask overlaps with missing values in original data.")
    if mask.sum() == 0:
        raise ValueError("missing_mask has no True entries; nothing to evaluate.")

def _masked_values(orig: np.ndarray, imp: np.ndarray, mask: np.ndarray, j: int):
    m = mask[:, j]
    return orig[m, j], imp[m, j]

def _safe_mean(values: List[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None

def _tv_distance(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if y_true.size == 0: return None
    cats = np.unique(np.concatenate([np.unique(y_true), np.unique(y_pred)]))
    vals_t, counts_t = np.unique(y_true, return_counts=True)
    vals_p, counts_p = np.unique(y_pred, return_counts=True)
    pt = pd.Series(counts_t / counts_t.sum(), index=vals_t).reindex(cats, fill_value=0.0).values
    pp = pd.Series(counts_p / counts_p.sum(), index=vals_p).reindex(cats, fill_value=0.0).values
    return 0.5 * float(np.abs(pt - pp).sum())

def _gower_cellwise_mean(orig: np.ndarray, imp: np.ndarray, mask: np.ndarray, var_types: List[str]) -> float:
    dist = np.zeros_like(orig, dtype=float)
    for j, t in enumerate(var_types):
        o, i = orig[:, j], imp[:, j]
        if t in ("numeric", "ordinal"):
            finite = ~pd.isna(o)
            rng = (np.nanmax(o[finite]) - np.nanmin(o[finite])) if finite.any() else 0.0
            d = np.abs(i - o) / rng if rng > 0 else (i != o).astype(float)
        else:
            d = (i != o).astype(float)
        dist[:, j] = d
    vals = dist[mask]
    return float(vals.mean()) if vals.size else np.nan

def _compute_cellwise_metrics(orig: np.ndarray, imp: np.ndarray, 
                                    mask: np.ndarray, var_types: List[str]) -> Dict[str, Optional[float]]:
    """
    Compute cellwise metrics with proper handling of single-class predictions.
    """
    rmse_list, mae_list, acc_list, f1_list, mcc_list, kappa_list = [], [], [], [], [], []
    
    for j, t in enumerate(var_types):
        y_true, y_pred = _masked_values(orig, imp, mask, j)
        
        if t == "numeric":
            if y_true.size:
                rmse_list.append(float(np.sqrt(mean_squared_error(
                    y_true.astype(float), y_pred.astype(float)))))
                mae_list.append(float(mean_absolute_error(
                    y_true.astype(float), y_pred.astype(float))))
        else:
            if y_true.size:
                all_classes = np.unique(orig[~np.isnan(orig[:, j]), j])
                acc_list.append(float(accuracy_score(y_true, y_pred)))
                try:
                    f1 = f1_score(y_true, y_pred, 
                                 labels=all_classes,
                                 average="macro", 
                                 zero_division=0)
                    f1_list.append(float(f1))
                except:
                    f1_list.append(0.0)
                
                if len(np.unique(y_true)) > 1 or len(np.unique(y_pred)) > 1:
                    mcc_list.append(float(matthews_corrcoef(y_true, y_pred)))
                else:
                    mcc_list.append(1.0 if np.all(y_true == y_pred) else 0.0)
                
                if t == "ordinal":
                    try:
                        kappa = cohen_kappa_score(y_true, y_pred, 
                                                 weights="quadratic",
                                                 labels=all_classes)
                        kappa_list.append(float(kappa))
                    except:
                        kappa_list.append(0.0)
    
    return {
        "rmse": _safe_mean(rmse_list), 
        "mae": _safe_mean(mae_list), 
        "accuracy": _safe_mean(acc_list),
        "f1_macro": _safe_mean(f1_list), 
        "mcc": _safe_mean(mcc_list), 
        "cohen_kappa": _safe_mean(kappa_list)
    }

def _compute_distribution_metrics(orig: np.ndarray, imp: np.ndarray, mask: np.ndarray, var_types: List[str]) -> Dict[str, Optional[float]]:
    ks_list, wd_list, tv_list = [], [], []
    for j, t in enumerate(var_types):
        y_true, y_pred = _masked_values(orig, imp, mask, j)
        if t in ("numeric", "ordinal"):
            if y_true.size >= 2 and y_pred.size >= 2:
                ks_list.append(float(ks_2samp(y_true.astype(float), y_pred.astype(float)).statistic))
                wd_list.append(float(wasserstein_distance(y_true.astype(float), y_pred.astype(float))))
        if t in ("ordinal", "nominal", "binary"):
            tv_list.append(_tv_distance(y_true, y_pred))
    return {"ks_stat": _safe_mean(ks_list), "wasserstein": _safe_mean(wd_list), "tv_distance": _safe_mean(tv_list)}

def evaluate_imputation_data(original_data, imputed_data, missing_mask: np.ndarray, var_types: List[str]) -> Dict[str, Optional[float]]:
    orig, imp = _to_numpy_array(original_data), _to_numpy_array(imputed_data)
    mask = np.asarray(missing_mask, dtype=bool)
    _validate_inputs_eval(orig, imp, mask, var_types)
    logger.info("Evaluating imputation on shape %s with %d masked cells.", orig.shape, int(mask.sum()))
    cell = _compute_cellwise_metrics(orig, imp, mask, var_types)
    dist = _compute_distribution_metrics(orig, imp, mask, var_types)
    gower = {"gower_mean": _gower_cellwise_mean(orig, imp, mask, var_types)}
    out = {**cell, **dist, **gower}
    logger.info("Finished evaluation. Metrics computed: %s", list(out.keys()))
    return out

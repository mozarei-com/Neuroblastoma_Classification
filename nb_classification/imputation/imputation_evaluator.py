# imputation_evaluator.py
from __future__ import annotations
import logging
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd

ArrayLike = Union[np.ndarray, pd.DataFrame]

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ---------- utilities ----------

def _as_array_and_names(x: ArrayLike) -> Tuple[np.ndarray, List[str]]:
    """Return 2D numpy array and column names (or indices)."""
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(), list(map(str, x.columns))
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("Input must be 2D.")
    return x, [str(i) for i in range(x.shape[1])]


def _normalize_var_types(var_types: Union[Dict[str, str], Sequence[str]],
                         col_names: List[str]) -> List[str]:
    """Map var_types to a list aligned with columns."""
    if isinstance(var_types, dict):
        types = [var_types.get(c) for c in col_names]
    else:
        types = list(var_types)
        if len(types) != len(col_names):
            raise ValueError("var_types length must match number of columns.")
    valid = {"numeric", "nominal", "ordinal", "binary"}
    for i, t in enumerate(types):
        if t not in valid:
            raise ValueError(f"Invalid var_type for column {col_names[i]}: {t}")
    return types


def _resolve_mask(mask: Optional[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    """Boolean mask of cells to evaluate (True = evaluate)."""
    if mask is None:
        return np.ones(shape, dtype=bool)
    m = np.asarray(mask, dtype=bool)
    if m.shape != shape:
        raise ValueError(f"mask shape {m.shape} must match data shape {shape}.")
    return m


def _safe_mean(vals: List[float]) -> float:
    """Mean or np.nan if empty."""
    return float(np.mean(vals)) if vals else float("nan")


def _iter_cols_by_type(types: List[str],
                       include: Iterable[str]) -> List[int]:
    return [i for i, t in enumerate(types) if t in include]


# ---------- numeric metrics ----------

def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error for a 1D numeric column."""
    err = y_pred - y_true
    return float(np.sqrt(np.mean(err * err))) if err.size else float("nan")


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error for a 1D numeric column."""
    return float(np.mean(np.abs(y_pred - y_true))) if y_true.size else float("nan")


# ---------- classification helpers ----------

def _labels_union(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Stable union of labels present in either vector."""
    return np.unique(np.concatenate((np.unique(y_true), np.unique(y_pred))))  # sorted


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compact confusion matrix for integer labels (k x k)."""
    k = labels.size
    # map labels to 0..k-1
    lut = {int(lbl): idx for idx, lbl in enumerate(labels)}
    t = np.vectorize(lambda v: lut[int(v)])(y_true)
    p = np.vectorize(lambda v: lut[int(v)])(y_pred)
    cm = np.zeros((k, k), dtype=np.int64)
    # bincount trick for speed
    cm += np.bincount(k * t + p, minlength=k * k).reshape(k, k)
    return cm


def _accuracy_from_cm(cm: np.ndarray) -> float:
    n = cm.sum()
    return float(np.trace(cm) / n) if n else float("nan")


def _macro_f1_from_cm(cm: np.ndarray) -> float:
    """Macro-F1 from confusion matrix."""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    # per-class F1
    denom = (2 * tp + fp + fn)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom != 0)
    return float(np.mean(f1)) if f1.size else float("nan")


def _cohen_kappa_from_cm(cm: np.ndarray) -> float:
    """Unweighted Cohen's kappa from confusion matrix."""
    n = cm.sum()
    if n == 0:
        return float("nan")
    po = np.trace(cm) / n
    pe = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / (n * n)
    denom = (1 - pe)
    return float((po - pe) / denom) if denom != 0 else float("nan")


def _binary_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Matthews Corr. Coef. (binary). Labels must be 0/1 but function is tolerant."""
    y_true = (y_true != 0).astype(int)
    y_pred = (y_pred != 0).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    num = tp * tn - fp * fn
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float(num / den) if den else float("nan")


# ---------- public API ----------

def evaluate_imputation(
    original: ArrayLike,
    imputed: ArrayLike,
    var_types: Union[Dict[str, str], Sequence[str]],
    mask: Optional[np.ndarray] = None,
    log_details: bool = True,
) -> Dict[str, float]:
    """
    Evaluate imputed_data vs original over masked cells.

    Parameters
    ----------
    original, imputed : array-like (n_rows, n_cols) or DataFrame
    var_types : list aligned with columns or dict {col_name: type}
      types in {"numeric", "nominal", "ordinal", "binary"}
    mask : optional boolean array (same shape). True = evaluate cell.
    Returns dict with averaged metrics across applicable columns.
    """
    X_true, cols = _as_array_and_names(original)
    X_pred, _ = _as_array_and_names(imputed)
    if X_true.shape != X_pred.shape:
        raise ValueError("original and imputed shapes must match.")
    m = _resolve_mask(mask, X_true.shape)
    types = _normalize_var_types(var_types, cols)

    # Per-type column indices
    num_idx = _iter_cols_by_type(types, {"numeric"})
    cat_idx = _iter_cols_by_type(types, {"nominal", "ordinal", "binary"})
    bin_idx = _iter_cols_by_type(types, {"binary"})

    rmse_vals, mae_vals = [], []
    acc_vals, f1_vals, kappa_vals, mcc_vals, hamming_counts = [], [], [], [], []

    # Numeric metrics
    for j in num_idx:
        idx = m[:, j]
        y_t, y_p = X_true[idx, j].astype(float), X_pred[idx, j].astype(float)
        if y_t.size == 0:
            continue
        rmse_vals.append(_rmse(y_t, y_p))
        mae_vals.append(_mae(y_t, y_p))
        if log_details:
            logger.info(f"[numeric] col={cols[j]} rmse={rmse_vals[-1]:.4f} mae={mae_vals[-1]:.4f}")

    # Categorical-like metrics (nominal/ordinal/binary)
    for j in cat_idx:
        idx = m[:, j]
        y_t, y_p = X_true[idx, j].astype(int), X_pred[idx, j].astype(int)
        if y_t.size == 0:
            continue
        labels = _labels_union(y_t, y_p)
        cm = _confusion_matrix(y_t, y_p, labels)
        acc_vals.append(_accuracy_from_cm(cm))
        f1_vals.append(_macro_f1_from_cm(cm))
        kappa_vals.append(_cohen_kappa_from_cm(cm))
        # Hamming at column-level = 1 - accuracy (same support)
        hamming_counts.append(1.0 - _accuracy_from_cm(cm))
        if log_details:
            logger.info(f"[categorical] col={cols[j]} acc={acc_vals[-1]:.4f} f1={f1_vals[-1]:.4f} κ={kappa_vals[-1]:.4f}")

    # Binary-only MCC
    for j in bin_idx:
        idx = m[:, j]
        y_t, y_p = X_true[idx, j].astype(int), X_pred[idx, j].astype(int)
        if y_t.size == 0:
            continue
        mcc_vals.append(_binary_mcc(y_t, y_p))
        if log_details:
            logger.info(f"[binary] col={cols[j]} mcc={mcc_vals[-1]:.4f}")

    results = {
        "rmse": _safe_mean(rmse_vals),
        "mae": _safe_mean(mae_vals),
        "accuracy": _safe_mean(acc_vals),
        "f1_macro": _safe_mean(f1_vals),
        "cohen_kappa": _safe_mean(kappa_vals),
        "mcc_binary": _safe_mean(mcc_vals),
        "hamming_loss": _safe_mean(hamming_counts),  # averaged across categorical columns
    }
    return results

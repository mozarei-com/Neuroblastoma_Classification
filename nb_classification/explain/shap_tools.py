from __future__ import annotations
import os
import numpy as np
import pandas as pd
import shap
import matplotlib
import matplotlib.pyplot as plt


from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from nb_classification.settings.settings import DataDirs, RANDOM_STATE

os.environ.setdefault("MPLBACKEND", "Agg")

try:
    matplotlib.use("Agg", force=True)
except Exception:
    pass

from pathlib import Path

plt.ioff()  # never open GUI figures

# Compatibility for older SHAP paths on newer NumPy
if not hasattr(np, "bool"):  # pragma: no cover
    np.bool = np.bool_
if not hasattr(np, "float"):  # pragma: no cover
    np.float = float


def _ensure_dir(p: Path) -> Path:
    """Create directory if missing and return the path."""
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_tree(model) -> bool:
    """Return True for tree-based estimators supported by TreeExplainer."""
    trees = (
        DecisionTreeClassifier,
        RandomForestClassifier,
        GradientBoostingClassifier,
        XGBClassifier,
        LGBMClassifier,
        CatBoostClassifier,
    )
    return isinstance(model, trees)


def _safe_feature_names_from_encoder(encoder, X) -> list[str]:
    """
    Best-effort to extract output feature names from the encoder.
    Falls back to generic names matched to the transformed shape.
    """
    try:
        names = list(encoder.get_feature_names_out(getattr(X, "columns", None)))
        if names:
            return names
    except Exception:
        pass
    X_enc = encoder.transform(X)
    n = np.asarray(X_enc).shape[1]
    return [f"f{i}" for i in range(n)]


def _extract(pipe):
    """
    Pull classifier, selector, and encoder from a fitted pipeline.
    Works when `pipe` is a Pipeline or already an estimator.
    """
    if hasattr(pipe, "named_steps"):
        encoder = pipe.named_steps.get("onehot_transformer", None)
        selector = pipe.named_steps.get("feature_selection", None)
        clf = pipe.named_steps.get("classifier", pipe)
        return clf, selector, encoder
    return pipe, None, None


def _encode(X: pd.DataFrame, encoder):
    """Apply encoder step (or passthrough) and return (X_enc, names)."""
    if encoder is None or encoder == "passthrough":
        X_enc = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        names = list(getattr(X_enc, "columns", [f"f{i}" for i in range(X_enc.shape[1])]))
        return X_enc, names
    Xr = encoder.transform(X)
    names = _safe_feature_names_from_encoder(encoder, X)
    return pd.DataFrame(np.asarray(Xr), columns=names, index=getattr(X, "index", None)), names


def _apply_selector(X: pd.DataFrame, names: list[str], selector):
    """
    Apply selector (if any) and return (X_sel, sel_names).

    Important: call selector.transform() with a NumPy array to avoid the
    scikit-learn warning "X has feature names, but SelectFromModel was fitted
    without feature names". Then restore a DataFrame with selected names.
    """
    if selector is None or selector == "passthrough":
        return X, names

    sel_names = None
    try:
        mask = selector.get_support()
        if mask is not None and len(mask) == len(names):
            sel_names = list(np.array(names)[mask])
    except Exception:
        pass

    Xs_arr = selector.transform(np.asarray(X))
    if sel_names is None:
        n_sel = np.asarray(Xs_arr).shape[1]
        try:
            mask = selector.get_support()
            sel_names = list(np.array(names)[np.flatnonzero(mask)])
            if len(sel_names) != n_sel:
                raise ValueError
        except Exception:
            sel_names = [f"f{i}" for i in range(n_sel)]

    return pd.DataFrame(np.asarray(Xs_arr), columns=sel_names, index=X.index), sel_names


def _select_X(X: pd.DataFrame, selector, encoder):
    """Encode first, then select features. Returns (DataFrame, names)."""
    X_enc, names = _encode(X, encoder)
    return _apply_selector(X_enc, names, selector)


def _background(X: pd.DataFrame, m: int = 200, seed: int = RANDOM_STATE):
    """
    Build a compact *array/DataFrame* background set for SHAP.
    Ensures we never return a legacy DenseData object (which is not callable
    in new SHAP explainers), avoiding the 'DenseData object is not callable' crash.
    """
    n = min(m, len(X))
    try:
        distinct = int(pd.DataFrame(X).drop_duplicates().shape[0])
        n_clusters = max(1, min(n, distinct))
        if n_clusters > 1:
            bg = shap.kmeans(X, n_clusters)
            data = getattr(bg, "data", bg)  # unwrap DenseData if present
        else:
            raise ValueError("too few distinct rows")
    except Exception:
        rs = np.random.RandomState(seed)
        idx = rs.choice(len(X), min(n, len(X)), replace=False)
        data = X.iloc[idx] if isinstance(X, pd.DataFrame) else np.asarray(X)[idx]
    arr = np.asarray(data)
    cols = list(getattr(X, "columns", [f"f{i}" for i in range(arr.shape[1])]))
    return pd.DataFrame(arr, columns=cols)


def _explainer(model, bg):
    """
    Choose the right SHAP explainer and always pass a *masker* (Independent)
    for non-tree models to be compatible with recent SHAP versions.
    """
    if _is_tree(model):
        return shap.TreeExplainer(model)
    if isinstance(model, LogisticRegression):
        try:
            return shap.LinearExplainer(model, np.asarray(bg))
        except Exception:
            pass
    masker = shap.maskers.Independent(np.asarray(bg))
    return shap.Explainer(lambda D: model.predict_proba(D), masker)


def _shap_call(explainer, X):
    """Call the explainer and gracefully handle different return types."""
    try:
        return explainer.shap_values(X)
    except Exception:
        return explainer(X)


def _minority_class_index(model, y) -> int:
    """Return index of the least frequent class in model.classes_ (fallback to y)."""
    classes = list(getattr(model, "classes_", sorted(pd.unique(y))))
    vc = pd.Series(y).value_counts().reindex(classes, fill_value=0).values
    return int(np.argmin(vc))


def _slice_to_2d(arr: np.ndarray, pos: int, n_samples: int, n_features: int) -> np.ndarray:
    """
    Reduce a 3D array to (n_samples, n_features) by selecting class `pos`.
    Handles common layouts produced by SHAP:
      - (n_samples, n_features, n_classes)
      - (n_samples, n_classes, n_features)
      - (n_classes, n_samples, n_features)
    Falls back to selecting the last axis if unknown.
    """
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        return arr.reshape(n_samples, n_features)

    if arr.shape[0] == n_samples and arr.shape[1] == n_features:
        return arr[:, :, pos]
    if arr.shape[0] == n_samples and arr.shape[2] == n_features:
        return arr[:, pos, :]
    if arr.shape[1] == n_samples and arr.shape[2] == n_features:
        return arr[pos, :, :]
    # Fallback: pick along the last axis
    return arr[..., min(pos, arr.shape[-1] - 1)]


def _to_2d_shap(sv, model, y, X_shape: tuple[int, int]):
    """
    Convert SHAP output to a (n_samples, n_features) array for a single class.
    For multiclass outputs we pick the minority class for stability/consistency.
    """
    n_samples, n_features = X_shape
    pos_idx = _minority_class_index(model, y)

    # List per class (TreeExplainer often returns this)
    if isinstance(sv, list):
        pos_idx = min(pos_idx, len(sv) - 1)
        return np.asarray(sv[pos_idx])

    # Explanation object
    if hasattr(sv, "values"):
        vals = np.asarray(sv.values)
        return _slice_to_2d(vals, pos_idx, n_samples, n_features)

    # Raw ndarray
    arr = np.asarray(sv)
    return _slice_to_2d(arr, pos_idx, n_samples, n_features)


def _save_shap_outputs(path: Path, sv2d, names):
    """Persist per-feature mean |SHAP| as CSV."""
    imp = pd.Series(np.abs(sv2d).mean(0), index=names).sort_values(ascending=False)
    imp.to_csv(path.with_suffix(".csv"))


def _plot_bar(sv2d, names, out_png: Path, top: int = 20) -> pd.Series:
    """Horizontal bar chart of mean |SHAP| (top features)."""
    imp = pd.Series(np.abs(sv2d).mean(0), index=names).sort_values().tail(top)
    ax = imp.plot(kind="barh")
    ax.set_title("Mean |SHAP|")
    ax.figure.tight_layout()
    ax.figure.savefig(out_png)
    plt.close(ax.figure)
    return imp


def _plot_beeswarm(sv2d, X, out_png: Path, top: int = 20):
    """Beeswarm SHAP summary plot (top features only)."""
    shap.summary_plot(sv2d, X, show=False, max_display=top)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def _plot_dependence(sv2d, X, top_names, out_dir: Path, max_plots: int = 3):
    """A few dependence plots for the top features (best-effort; skip on error)."""
    for f in list(top_names)[-max_plots:]:
        try:
            idx = X.columns.get_loc(f)
        except Exception:
            idx = list(X.columns).index(f) if f in list(X.columns) else -1
        if idx < 0:
            continue
        try:
            shap.dependence_plot(idx, sv2d, X, show=False)
            plt.tight_layout()
            plt.savefig(out_dir / f"dependence_{f}.png")
            plt.close()
        except Exception:
            continue


def _explain_simple(model, Xs, y, out_dir: Path, prefix: str, top: int, bg_size: int) -> pd.Series:
    """Explain a single estimator and save plots/artifacts."""
    _ensure_dir(out_dir)
    explainer = _explainer(model, _background(Xs, bg_size))
    sv = _shap_call(explainer, Xs)
    sv2d = _to_2d_shap(sv, model, y, (Xs.shape[0], Xs.shape[1]))
    _save_shap_outputs(out_dir / f"{prefix}_shap_values", sv2d, list(Xs.columns))
    imp = _plot_bar(sv2d, list(Xs.columns), out_dir / f"{prefix}_bar.png", top)
    _plot_beeswarm(sv2d, Xs, out_dir / f"{prefix}_beeswarm.png", top)
    _plot_dependence(sv2d, Xs, imp.index, out_dir)
    return imp


def _handle_ensemble(clf, Xs, y, out_dir: Path, top_k: int, max_bg: int):
    """Explain base estimators of an ensemble and save aggregated importances.
    Works for sklearn where `estimators_` is a list of estimators (not tuples),
    and also supports `named_estimators_`."""
    ests = []
    if hasattr(clf, "estimators_"):
        base = getattr(clf, "estimators_", [])
        ests = [e for e in base] if (not base or not isinstance(base[0], tuple)) else [e for _, e in base]
    elif hasattr(clf, "named_estimators_"):
        ests = list(getattr(clf, "named_estimators_").values())

    imps = []
    for i, est in enumerate(ests):
        imp = _explain_simple(est, Xs, y,
                              out_dir / f"base_{i}_{est.__class__.__name__}",
                              "base", top_k, max_bg)
        imps.append(imp)
    if imps:
        (pd.concat(imps, axis=1)
           .mean(1)
           .sort_values(ascending=False)
           .to_csv(out_dir / "aggregated_importance.csv"))


def _out_base(meta: dict) -> Path:
    """Build output base directory for artifacts from metadata."""
    part = f"{meta['model']}_{meta['imputation']}_{meta['balancing']}_{meta['feature_selection']}"
    return Path(DataDirs.BASE) / "shap" / meta["target"] / part


def explain_pipeline(pipe, data_dict: dict, meta: dict, top_k: int = 20, max_bg: int = 200):
    """Best-effort SHAP for a fitted pipeline. Never breaks the workflow."""
    try:
        clf, selector, encoder = _extract(pipe); base = _out_base(meta)
        for set_name, sets in data_dict.items():
            try:
                X, y = sets.values()
                Xs, _ = _select_X(X, selector=selector, encoder=encoder)
                out = _ensure_dir(base / set_name)
                if isinstance(clf, (VotingClassifier, StackingClassifier)):
                    _handle_ensemble(clf, Xs, y, out, top_k, max_bg)
                else:
                    _explain_simple(clf, Xs, y, out, "model", top_k, max_bg)
            except Exception as e:
                (base / "shap_errors.txt").parent.mkdir(parents=True, exist_ok=True)
                with open(base / "shap_errors.txt", "a", encoding="utf-8") as fh:
                    fh.write(f"[{set_name}] {type(e).__name__}: {e}\n")
    except Exception as e:
        try:
            p = _out_base(meta); p.parent.mkdir(parents=True, exist_ok=True)
            with open(p / "shap_errors.txt", "a", encoding="utf-8") as fh:
                fh.write(f"[fatal] {type(e).__name__}: {e}\n")
        except Exception:
            pass


from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from nb_classification.explain.shap_tools import BASE_DATA_DIR, RANDOM_STATE


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


def _is_tree(model) -> bool:
    trees = (DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier,
             XGBClassifier, LGBMClassifier, CatBoostClassifier)
    return isinstance(model, trees)


def _extract(pipe):
    if hasattr(pipe, "named_steps"):
        selector = pipe.named_steps.get("feature_selection", None)
        clf = pipe.named_steps.get("classifier", pipe)
        return clf, selector
    return pipe, None


def _select_X(X: pd.DataFrame, selector):
    if selector is None or selector == 'passthrough':
        cols = list(getattr(X, "columns", [f"f{i}" for i in range(X.shape[1])]))
        return (X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=cols)), cols
    try:
        mask = selector.get_support()
        names = np.array(X.columns)[mask]
        Xs = selector.transform(X)
        return pd.DataFrame(Xs, columns=names, index=getattr(X, "index", None)), list(names)
    except Exception:
        Xs = selector.transform(X)
        names = getattr(selector, "feature_names_in_", None) or [f"f{i}" for i in range(np.asarray(Xs).shape[1])]
        return pd.DataFrame(Xs, columns=names, index=getattr(X, "index", None)), list(names)


def _background(X: pd.DataFrame, m: int = 200, seed: int = RANDOM_STATE):
    n = min(m, len(X))
    try:
        return shap.kmeans(X, n)
    except Exception:
        rs = np.random.RandomState(seed)
        idx = rs.choice(len(X), n, replace=False)
        return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]


def _explainer(model, bg):
    if _is_tree(model):
        return shap.TreeExplainer(model)
    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, bg)
    return shap.Explainer(lambda D: model.predict_proba(D), bg)


def _shap_call(explainer, X):
    try:
        return explainer.shap_values(X)
    except Exception:
        return explainer(X)


def _to_2d_shap(sv, model, y):
    if isinstance(sv, list):
        classes = list(getattr(model, "classes_", sorted(pd.unique(y))))
        pos = 1 if 1 in classes else classes[np.argmax(pd.Series(y).value_counts().reindex(classes, fill_value=0).values)]
        return np.asarray(sv[classes.index(pos)])
    if hasattr(sv, "values"):
        vals = np.asarray(sv.values)
        return vals if vals.ndim == 2 else vals[:, :, 0]
    return np.asarray(sv)


def _save_shap_outputs(path: Path, sv2d, names, X):
    # np.savez_compressed(path.with_suffix(".npz"),
    #                     shap_values=sv2d,
    #                     feature_names=np.array(names),
    #                     X=np.asarray(X))
    pd.Series(np.abs(sv2d).mean(0), index=names).sort_values(ascending=False) \
        .to_csv(path.with_suffix(".csv"))


def _plot_bar(sv2d, names, out_png: Path, top: int = 20):
    imp = pd.Series(np.abs(sv2d).mean(0), index=names).sort_values().tail(top)
    ax = imp.plot(kind="barh"); ax.set_title("Mean |SHAP|")
    ax.figure.tight_layout(); ax.figure.savefig(out_png); plt.close(ax.figure)
    return imp


def _plot_beeswarm(sv2d, X, out_png: Path, top: int = 20):
    shap.summary_plot(sv2d, X, show=False, max_display=top)
    plt.tight_layout(); plt.savefig(out_png); plt.close()


def _plot_dependence(sv2d, X, top_names, out_dir: Path, max_plots: int = 3):
    for f in list(top_names)[-max_plots:]:
        shap.dependence_plot(f, sv2d, X, show=False)
        plt.tight_layout(); plt.savefig(out_dir / f"dependence_{f}.png"); plt.close()


def _explain_simple(model, Xs, y, out_dir: Path, prefix: str, top: int, bg_size: int):
    _ensure_dir(out_dir)
    explainer = _explainer(model, _background(Xs, bg_size))
    sv = _shap_call(explainer, Xs); sv2d = _to_2d_shap(sv, model, y)
    _save_shap_outputs(out_dir / f"{prefix}_shap_values", sv2d, list(Xs.columns), Xs.values)
    imp = _plot_bar(sv2d, list(Xs.columns), out_dir / f"{prefix}_bar.png", top)
    _plot_beeswarm(sv2d, Xs, out_dir / f"{prefix}_beeswarm.png", top)
    _plot_dependence(sv2d, Xs, imp.index, out_dir)
    return imp


def explain_pipeline(pipe, data_dict: dict, meta: dict, top_k: int = 20, max_bg: int = 200):
    clf, selector = _extract(pipe)
    base = Path(BASE_DATA_DIR) / "shap" / meta["target"] / \
           f"{meta['model']}_{meta['imputation']}_{meta['balancing']}_{meta['feature_selection']}"
    for set_name, sets in data_dict.items():
        X, y = sets.values()
        Xs, _ = _select_X(X, selector)
        out = _ensure_dir(base / set_name)
        if isinstance(clf, (VotingClassifier, StackingClassifier)):
            imps, ests = [], (clf.estimators_ if hasattr(clf, "estimators_") else [e for _, e in clf.named_estimators_.items()])
            for i, est in enumerate(ests):
                imps.append(_explain_simple(est, Xs, y, out / f"base_{i}_{est.__class__.__name__}", "base", top_k, max_bg))
            pd.concat(imps, axis=1).mean(1).sort_values().to_csv(out / "aggregated_importance.csv")
        else:
            _explain_simple(clf, Xs, y, out, "model", top_k, max_bg)

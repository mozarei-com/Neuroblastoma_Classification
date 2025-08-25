from __future__ import annotations
import logging
from typing import List, Optional, Union, Dict, Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import check_random_state

try:
    from statsmodels.miscmodels.ordinal_model import OrderedModel  # type: ignore
except Exception:  # pragma: no cover
    try:
        from statsmodels.discrete.discrete_model import OrderedModel  # type: ignore
    except Exception:  # pragma: no cover
        OrderedModel = None  # type: ignore


logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _is_missing(col: np.ndarray) -> np.ndarray:
    """Boolean mask of missing values (NaN)."""
    return np.isnan(col)


def _mode(arr: np.ndarray) -> Any:
    """Return the most frequent non-nan value of a 1D array."""
    vals, counts = np.unique(arr[~np.isnan(arr)], return_counts=True)
    return vals[np.argmax(counts)] if vals.size else np.nan


def _initial_fill(col: np.ndarray, method: str) -> float:
    """Initial value for missing entries based on method type."""
    if method in {"logreg", "polyreg", "polr"}:
        return float(_mode(col)) if not np.isnan(_mode(col)) else 0.0
    return float(np.nanmedian(col)) if np.any(~np.isnan(col)) else 0.0


def _other_columns(X: np.ndarray, j: int) -> np.ndarray:
    """Return X with column j removed."""
    return np.delete(X, j, axis=1)


def _sample_from_proba(proba: np.ndarray, classes: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Sample class labels row-wise from class probabilities."""
    cum = np.cumsum(proba, axis=1)
    r = rng.rand(proba.shape[0], 1)
    idx = (cum < r).sum(axis=1)
    return classes[idx]


class _POLR:
    """Simple wrapper for proportional odds model with a graceful fallback."""
    def __init__(self):
        self.model = None
        self.classes_ = None
        self._uses_sm = OrderedModel is not None

    def fit(self, X: np.ndarray, y: np.ndarray):
        y = y.astype(int)
        self.classes_ = np.unique(y)
        if self._uses_sm:
            self.model = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False)
        else:
            self.model = Ridge(alpha=1.0).fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._uses_sm:
            p = self.model.predict(X)
            return np.asarray(p)
        pred = self.model.predict(X)
        pred = np.clip(np.round(pred), self.classes_.min(), self.classes_.max())
        proba = np.zeros((pred.shape[0], self.classes_.size))
        for i, c in enumerate(self.classes_):
            proba[:, i] = (pred == c).astype(float)
        return proba


class MICEImputer(BaseEstimator, TransformerMixin):
    """MICE iterative imputer with per-column methods.

    Parameters
    ----------
    methods : List[str]
        Per-column imputation methods ("pmm", "rf", "logreg", "polyreg", "polr", "", None).
    max_iter : int
        Number of MICE iterations during fit.
    k_pmm : int
        Number of donors for predictive mean matching.
    random_state : int | None
        Seed for stochastic parts.
    verbose : int
        0 = silent, 1 = progress, 2 = detailed.
    """

    def __init__(
        self,
        methods: List[Optional[str]],
        max_iter: int = 10,
        k_pmm: int = 5,
        random_state: Optional[int] = None,
        verbose: int = 1,
    ):
        self.methods = [m or "" for m in methods]
        self.max_iter = int(max_iter)
        self.k_pmm = int(k_pmm)
        self.random_state = random_state
        self.verbose = int(verbose)

    # ======= Public API =======
    def fit(self, X: Union[np.ndarray, "pd.DataFrame"], y=None):  # type: ignore[name-defined]
        X_arr, cols = self._to_numpy(X)
        rng = check_random_state(self.random_state)
        X_work = self._init_complete(X_arr)
        miss_cols = [j for j in range(X_work.shape[1]) if np.any(_is_missing(X_arr[:, j])) and self.methods[j] != ""]
        for it in range(self.max_iter):
            if self.verbose:
                logger.info(f"MICE iter {it+1}/{self.max_iter}")
            for j in miss_cols:
                method = self.methods[j]
                self._impute_column_inplace(X_work, j, method, rng)
        self.X_completed_ = X_work
        self.columns_ = cols
        self.models_ = self._fit_final_models(X_work, rng)
        return self

    def transform(self, X: Union[np.ndarray, "pd.DataFrame" ]):  # type: ignore[name-defined]
        check_is_fitted(self, attributes=["models_", "columns_"])
        X_arr, cols = self._to_numpy(X)
        X_imputed = self._init_complete(X_arr)
        rng = check_random_state(self.random_state)
        for j, model in self.models_.items():
            mask = _is_missing(X_arr[:, j])
            if not np.any(mask):
                continue
            self._apply_model_impute(X_imputed, j, model, mask, rng)
        return self._restore_type(X, X_imputed, cols)

    def fit_transform(self, X: Union[np.ndarray, "pd.DataFrame"], y=None):  # type: ignore[name-defined]
        return self.fit(X, y).transform(X)

    # ======= Helpers: data handling =======
    def _to_numpy(self, X):
        import pandas as pd  # local import keeps dependency optional for users
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=float), list(X.columns)
        return np.asarray(X, dtype=float), [f"col_{i}" for i in range(np.asarray(X).shape[1])]

    def _restore_type(self, X_in, X_np: np.ndarray, cols: List[str]):
        try:
            import pandas as pd
            if hasattr(X_in, "__array_interface__") and not isinstance(X_in, pd.DataFrame):
                return X_np
            return pd.DataFrame(X_np, columns=cols)
        except Exception:
            return X_np

    def _init_complete(self, X: np.ndarray) -> np.ndarray:
        Xc = X.copy()
        for j, m in enumerate(self.methods):
            if m == "":
                continue
            mask = _is_missing(Xc[:, j])
            if np.any(mask):
                fill = _initial_fill(Xc[:, j], m)
                Xc[mask, j] = fill
        return Xc

    # ======= Core imputation steps (during fit) =======
    def _impute_column_inplace(self, X: np.ndarray, j: int, method: str, rng):
        mask_miss = _is_missing(X[:, j])
        if not np.any(mask_miss):
            return
        if method == "pmm":
            self._impute_pmm(X, j, rng)
        elif method == "rf":
            self._impute_rf(X, j, rng)
        elif method == "logreg":
            self._impute_logreg(X, j, rng)
        elif method == "polyreg":
            self._impute_polyreg(X, j, rng)
        elif method == "polr":
            self._impute_polr(X, j, rng)
        else:
            logger.warning(f"Unknown method '{method}' for column {j}; skipping.")

    # ======= Model fitting after convergence =======
    def _fit_final_models(self, X: np.ndarray, rng) -> Dict[int, Dict[str, Any]]:
        models = {}
        for j, method in enumerate(self.methods):
            if method == "":
                continue
            y = X[:, j]
            mask = ~np.isnan(y)
            Xtr = _other_columns(X, j)[mask]
            ytr = y[mask]
            if method == "pmm":
                reg = LinearRegression().fit(Xtr, ytr)
                yhat_obs = reg.predict(Xtr)
                models[j] = {"method": "pmm", "reg": reg, "y_obs": ytr, "yhat_obs": yhat_obs}
            elif method == "rf":
                models[j] = self._fit_rf_model(Xtr, ytr)
            elif method == "logreg":
                clf = LogisticRegression(max_iter=2000)  # leave multi_class default
                models[j] = {"method": "logreg", "clf": clf.fit(Xtr, ytr.astype(int))}

            elif method == "polyreg":
                clf = LogisticRegression(max_iter=2000)  # default handles multinomial automatically
                models[j] = {"method": "polyreg", "clf": clf.fit(Xtr, ytr.astype(int))}
            elif method == "polr":
                polr = _POLR().fit(Xtr, ytr.astype(int))
                models[j] = {"method": "polr", "clf": polr}
        return models

    # ======= Apply stored models during transform =======
    def _apply_model_impute(self, X: np.ndarray, j: int, model: Dict[str, Any], mask: np.ndarray, rng):
        Xmiss = _other_columns(X, j)[mask]

        if model["method"] == "pmm":
            yhat_mis = model["reg"].predict(Xmiss)
            donors = self._pmm_pick(yhat_mis, model["yhat_obs"], model["y_obs"], rng)
            X[mask, j] = donors
            return

        if model["method"] == "rf":
            est = model["est"]
            if hasattr(est, "predict_proba"):
                proba = est.predict_proba(Xmiss)
                y = _sample_from_proba(proba, est.classes_, rng)
            else:
                y = est.predict(Xmiss)
            X[mask, j] = y
            return

        if model["method"] in {"logreg", "polyreg"}:
            clf = model["clf"]
            proba = clf.predict_proba(Xmiss)
            y = _sample_from_proba(proba, clf.classes_, rng)
            X[mask, j] = y
            return

        if model["method"] == "polr":
            clf = model["clf"]
            proba = clf.predict_proba(Xmiss)
            classes = getattr(clf, "classes_", np.arange(proba.shape[1]))
            y = _sample_from_proba(proba, classes, rng)
            X[mask, j] = y
            return

    # ======= Per-method imputations (during fit iterations) =======
    def _impute_pmm(self, X: np.ndarray, j: int, rng):
        y = X[:, j]
        mask_obs = ~np.isnan(y)
        mask_miss = ~mask_obs
        if mask_obs.sum() == 0:
            X[mask_miss, j] = 0.0
            return
        Xtr = _other_columns(X, j)[mask_obs]
        reg = LinearRegression().fit(Xtr, y[mask_obs])
        yhat_obs = reg.predict(Xtr)
        yhat_mis = reg.predict(_other_columns(X, j)[mask_miss])
        X[mask_miss, j] = self._pmm_pick(yhat_mis, yhat_obs, y[mask_obs], rng)

    def _pmm_pick(self, yhat_mis, yhat_obs, y_obs, rng):
        donors = np.empty_like(yhat_mis)
        for i, yhat in enumerate(yhat_mis):
            d = np.abs(yhat_obs - yhat)
            k = min(self.k_pmm, d.size)
            idx = np.argpartition(d, k - 1)[:k]
            donors[i] = rng.choice(y_obs[idx])
        return donors

    def _fit_rf_model(self, Xtr: np.ndarray, ytr: np.ndarray) -> Dict[str, Any]:
        classes = np.unique(ytr[~np.isnan(ytr)])
        is_cat = ytr.dtype.kind in {"i", "u"} or (np.unique(ytr).size <= 20)
        if is_cat and classes.size <= 50:
            est = RandomForestClassifier(n_estimators=200, random_state=self.random_state)
        else:
            est = RandomForestRegressor(n_estimators=200, random_state=self.random_state)
        est.fit(Xtr, ytr.astype(int) if hasattr(est, "classes_") else ytr)
        return {"method": "rf", "est": est}

    def _impute_rf(self, X: np.ndarray, j: int, rng):
        y = X[:, j]
        mask_obs = ~np.isnan(y)
        mask_miss = ~mask_obs
        if mask_obs.sum() == 0:
            X[mask_miss, j] = _initial_fill(y, "rf")
            return
        model = self._fit_rf_model(_other_columns(X, j)[mask_obs], y[mask_obs])
        est = model["est"]
        Xte = _other_columns(X, j)[mask_miss]
        if hasattr(est, "predict_proba"):
            proba = est.predict_proba(Xte)
            X[mask_miss, j] = _sample_from_proba(proba, est.classes_, rng)
        else:
            X[mask_miss, j] = est.predict(Xte)

    def _impute_logreg(self, X: np.ndarray, j: int, rng):
        y = X[:, j]
        mask_obs = ~np.isnan(y)
        mask_miss = ~mask_obs
        if mask_obs.sum() == 0:
            X[mask_miss, j] = _initial_fill(y, "logreg")
            return
        Xtr = _other_columns(X, j)[mask_obs]
        clf = LogisticRegression(max_iter=2000).fit(Xtr, y[mask_obs].astype(int))
        proba = clf.predict_proba(_other_columns(X, j)[mask_miss])
        X[mask_miss, j] = _sample_from_proba(proba, clf.classes_, rng)

    def _impute_polyreg(self, X: np.ndarray, j: int, rng):
        y = X[:, j]
        mask_obs = ~np.isnan(y)
        mask_miss = ~mask_obs
        if mask_obs.sum() == 0:
            X[mask_miss, j] = _initial_fill(y, "polyreg")
            return
        Xtr = _other_columns(X, j)[mask_obs]
        clf = LogisticRegression(max_iter=2000).fit(Xtr, y[mask_obs].astype(int))
        clf.fit(Xtr, y[mask_obs].astype(int))
        proba = clf.predict_proba(_other_columns(X, j)[mask_miss])
        X[mask_miss, j] = _sample_from_proba(proba, clf.classes_, rng)

    def _impute_polr(self, X: np.ndarray, j: int, rng):
        y = X[:, j]
        mask_obs = ~np.isnan(y)
        mask_miss = ~mask_obs
        if mask_obs.sum() == 0:
            X[mask_miss, j] = _initial_fill(y, "polr")
            return
        Xtr = _other_columns(X, j)[mask_obs]
        polr = _POLR().fit(Xtr, y[mask_obs].astype(int))
        proba = polr.predict_proba(_other_columns(X, j)[mask_miss])
        classes = polr.classes_ if hasattr(polr, "classes_") else np.arange(proba.shape[1])
        X[mask_miss, j] = _sample_from_proba(proba, classes, rng)

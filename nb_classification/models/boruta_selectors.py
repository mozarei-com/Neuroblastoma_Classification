import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from boruta import BorutaPy

from nb_classification.models.classification_models import Models, get_base_model

class _BorutaBase(BaseEstimator, TransformerMixin):
    """
    Boruta feature selector base.
    Subclasses must implement `_make_estimator()` returning an estimator
    exposing `feature_importances_`.
    """

    def __init__(self,
                 n_estimators='auto',
                 max_iter=100,
                 perc=100,
                 two_step=True,
                 multiclass=False,
                 random_state=None,
                 verbose=0):
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.perc = perc
        self.two_step = two_step
        self.multiclass = multiclass
        self.random_state = random_state
        self.verbose = verbose


    def _make_estimator(self):
        raise NotImplementedError


    def fit(self, X, y):
        est = self._make_estimator()

        self._boruta = BorutaPy(
            estimator=est,
            n_estimators=self.n_estimators,
            max_iter=self.max_iter,
            perc=self.perc,
            two_step=self.two_step,
            random_state=self.random_state,
            verbose=self.verbose
        )

        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        y_arr = y.values if isinstance(y, pd.Series) else y
        self._boruta.fit(X_arr, y_arr)

        self.support_ = self._boruta.support_.copy()
        self.ranking_ = self._boruta.ranking_.copy()
        self.feature_names_in_ = (list(X.columns) if isinstance(X, pd.DataFrame)
                                  else [f"f{i}" for i in range(X_arr.shape[1])])
        self.selected_features_ = [c for c, keep in zip(self.feature_names_in_, self.support_) if keep]
        return self

    def transform(self, X):
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        Xt = self._boruta.transform(X_arr)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(Xt, columns=self.selected_features_, index=X.index)
        return Xt


    def get_support(self, indices=False):
        if indices:
            return np.where(self.support_)[0]
        return self.support_

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_features_)


class BorutaRFSelector(_BorutaBase):
    """
    RandomForest-based Boruta selector (classification).
    No estimator injection; pass RF hyperparams here.
    """
    def __init__(self,
                 n_estimators='auto',
                 max_iter=100,
                 perc=100,
                 two_step=True,
                 multiclass=False,
                 random_state=None,
                 verbose=0,
                 rf_n_estimators=300,
                 rf_max_depth=None,
                 rf_min_samples_split=2,
                 rf_min_samples_leaf=1,
                 rf_max_features='sqrt',
                 rf_class_weight='balanced',
                 rf_bootstrap=True,
                 rf_criterion='gini'):
        super().__init__(n_estimators, max_iter, perc, two_step, 
                         multiclass, random_state, verbose)
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self.rf_min_samples_split = rf_min_samples_split
        self.rf_min_samples_leaf = rf_min_samples_leaf
        self.rf_max_features = rf_max_features
        self.rf_class_weight = rf_class_weight
        self.rf_bootstrap = rf_bootstrap
        self.rf_criterion = rf_criterion

    def _make_estimator(self):
        return RandomForestClassifier(
            n_estimators=self.rf_n_estimators,
            max_depth=self.rf_max_depth,
            min_samples_split=self.rf_min_samples_split,
            min_samples_leaf=self.rf_min_samples_leaf,
            max_features=self.rf_max_features,
            class_weight=self.rf_class_weight,
            bootstrap=self.rf_bootstrap,
            criterion=self.rf_criterion,
            n_jobs=-1,
            random_state=self.random_state,
        )



class BorutaXGBSelector(_BorutaBase):
    """
    XGBoost-based Boruta selector (classification).
    Requires `xgboost` to be installed.
    """
    def __init__(self,
                 n_estimators='auto',
                 max_iter=100,
                 perc=100,
                 two_step=True,
                 multiclass=False,
                 random_state=None,
                 verbose=0,
                 xgb_n_estimators=300,
                 xgb_max_depth=5,
                 xgb_learning_rate=0.1,
                 xgb_subsample=0.95,
                 xgb_colsample_bytree=0.8,
                 xgb_reg_lambda=1.5,
                 xgb_tree_method='hist',
                 xgb_eval_metric='aucpr'):
        super().__init__(n_estimators, max_iter, perc, two_step, 
                         multiclass, random_state, verbose)
        self.xgb_n_estimators = xgb_n_estimators
        self.xgb_max_depth = xgb_max_depth
        self.xgb_learning_rate = xgb_learning_rate
        self.xgb_subsample = xgb_subsample
        self.xgb_colsample_bytree = xgb_colsample_bytree
        self.xgb_reg_lambda = xgb_reg_lambda
        self.xgb_tree_method = xgb_tree_method
        self.xgb_eval_metric = xgb_eval_metric

    def _make_estimator(self):

        kwargs = dict(
            n_estimators=self.xgb_n_estimators,
            max_depth=self.xgb_max_depth,
            learning_rate=self.xgb_learning_rate,
            subsample=self.xgb_subsample,
            colsample_bytree=self.xgb_colsample_bytree,
            reg_lambda=self.xgb_reg_lambda,
            tree_method=self.xgb_tree_method,
            eval_metric=self.xgb_eval_metric,
            n_jobs=-1,
            random_state=self.random_state,
        )
        estimator = get_base_model(Models.XGB, self.multiclass, **kwargs)
        return estimator

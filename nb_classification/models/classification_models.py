import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import VotingClassifier, StackingClassifier

from typing import List, Dict, Any, Tuple

from nb_classification.settings.settings import RANDOM_STATE, TARGET_VARIABLE


def get_default_params(model_name, *, random_state, multiclass: bool):
    base = {
        Models.CART: dict(random_state=random_state, max_depth=5, min_samples_leaf=5),
        Models.RF: dict(n_estimators=300, max_depth=5, class_weight='balanced', 
                        min_samples_leaf=2, min_samples_split = 4, max_features=0.8,
                        oob_score=True, ccp_alpha = 0.001, n_jobs = -1, random_state=random_state),
        Models.LR: dict(max_iter=500, random_state=random_state, C=0.5),
        Models.KNN: dict(n_neighbors=5),
        Models.GNB: dict(var_smoothing=1e-9),
        Models.MNB: dict(alpha=1),
        Models.SVC: dict(C=1, probability=True),
        Models.GB: dict(learning_rate=0.1),
        Models.XGB: dict(n_estimators=300, tree_method='hist', eval_metric='aucpr',
                        learning_rate=0.1, max_depth=5, min_child_weight=1,
                        gamma=0.25, subsample=0.95, colsample_bytree=0.8,
                        reg_lambda=1.5, random_state=random_state),
        Models.CAT: dict(iterations=300, depth=6, learning_rate=0.1,
                        random_state=random_state, verbose=False, loss_function='Logloss'),
        Models.LGBM: dict(n_estimators=300, learning_rate=0.05, min_child_samples=5,
                        random_state=random_state),
        Models.MLP: dict(hidden_layer_sizes=100, random_state=random_state),
    }
    if multiclass:
        if model_name == Models.LR:
            base[Models.LR].setdefault("multi_class", "auto")
        if model_name == Models.XGB:
            base[Models.XGB].setdefault("objective", "multi:softprob")
        if model_name == Models.LGBM:
            base[Models.LGBM].setdefault("objective", "multiclass")
    return base[model_name]


def get_base_model(model_name, multiclass: bool, 
                   random_state: int = RANDOM_STATE, **overrides):
    constructors = {
        Models.CART: DecisionTreeClassifier,
        Models.RF: RandomForestClassifier,
        Models.LR: LogisticRegression,
        Models.KNN: KNeighborsClassifier,
        Models.GNB: GaussianNB,
        Models.MNB: MultinomialNB,
        Models.SVC: SVC,
        Models.GB: GradientBoostingClassifier,
        Models.XGB: XGBClassifier,
        Models.CAT: CatBoostClassifier,
        Models.LGBM: LGBMClassifier,
        Models.MLP: MLPClassifier,
    }
    if model_name not in constructors:
        raise ValueError(f"Model '{model_name}' is not recognized.")
    params = get_default_params(model_name, random_state=random_state, 
                                               multiclass=multiclass)
    params.update(overrides)
    return constructors[model_name](**params)


def get_model_params_grid(model_name: str, multiclass: bool = False):
    param_map = {
        Models.CART: {'max_depth': [5, 6, 7], 'min_samples_leaf': [2, 3],
                      'min_samples_split': [4, 5]},
        Models.RF: {'max_depth': [4, 6], 'min_samples_leaf': [1, 2],
                     'min_samples_split': [3, 4], 'max_features': [0.8, 'sqrt']},
        Models.LR: {'max_iter': [100, 500], 'C': np.arange(0.5, 1, 0.1)},
        Models.KNN: {'n_neighbors': [4, 5, 6]},
        Models.GNB: {'var_smoothing': [1e-08, 1e-09, 1e-10]},
        Models.MNB: {'alpha': [0.1, 1, 10]},
        Models.SVC: {'C': [0.1, 1, 10]},
        Models.GB: {'learning_rate': [0.01, 0.1, 0.3]},
        Models.XGB: {'learning_rate': [0.03, 0.05, 0.1], 'max_depth': [4, 6],
                    #  'tree_method': ['hist', 'auto'], 'eval_metric': ['aucpr', 'logloss'],
                    #  'min_child_weight': [1, 3], 'gamma': [0.25, 1],
                    #  'subsample': [0.9, 0.95], 'colsample_bytree': [0.8, 0.9],
                     'reg_lambda': [1.5, 3]},
        Models.CAT: {'depth': [4, 6, 8],
                     'iterations': [300, 600],
                     'learning_rate': [0.03, 0.1]},
        Models.LGBM: {'num_leaves': [7, 15],
                     'learning_rate': [0.03, 0.05, 0.1],
                     'max_depth': [5, 6, 7],
                     "lambda_l2": [0, 5]},
        Models.MLP: {'hidden_layer_sizes': [10, 50, 100]},
        Models.VHE: {'voting': ['soft', 'hard']},
        Models.SHE: {'passthrough': [True, False]}
    }
    if not model_name in param_map:
        raise ValueError(f"Model '{model_name}' is not recognized.")
    return param_map[model_name]


def get_ensemble_estimators(estimators: List[str], tuned_params: Dict[str, Any] = None,
                            multiclass: bool = False, random_state: int = RANDOM_STATE
                            ) -> List[Tuple[str, Any]]:
    ensemble_estimators = []
    for estimator in estimators:
        estimator_model = get_base_model(estimator, multiclass=multiclass,
                                                        random_state=random_state)
        if tuned_params and estimator in tuned_params:
            estimator_model.set_params(**tuned_params[estimator])
        ensemble_estimators.append((estimator, estimator_model))
    return ensemble_estimators


def get_ensemble_model(model_name: str, estimators: List[Tuple[str, Any]],
                       final_estimator: str = None,
                       multiclass: bool = False,
                       random_state: int = RANDOM_STATE):
    if model_name == Models.VHE:
        return VotingClassifier(estimators=estimators, voting='soft', n_jobs = -1)
    elif model_name == Models.SHE:
        final_estimator = get_base_model(final_estimator or Models.LR, 
                                                        multiclass=multiclass,
                                                        random_state=random_state)
        return StackingClassifier(estimators=estimators, final_estimator=final_estimator, 
                                  n_jobs = -1, passthrough=False)
    else:
        raise ValueError(f"Unknown ensemble model: {model_name}")


class Models:
    CART = 'CART'
    LR = 'Logistic Regression'
    RF = 'Random Forest'
    KNN = 'KNN'
    GNB = 'Gaussian NB'
    MNB = 'Multinominal NB'
    SVC = 'SVC'
    GB = 'Gradient Boosting'
    XGB = 'XGBoost'
    CAT = 'CatBoost'
    MLP = 'MLP'
    LGBM = 'LightGBM'
    VHE = 'Voting Ensemble'
    SHE = 'Stacking Ensemble'
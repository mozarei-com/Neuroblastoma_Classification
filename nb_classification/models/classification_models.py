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
        Models.CART: dict(criterion='gini', max_depth=5, min_samples_leaf=2,
                          min_samples_split=5, class_weight='balanced', random_state=random_state),
        Models.RF: dict(n_estimators=300, max_depth=5, class_weight='balanced', 
                        min_samples_leaf=2, min_samples_split = 4, max_features=0.8,
                        oob_score=True, ccp_alpha = 0.001, n_jobs = -1, random_state=random_state),
        Models.LR: dict(max_iter=500, C=0.3, solver='saga', class_weight='balanced', 
                        penalty='l2', n_jobs=-1, random_state=random_state),
        Models.KNN: dict(n_neighbors=7, weights='distance', p=1, n_jobs=-1),
        Models.GNB: dict(var_smoothing=1e-9),
        Models.MNB: dict(alpha=1),
        Models.SVC: dict(C=1, probability=True, random_state=random_state),
        Models.GB: dict(n_estimators=300, learning_rate=0.1, max_depth=5,
                        subsample=0.95),
        Models.CAT: dict(iterations=500, depth=4, learning_rate=0.03, loss_function='Logloss', 
                         l2_leaf_reg=5.0, auto_class_weights='Balanced', min_data_in_leaf=5, 
                         colsample_bylevel=0.8, random_strength=3, od_type='Iter', 
                         od_wait=20, verbose=False, allow_writing_files=False, 
                         random_state=random_state),
        Models.XGB: dict(n_estimators=300, tree_method='hist', eval_metric='aucpr',
                        learning_rate=0.1, max_depth=5, min_child_weight=1,
                        gamma=0.25, subsample=0.95, colsample_bytree=0.8,
                        reg_lambda=1.5, random_state=random_state),
        Models.LGBM: dict(max_depth=4, learning_rate=0.1, n_estimators=300, objective='binary', 
                          class_weight='balanced', min_child_weight=1, min_child_samples=1,
                          subsample=0.95, colsample_bytree=0.8, reg_lambda=1.5,
                          random_state=random_state, n_jobs=-1),
        Models.MLP: dict(hidden_layer_sizes=(100,), alpha=0.01, learning_rate='constant', 
                         learning_rate_init=0.001, max_iter=200, early_stopping=False, 
                         random_state=random_state),
    }
    if multiclass:
        if model_name == Models.XGB:
            base[Models.XGB].setdefault("objective", "multi:softprob")
        if model_name == Models.LGBM:
            base[Models.LGBM].setdefault("objective", "multiclass")
        if model_name == Models.CAT:
            base[Models.CAT].update(loss_function='MultiClass')
        if model_name == Models.LR:
            base[Models.LR].update(max_iter=2000)
    else:
        if model_name == Models.CAT:
            base[Models.CAT].update(subsample=0.95, thread_count=1)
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
                      'criterion': ['gini', 'entropy'], 'class_weight': ['balanced', None],
                      'min_samples_split': [4, 5]},
        Models.RF: {'max_depth': [4, 6], 'min_samples_leaf': [1, 2],
                     'min_samples_split': [3, 4], 'max_features': [0.8, 'sqrt']},
        Models.LR: {'solver': ['saga'], 'max_iter': [300, 500, 800], 
                    'C': [0.3, 0.5, 1, 3], 'class_weight': ['balanced', None]},
        Models.KNN: {'n_neighbors': [3, 5, 7, 9], 'p': [1, 2],
                     'weights': ['uniform', 'distance']},
        Models.GNB: {'var_smoothing': list(np.logspace(-12, -6, 7))},
        Models.MNB: {'alpha': list(np.unique(np.concatenate([np.logspace(-3, 1, 9)]))),
                     'fit_prior': [True, False]},
        Models.SVC: {'kernel': ['rbf', 'linear'], 'gamma': ['scale', 'auto'],
                     'class_weight': [None, 'balanced'], 'C': [0.1, 1, 10, 100]},
        Models.GB: {'learning_rate': [0.03, 0.05, 0.1], 'max_depth' : [4, 6],
                    'subsample': [0.7, 0.95], 'max_features': [0.8, 'sqrt']},
        Models.CAT: {'depth': [4, 5], 'learning_rate': [0.03, 0.06], 
                    'random_strength': [3, 7], 'l2_leaf_reg': [16, 32]},
        Models.XGB: {'learning_rate': [0.03, 0.05, 0.1], 'max_depth': [4, 6],
                    #  'tree_method': ['hist', 'auto'], 'eval_metric': ['aucpr', 'logloss'],
                    #  'min_child_weight': [1, 3], 'gamma': [0.25, 1],
                    #  'subsample': [0.9, 0.95], 'colsample_bytree': [0.8, 0.9],
                     'reg_lambda': [1.5, 3]},
        Models.LGBM: {'learning_rate': [0.03, 0.05, 0.1], 'max_depth': [4, 6],
                     "reg_lambda": [1.5, 3]},
        Models.MLP: {'hidden_layer_sizes': [(10,), (50,), (100,)],
                     'alpha': [0.01, 0.03, 0.1]},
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
    CAT = 'CatBoost'
    XGB = 'XGBoost'
    LGBM = 'LightGBM'
    MLP = 'MLP'
    VHE = 'Voting Ensemble'
    SHE = 'Stacking Ensemble'
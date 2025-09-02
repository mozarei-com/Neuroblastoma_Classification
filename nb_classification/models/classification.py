import numpy as np
import pandas as pd

from tqdm import tqdm
from typing import Dict, List, Tuple, Any
from copy import deepcopy
from itertools import product
from functools import partial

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
from sklearn.model_selection import train_test_split, GridSearchCV, RepeatedStratifiedKFold
from sklearn.feature_selection import SequentialFeatureSelector, \
    SelectFromModel, SelectKBest, chi2, mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    confusion_matrix, accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, make_scorer
)
from nb_classification.data_handler.data_preparation import load_imputed_data, get_onehot_transformer
from nb_classification.data_handler.balance_data import balance_data_smotenc
from nb_classification.utils.pipeline_tracking import RegistryBuffer, make_registry_entry, \
    load_registry, best_per_model, select_top_n_models
from nb_classification.models.boruta_selectors import BorutaRFSelector, BorutaXGBSelector
from nb_classification.explain.shap_tools import explain_pipeline

from nb_classification.settings.settings import DataDirs, TARGET_VARIABLE, RANDOM_STATE
from nb_classification.utils.datetime_utils import now
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()


class Classification:
    

    @staticmethod
    def get_feature_selector(feature_selection_method: str,
                             n_features_to_select: int = 10,
                             backward_classifer: str = None,
                             multiclass: bool = False,
                             random_state: int = RANDOM_STATE):
        feature_selection_map = {
            # Selectors.LASSO: SelectFromModel(
            #     estimator=LogisticRegression(penalty='l1', solver = 'lbfgs',
            #                                  C=0.3, random_state=random_state),
            #     threshold='mean'),
            Selectors.LASSO: SelectFromModel(
                estimator=Lasso(alpha=0.1, random_state=random_state),
                threshold='mean'),
            Selectors.CHI2: SelectKBest(
                score_func=chi2,
                k=n_features_to_select),
            Selectors.MI: SelectKBest(
                score_func=partial(mutual_info_classif, random_state=random_state),
                k=n_features_to_select),
            Selectors.RF: BorutaRFSelector(
                n_estimators='auto',
                max_iter=100,
                perc=100,
                random_state=random_state,
                verbose=0),
            Selectors.XGB: BorutaXGBSelector(
                n_estimators='auto',
                max_iter=100,
                perc=100,
                random_state=random_state,
                verbose=0),
            Selectors.BFS: SequentialFeatureSelector(
                estimator = backward_classifer,
                n_features_to_select = n_features_to_select,
                direction = 'backward',
                scoring = 'f1_macro',
                cv = 3, n_jobs = -1),
            Selectors.PASSTHROUGH: 'passthrough'
        }
        
        if not feature_selection_method in feature_selection_map:
            raise ValueError(f"Feature selection method '{feature_selection_method}' is not recognized.")
        return feature_selection_map[feature_selection_method]
    

    @staticmethod
    def get_base_model(model_name: str, multiclass: bool,
                       random_state: int = RANDOM_STATE):
        model_map = {
            Models.CART: DecisionTreeClassifier(random_state=random_state, 
                                           max_depth = 5, min_samples_leaf = 5),
            Models.RF: RandomForestClassifier(n_estimators = 50, random_state=random_state, 
                                                    max_depth = 5, min_samples_leaf = 5),
            Models.LR: LogisticRegression(max_iter=500, random_state=random_state, C = 0.5),
            Models.KNN: KNeighborsClassifier(n_neighbors = 5),
            Models.GNB: GaussianNB(var_smoothing = 1e-09),
            Models.MNB: MultinomialNB(alpha = 1),
            Models.SVC: SVC(C = 1, probability = True),
            Models.GB: GradientBoostingClassifier(learning_rate = 0.1),
            Models.XGB: XGBClassifier(n_estimators = 300, tree_method = 'hist', eval_metric = 'aucpr',
                                      learning_rate = 0.1, max_depth = 5, min_child_weight = 1, 
                                      gamma = 0.25, subsample = 0.95, colsample_bytree = 0.8, 
                                      reg_lambda = 1.5, random_state = random_state),
            Models.CAT: CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1,
                random_state=random_state, verbose=False, loss_function='Logloss'),
            Models.LGBM: LGBMClassifier(n_estimators=300, learning_rate=0.05, min_child_samples = 5,
                                       random_state=random_state),
            Models.MLP: MLPClassifier(hidden_layer_sizes = 100, random_state = random_state),
        }
        if not model_name in model_map:
            raise ValueError(f"Model '{model_name}' is not recognized.")
        return model_map[model_name]
    

    @staticmethod
    def get_ensemble_estimators(estimators: List[str], tuned_params: Dict[str, Any] = None,
                                multiclass: bool = False, random_state: int = RANDOM_STATE
                                ) -> List[Tuple[str, Any]]:
        ensemble_estimators = []
        for estimator in estimators:
            estimator_model = Classification.get_base_model(estimator, random_state)
            if tuned_params and estimator in tuned_params:
                estimator_model.set_params(**tuned_params[estimator])
            ensemble_estimators.append((estimator, estimator_model))

        return ensemble_estimators


    @staticmethod
    def get_ensemble_model(model_name: str, estimators: List[Tuple[str, Any]],
                           final_estimator: str = None,
                           multiclass: bool = False,
                           random_state: int = RANDOM_STATE):
        if model_name == Models.VHE:
            return VotingClassifier(estimators=estimators, voting='soft', n_jobs = -1)
        elif model_name == Models.SHE:
            final_estimator = Classification.get_base_model(final_estimator or Models.LR, random_state)
            return StackingClassifier(estimators=estimators, final_estimator=final_estimator, 
                                      n_jobs = -1, passthrough=False)
        else:
            raise ValueError(f"Unknown ensemble model: {model_name}")

    @staticmethod
    def get_model_params_grid(model_name: str, multiclass: bool = False):
        param_map = {
            Models.CART: {'max_depth': [5, 6, 7], 'min_samples_leaf': [3, 4, 5]},
            Models.RF: {'n_estimators': [50, 100], 'max_depth': [5, 6, 7], 
                              'min_samples_leaf': [3, 4, 5]},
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


    @staticmethod
    def get_selector_params_grid(feature_selection_method: str, 
                                 multiclass: bool = False):
        param_map = {
            Selectors.LASSO: {'max_features': [12, 15, 20]},
            Selectors.CHI2: {'k': [12, 15, 20]},
            Selectors.MI: {'k': [12, 15, 20]},
            Selectors.RF: {'rf_max_depth': [5], 'rf_min_samples_leaf': [3]},
            Selectors.XGB: {'xgb_max_depth': [5], 'xgb_learning_rate': [0.01]},
            Selectors.BFS: {'n_features_to_select': [12, 15, 20]},
            Selectors.PASSTHROUGH: {}
        }
        if not feature_selection_method in param_map:
            raise ValueError(f"Feature selection method '{feature_selection_method}' is not recognized.")
        return param_map[feature_selection_method]


    @staticmethod
    def build_model_pipeline(model_name: str, 
                             feature_selection_method: str, 
                             onehot_transformer: Any,
                             estimators: List[str] = None,
                             tuned_params: Dict[str, Any] = None,
                             final_estimator: str = None,
                             multiclass: bool = False,
                             random_state: int = RANDOM_STATE):

        if not model_name in [Models.VHE, Models.SHE]:
            classifier_model = Classification.get_base_model(model_name, multiclass, random_state)
        else:
            ensemble_estimators = Classification.get_ensemble_estimators(
            estimators=estimators, tuned_params=tuned_params, 
            multiclass=multiclass, random_state=random_state)
            classifier_model = Classification.get_ensemble_model(
                model_name=model_name, 
                estimators=ensemble_estimators, 
                final_estimator=final_estimator,
                multiclass=multiclass, 
                random_state=random_state)
            
        feature_selection_model = Classification.get_feature_selector(
                feature_selection_method=feature_selection_method,
                n_features_to_select=10,
                backward_classifer=classifier_model,
                multiclass=multiclass,
                random_state=random_state)
        
        model_pipeline = Pipeline([
                ('onehot_transformer', onehot_transformer),
                ('feature_selection', feature_selection_model),
                ('classifier', classifier_model)])

        return model_pipeline

    
    @staticmethod
    def build_cross_validation_pipeline(model_name: str, 
                                        feature_selection_method: str, 
                                        onehot_transformer: Any,
                                        estimators: List[str] = None,
                                        tuned_params: Dict[str, Any] = None,
                                        final_estimator: str = None,
                                        multiclass: bool = False,
                                        random_state: int = RANDOM_STATE):
        model_pipeline = Classification.build_model_pipeline(
            model_name=model_name,
            feature_selection_method=feature_selection_method,
            onehot_transformer=onehot_transformer,
            estimators=estimators,
            tuned_params=tuned_params,
            final_estimator=final_estimator,
            multiclass=multiclass,
            random_state=random_state
        )
        model_params = Classification.get_model_params_grid(model_name, multiclass)
        model_params_grid = {f'classifier__{k}': v for k, v in model_params.items()}
        selector_params = Classification.get_selector_params_grid(feature_selection_method, multiclass)
        selector_params_grid = {f'feature_selection__{k}': v for k, v in selector_params.items()}

        param_grid = {**model_params_grid, **selector_params_grid}

        cv = RepeatedStratifiedKFold(n_splits = 4, n_repeats = 2, random_state=random_state)
        cv_model = GridSearchCV(estimator=model_pipeline,
                                param_grid=param_grid,
                                cv=cv, scoring='f1_macro', n_jobs=-1,
                                verbose=1)
        return cv_model


    @staticmethod
    def get_cv_best_model(train_sets, model_pipeline):
        X_train, y_train = train_sets.values()
        model_pipeline.fit(X_train, y_train)
        if isinstance(model_pipeline, GridSearchCV):
            best_params = getattr(model_pipeline, "best_params_", {})
            best_est = model_pipeline.best_estimator_
            return best_est, best_params
        return model_pipeline, {}

    
    @staticmethod
    def calculate_metrics(model, X, y, multiclass: bool = False):
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None

        average_type = 'macro' if multiclass else 'binary'

        results = pd.Series()
        results.loc['Accuracy'] = accuracy_score(y, y_pred)
        results.loc['Recall'] = recall_score(y, y_pred, pos_label = 1,
                                             average = average_type)
        results.loc['Precision'] = precision_score(y, y_pred, pos_label = 1,
                                                   average = average_type)
        if not multiclass:
            results.loc['Specificity'] = recall_score(y, y_pred, pos_label=0)
            results.loc['AUC'] = roc_auc_score(y, y_pred_proba) if y_pred_proba is not None else np.nan
        
        results.loc['F1 Score'] = f1_score(y, y_pred,
                                           average = average_type)
        results.loc['Average Score'] = results.mean()

        return results.round(4)
    

    @staticmethod
    def calculate_metrics_multi_sets(model_pipeline, data_dict, multiclass: bool = False):

        evaluation_results = {}

        for set_name, set_data in data_dict.items():
            
            X, y = set_data.values()

            results = Classification.calculate_metrics(model_pipeline, X, y, multiclass)

            evaluation_results[set_name] = results
        
        return evaluation_results
    

    @staticmethod
    def initialize_evaluation_data_dict(imputation_methods: List[str],
                                    balancing_methods: List[str],
                                    feature_selection_methods: List[str],
                                    model_list: List[str]):
        evaluation_data_dict = {}
        for set_name in ['train', 'test']:
            evaluation_data_dict[set_name] = pd.DataFrame(product(imputation_methods, balancing_methods,
                                                                  feature_selection_methods, model_list),
                                                                  columns = ['Imputation', 
                                                                             'Balancing',
                                                                             'Feature Selection',
                                                                             'Model'])
        return evaluation_data_dict
    

    @staticmethod
    def save_evaluation_results(evaluation_results_dict, target_variable: str = TARGET_VARIABLE):

        for set_name, set_data in evaluation_results_dict.items():
            set_data.sort_values('Average Score', ascending = False, inplace = True)
            file_name = f'{target_variable}_{set_name}'
            datetime_str = now(str_output=True)
            set_data.to_csv(DataDirs.RESULTS / f'{file_name}.csv', index = True)
            set_data.to_csv(DataDirs.RESULTS_ARCHIVE / f"{file_name}_{datetime_str}.csv", index = True)


    @staticmethod
    def evaluate_model(preprocessed_data: pd.DataFrame, 
                       step_data: pd.Series, target_variable: str, 
                       onehot_transformer: Any, multiclass: bool,
                       random_state: int):
        model_name = step_data['Model']

        if model_name in [Models.VHE, Models.SHE]:
            registry_entries = load_registry(DataDirs.CLASSIFICATION / f"{target_variable}_model_registry.jsonl")
            best = best_per_model(registry_entries, set_name='test', metric="Average Score")
            estimators, tuned_params = select_top_n_models(best, n=3, metric="Average Score")
        else:
            estimators, tuned_params = None, None

        cv_pipeline = Classification.build_cross_validation_pipeline(
                model_name=step_data['Model'],
                feature_selection_method=step_data['Feature Selection'],
                onehot_transformer=onehot_transformer,
                estimators=estimators,
                tuned_params=tuned_params,
                multiclass=multiclass,
                random_state=random_state)

        train_sets = preprocessed_data['train']
        best_pipeline, best_params = Classification.get_cv_best_model(train_sets, cv_pipeline)

        results = Classification.calculate_metrics_multi_sets(best_pipeline, preprocessed_data, multiclass)
        return results, best_pipeline, best_params, train_sets


    @staticmethod
    def iterative_evaluation(
        imputation_methods: List[str],
        balancing_methods: List[str],
        feature_selection_methods: List[str],
        model_list: List[str],
        var_types: List[str],
        target_variable: str = TARGET_VARIABLE,
        shap_explain: bool = False,
        random_state: int = RANDOM_STATE):

        evaluation_results = Classification.initialize_evaluation_data_dict(imputation_methods,
                                                                            balancing_methods, 
                                                                            feature_selection_methods,
                                                                            model_list)

        progress_bar = tqdm(total=len(evaluation_results['train']), desc="Iterative Evaluation")
        registry = RegistryBuffer(DataDirs.CLASSIFICATION / f"{target_variable}_model_registry.jsonl")        

        for idx, step_data in evaluation_results['train'].iterrows():

            progress_bar.set_description_str(
                f"{step_data['Model']}, {step_data['Imputation']}, {step_data['Balancing']}, {step_data['Feature Selection']}")

            preprocessed_data = load_imputed_data(step_data['Imputation'], target_variable)

            # A placeholder for skipping the encoding step for some models
            onehot_passthrough = True if (step_data['Model'] in []) else False
            onehot_transformer = get_onehot_transformer(var_types, onehot_passthrough)

            balancing_passthrough = True if (step_data['Balancing'] == 'passthrough') else False
            preprocessed_data['train']['X'], \
            preprocessed_data['train']['y'] = balance_data_smotenc(preprocessed_data['train']['X'],
                                                                   preprocessed_data['train']['y'],
                                                                   var_types, balancing_passthrough, random_state)
            multiclass = True if (len(preprocessed_data['train']['y'].unique()) > 2) else False
            results, best_pipe, best_params, train_sets = Classification.evaluate_model(
                preprocessed_data, step_data, target_variable, onehot_transformer, multiclass, random_state)
            
            meta = {
                "target": target_variable,
                "imputation": step_data['Imputation'],
                "balancing": step_data['Balancing'],
                "feature_selection": step_data['Feature Selection'],
                "model": step_data['Model'],
                "random_state": random_state,
                "timestamp": str(now())
            }
            if shap_explain:
                explain_pipeline(best_pipe, preprocessed_data, meta, top_k=20, max_bg=200)

            evaluation_results['train'].loc[idx, results['train'].index] = results['train'].values
            evaluation_results['test'].loc[idx, results['test'].index] = results['test'].values

            Xtr, ytr = train_sets.values()
            metrics_payload = {"train": results['train'].to_dict(), "test": results['test'].to_dict()}
            entry = make_registry_entry(meta, best_pipe, Xtr, ytr, best_params, metrics_payload)
            registry.add(entry)

            progress_bar.update(1)
            
        Classification.save_evaluation_results(evaluation_results, target_variable)
        registry.flush()
        progress_bar.close()

        return evaluation_results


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

class Selectors:
    LASSO = 'LASSO'
    CHI2 = 'CHI2'
    MI = 'MI'
    RF = 'RF'
    XGB = 'XGB'
    BFS = 'BFS'
    PASSTHROUGH = 'passthrough'
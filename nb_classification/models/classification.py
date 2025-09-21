import numpy as np
import pandas as pd

from tqdm import tqdm
from typing import Dict, List, Tuple, Any
from copy import deepcopy
from itertools import product
from functools import partial

from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.feature_selection import SequentialFeatureSelector, \
    SelectFromModel, SelectKBest, chi2, mutual_info_classif, VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFE
from sklearn.base import clone

from nb_classification.models.classification_models import get_base_model, get_model_params_grid, \
    get_ensemble_model, get_ensemble_estimators, Models
from nb_classification.data_handler.data_preparation import load_imputed_data, get_onehot_transformer
from nb_classification.data_handler.balance_data import balance_data_smotenc
from nb_classification.utils.pipeline_tracking import RegistryBuffer, make_registry_entry, \
    load_registry, best_per_model, select_top_n_models
from nb_classification.models.boruta_selectors import BorutaRFSelector, BorutaXGBSelector
from nb_classification.models.classification_eval_utils import calculate_metrics_multi_sets, \
    initialize_evaluation_data_dict, save_evaluation_results, save_confusion_matrices_for_sets, \
    save_roc_curves_for_sets
from nb_classification.explain.shap_tools import explain_pipeline
from nb_classification.explain.tree_export import export_best_cart_png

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
            Selectors.LASSO: SelectFromModel(
                estimator=get_base_model(Models.LR, multiclass=multiclass, 
                random_state=random_state, penalty='l1'),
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
            Selectors.BFS: Classification.get_backward_feature_selector(
                backward_classifier=backward_classifer,
                n_features_to_select=n_features_to_select,
                multiclass=multiclass,
                random_state=random_state),
            Selectors.PASSTHROUGH: 'passthrough'
        }
        
        if not feature_selection_method in feature_selection_map:
            raise ValueError(f"Feature selection method '{feature_selection_method}' is not recognized.")
        return feature_selection_map[feature_selection_method]
    

    @staticmethod
    def get_backward_feature_selector(backward_classifier: Any,
                                      n_features_to_select: int = 10,
                                      multiclass: bool = False,
                                      random_state: int = RANDOM_STATE):
        est = clone(backward_classifier)
        has_imp = hasattr(est, "feature_importances_") or hasattr(est, "coef_")
        if not has_imp:
            est = get_base_model(Models.RF, multiclass=multiclass, random_state=RANDOM_STATE)
        step = 0.2 if n_features_to_select >= 15 else 0.1
        return RFE(estimator=est, n_features_to_select=n_features_to_select, step=step)


    @staticmethod
    def get_selector_params_grid(feature_selection_method: str, 
                                 multiclass: bool = False):
        param_map = {
            Selectors.LASSO: {'max_features': [12, 15, 20]},
            Selectors.CHI2: {'k': [12, 15, 20]},
            Selectors.MI: {'k': [12, 15, 20]},
            Selectors.RF: {},
            Selectors.XGB: {},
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
            classifier_model = get_base_model(model_name, multiclass = multiclass, 
                                                             random_state = random_state)
        else:
            ensemble_estimators = get_ensemble_estimators(
            estimators=estimators, tuned_params=tuned_params, 
            multiclass=multiclass, random_state=random_state)
            classifier_model = get_ensemble_model(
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
                # ('prefilter_constant', VarianceThreshold(threshold=0.00)),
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
        model_params = get_model_params_grid(model_name, multiclass)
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

        results = calculate_metrics_multi_sets(best_pipeline, preprocessed_data, multiclass)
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

        evaluation_results = initialize_evaluation_data_dict(model_list,imputation_methods,
                                                             balancing_methods, feature_selection_methods)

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
            
            # save CART tree figure when model is CART
            if step_data['Model'] == Models.CART:
                Xtr, ytr = train_sets.values()
                export_best_cart_png(best_pipe, Xtr, ytr, 
                filename=f"CART_{target_variable}_{step_data['Model']}_{step_data['Imputation']}_{step_data['Balancing']}_{step_data['Feature Selection']}.png")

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

            # save confusion matrices (CSV + PNG)
            try:
                save_confusion_matrices_for_sets(best_pipe, preprocessed_data, meta)
            except Exception as e:
                logger.warning(f"Failed to save confusion matrices: {e}")

            # save ROC curves (PNG)
            try:
                save_roc_curves_for_sets(best_pipe, preprocessed_data, meta)
            except Exception as e:
                logger.warning(f"Failed to save ROC curves: {e}")

            progress_bar.update(1)
            
        save_evaluation_results(evaluation_results, target_variable)
        registry.flush()
        progress_bar.close()

        return evaluation_results


class Selectors:
    LASSO = 'LASSO'
    CHI2 = 'CHI2'
    MI = 'MI'
    RF = 'RF'
    XGB = 'XGB'
    BFS = 'BFS'
    PASSTHROUGH = 'passthrough'
import numpy as np
import pandas as pd

from itertools import product
from sklearn.metrics import (
    confusion_matrix, accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, make_scorer
)

from typing import List
from nb_classification.settings.settings import DataDirs, TARGET_VARIABLE
from nb_classification.utils.datetime_utils import now


def _get_continuous_scores(model, X, n_classes: int):
    """Return continuous scores for AUC: prefer predict_proba, else decision_function."""
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            return proba[:, 1] if n_classes == 2 and proba.ndim == 2 else proba
        if hasattr(model, "decision_function"):
            return model.decision_function(X)
    except Exception:
        pass
    return None


def _compute_specificity(y_true, y_pred, labels):
    """Macro-average specificity (TN / (TN+FP)) over classes."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    specs = []
    for i in range(len(labels)):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        tn = total - (tp + fp + fn); denom = tn + fp
        specs.append(tn / denom if denom > 0 else np.nan)
    return float(np.nanmean(specs)) if specs else np.nan


def calculate_metrics(model, X, y, multiclass: bool = False):
    """
    Unified metrics for binary & multiclass.
    - Specificity: macro-average for multiclass, standard for binary.
    - AUC: binary ROC AUC or macro OVR AUC for multiclass.
    """
    from sklearn.preprocessing import LabelEncoder
    y_pred = model.predict(X)
    le = LabelEncoder().fit(y); y_enc = le.transform(y); n_cls = len(le.classes_)
    avg = "macro" if (n_cls > 2 or multiclass) else "binary"

    acc = accuracy_score(y, y_pred)
    rec = recall_score(y, y_pred, average=avg, zero_division=0)
    prec = precision_score(y, y_pred, average=avg, zero_division=0)
    f1 = f1_score(y, y_pred, average=avg, zero_division=0)
    spec = _compute_specificity(y, y_pred, labels=le.classes_)

    scores = _get_continuous_scores(model, X, n_cls)
    if scores is None:
        auc = np.nan
    elif n_cls == 2:
        auc = roc_auc_score(y_enc, scores)
    else:
        scores2d = scores if getattr(scores, "ndim", 1) == 2 else np.column_stack([scores, -scores])
        auc = roc_auc_score(y_enc, scores2d, multi_class="ovr", average="macro")

    res = pd.Series({"Accuracy": acc, "Recall": rec, "Precision": prec,
                     "Specificity": spec, "AUC": auc, "F1 Score": f1}).round(4)
    res["Average Score"] = res.mean().round(4)
    return res


def calculate_metrics_multi_sets(model_pipeline, data_dict, multiclass: bool = False):
    evaluation_results = {}
    for set_name, set_data in data_dict.items():
        
        X, y = set_data.values()
        results = calculate_metrics(model_pipeline, X, y, multiclass)
        evaluation_results[set_name] = results
    
    return evaluation_results


def initialize_evaluation_data_dict(model_list: List[str],
                                    imputation_methods: List[str],
                                    balancing_methods: List[str],
                                    feature_selection_methods: List[str]):
    evaluation_data_dict = {}
    for set_name in ['train', 'test']:
        evaluation_data_dict[set_name] = pd.DataFrame(product(model_list, imputation_methods, balancing_methods,
                                                              feature_selection_methods),
                                                              columns = ['Model',
                                                                         'Imputation', 
                                                                         'Balancing',
                                                                         'Feature Selection'])
    return evaluation_data_dict


def save_evaluation_results(evaluation_results_dict, target_variable: str = TARGET_VARIABLE):
    for set_name, set_data in evaluation_results_dict.items():
        set_data.sort_values('Average Score', ascending = False, inplace = True)
        file_name = f'{target_variable}_{set_name}'
        datetime_str = now(str_output=True)
        set_data.to_csv(DataDirs.RESULTS / f'{file_name}.csv', index = True)
        set_data.to_csv(DataDirs.RESULTS_ARCHIVE / f"{file_name}_{datetime_str}.csv", index = True)


import numpy as np
import pandas as pd
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

from itertools import product
from sklearn.metrics import (
    confusion_matrix, accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, make_scorer, roc_curve, auc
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


def _make_label_order(train_y, test_y):
    """Return stable label order from train+test targets."""
    if test_y is None:
        return list(pd.Index(train_y).unique())
    return list(pd.Index(train_y).append(pd.Index(test_y)).unique())


def _confusion_df(y_true, y_pred, labels):
    """Confusion matrix as DataFrame with labeled axes."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=pd.Index(labels, name="Actual"), columns=pd.Index(labels, name="Predicted"))


def _save_cm_csv(cm_df: pd.DataFrame, stem: str):
    """Save confusion matrix CSV to results and archive."""
    timestamp = now(str_output=True)
    out_csv = Path(DataDirs.RESULTS) / "ConfusionMatrix" / f"{stem}.csv"
    out_csv_arch = Path(DataDirs.RESULTS_ARCHIVE) / "ConfusionMatrix" / f"{stem}_{timestamp}.csv"
    cm_df.to_csv(out_csv)
    cm_df.to_csv(out_csv_arch)
    return out_csv


def _save_cm_plot(cm_df: pd.DataFrame, stem: str):
    """Save confusion matrix heatmap PNG to figures/ConfusionMatrix."""
    out_png = Path(DataDirs.FIGURES) / "ConfusionMatrix" / f"{stem}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    h = max(4, min(12, 0.6 * len(cm_df.index)))
    w = max(4, min(12, 0.6 * len(cm_df.columns)))
    fig, ax = plt.subplots(figsize=(w, h))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False, linewidths=0.5, linecolor="white", ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(out_png.as_posix(), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def save_confusion_matrices_for_sets(model_pipeline, data_dict, meta: dict, 
                                     save_plot: bool = True, save_csv: bool = False):
    """Compute and save confusion matrices (CSV + PNG) for train/test sets.

    meta expects keys: target, model, imputation, balancing, feature_selection.
    """
    train = data_dict.get('train', {})
    test = data_dict.get('test', {})
    Xtr, ytr = train.get('X'), train.get('y')
    Xte, yte = test.get('X'), test.get('y')
    labels = _make_label_order(ytr, yte if yte is not None else None)

    components = [
        meta.get('target'),
        meta.get('model'),
        meta.get('imputation'),
        meta.get('balancing'),
        meta.get('feature_selection'),
    ]

    if Xtr is not None and ytr is not None:
        y_pred_tr = model_pipeline.predict(Xtr)
        cm_tr = _confusion_df(ytr, y_pred_tr, labels)
        stem_tr = f"confusion_matrix__{'_'.join(map(str, components))}__train"
        
        if save_plot:
            _save_cm_plot(cm_tr, stem_tr)
        if save_csv:
            _save_cm_csv(cm_tr, stem_tr)

    if Xte is not None and yte is not None:
        y_pred_te = model_pipeline.predict(Xte)
        cm_te = _confusion_df(yte, y_pred_te, labels)
        stem_te = f"confusion_matrix__{'_'.join(map(str, components))}__test"

        if save_plot:
            _save_cm_plot(cm_te, stem_te)
        if save_csv:
            _save_cm_csv(cm_te, stem_te)


def _plot_and_save_roc_binary(y_true, scores, stem: str):
    """Plot binary ROC curve and save PNG."""
    out_png = Path(DataDirs.FIGURES) / "ROC" / f"{stem}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="C0", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png.as_posix(), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def _plot_and_save_roc_ovr(y_true, scores_2d, class_names, stem: str):
    """Plot One-vs-Rest ROC curves per class and macro-average, save PNG."""
    out_png = Path(DataDirs.FIGURES) / "ROC" / f"{stem}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    aucs = []
    for idx, cls in enumerate(class_names):
        fpr, tpr, _ = roc_curve((y_true == idx).astype(int), scores_2d[:, idx])
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        ax.plot(fpr, tpr, lw=1.5, label=f"{cls} (AUC={roc_auc:.3f})")
    # chance
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    if aucs:
        ax.plot([], [], ' ', label=f"Macro AUC={np.mean(aucs):.3f}")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves")
    ax.legend(loc="lower right", fontsize=8, ncol=1)
    fig.tight_layout()
    fig.savefig(out_png.as_posix(), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def save_roc_curves_for_sets(model_pipeline, data_dict, meta: dict):
    """Compute and save ROC curves (PNG) for train/test sets.

    Handles binary and multiclass (OvR) by inspecting the number of classes.
    Prefers predict_proba; falls back to decision_function. Skips silently if neither.
    """
    from sklearn.preprocessing import LabelEncoder

    train = data_dict.get('train', {})
    test = data_dict.get('test', {})
    Xtr, ytr = train.get('X'), train.get('y')
    Xte, yte = test.get('X'), test.get('y')

    components = [
        meta.get('target'),
        meta.get('model'),
        meta.get('imputation'),
        meta.get('balancing'),
        meta.get('feature_selection'),
    ]

    def _scores_from_model(model, X):
        try:
            if hasattr(model, 'predict_proba'):
                return model.predict_proba(X)
            if hasattr(model, 'decision_function'):
                return model.decision_function(X)
        except Exception:
            return None
        return None

    # Train set
    if Xtr is not None and ytr is not None:
        le = LabelEncoder().fit(ytr)
        y_enc = le.transform(ytr)
        scores = _scores_from_model(model_pipeline, Xtr)
        if scores is not None:
            stem_tr = f"roc__{'_'.join(map(str, components))}__train"
            if len(le.classes_) == 2:
                # if 1D, ensure it's the positive class score
                if getattr(scores, 'ndim', 1) == 2:
                    pos_scores = scores[:, 1]
                else:
                    pos_scores = scores
                _plot_and_save_roc_binary(y_enc, pos_scores, stem_tr)
            else:
                # ensure 2D scores
                scores2d = scores if getattr(scores, 'ndim', 1) == 2 else np.column_stack([scores, -scores])
                _plot_and_save_roc_ovr(y_enc, scores2d, le.classes_, stem_tr)

    # Test set
    if Xte is not None and yte is not None:
        le2 = LabelEncoder().fit(ytr if ytr is not None else yte)
        yte_enc = le2.transform(yte)
        scores_te = _scores_from_model(model_pipeline, Xte)
        if scores_te is not None:
            stem_te = f"roc__{'_'.join(map(str, components))}__test"
            if len(le2.classes_) == 2:
                if getattr(scores_te, 'ndim', 1) == 2:
                    pos_scores_te = scores_te[:, 1]
                else:
                    pos_scores_te = scores_te
                _plot_and_save_roc_binary(yte_enc, pos_scores_te, stem_te)
            else:
                scores2d_te = scores_te if getattr(scores_te, 'ndim', 1) == 2 else np.column_stack([scores_te, -scores_te])
                _plot_and_save_roc_ovr(yte_enc, scores2d_te, le2.classes_, stem_te)


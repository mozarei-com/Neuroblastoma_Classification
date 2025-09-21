import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.tree import plot_tree

from nb_classification.settings.settings import DataDirs
from nb_classification.utils.pipeline_tracking import get_selected_features


def export_best_cart_png(best_pipeline, X_train, y_train, filename: str = "best_CART_tree.png"):
    """Save CART from a fitted Pipeline as PNG in figures dir."""
    clf = best_pipeline.named_steps.get("classifier")
    if clf is None or clf.__class__.__name__ != "DecisionTreeClassifier":
        return None
    feat_names = get_selected_features(best_pipeline, list(X_train.columns))
    class_names = [str(c) for c in np.unique(y_train)]
    out_path = Path(DataDirs.FIGURES) / "CART" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(20, 12))
    plot_tree(clf, feature_names=feat_names, class_names=class_names, filled=True, rounded=True, impurity=False)
    plt.tight_layout()
    plt.savefig(out_path.as_posix(), dpi=300, bbox_inches="tight")
    plt.close()
    return out_path

 
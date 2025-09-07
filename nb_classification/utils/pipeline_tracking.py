import os, json, hashlib, time
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from sklearn.feature_selection import mutual_info_classif

from nb_classification.models.classification_models import Models


def to_nested_params(best_params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out = {"classifier": {}, "feature_selection": {}}
    for k, v in (best_params or {}).items():
        if "__" in k:
            step, p = k.split("__", 1)
            if step in out: out[step][p] = v
    return out

def _encoded_feature_names(pipeline, raw_names: List[str]) -> List[str]:
    """Return feature names after the one-hot/column transformer step.
    Falls back to raw names if unavailable."""
    enc = pipeline.named_steps.get("onehot_transformer")
    if enc is not None and hasattr(enc, "get_feature_names_out"):
        try:
            return list(enc.get_feature_names_out())
        except Exception:
            pass
    return list(raw_names)

def get_selected_features(pipeline, feature_names: List[str]) -> List[str]:
    """Map selector mask to *encoded* feature names to avoid shape mismatches."""
    sel = pipeline.named_steps.get("feature_selection", "passthrough")
    enc_names = _encoded_feature_names(pipeline, feature_names)

    # No selection: return all encoded names
    if sel == "passthrough" or sel is None:
        return enc_names

    # Common case: selectors with boolean support mask
    if hasattr(sel, "get_support"):
        mask = np.asarray(sel.get_support()).astype(bool)
        # Prefer mapping against encoded names
        if mask.shape[0] == len(enc_names):
            return list(np.array(enc_names)[mask])
        # Fallback: try selector's own names if lengths match
        names_attr = getattr(sel, "feature_names_in_", None)
        if names_attr is not None and len(names_attr) == mask.shape[0]:
            return list(np.array(names_attr)[mask])

    # Other selector interfaces
    if hasattr(sel, "selected_features_"):
        return list(sel.selected_features_)
    try:
        return list(sel.get_feature_names_out())
    except Exception:
        return enc_names

def _linear_importance(clf) -> np.ndarray:
    coef = getattr(clf, "coef_", None)
    if coef is None: return None
    arr = np.abs(np.atleast_2d(coef))
    return arr.mean(axis=0)

def compute_feature_scores(pipeline, X: pd.DataFrame, y: pd.Series, sel_feats: List[str]) -> List[Tuple[str, float]]:
    """Compute importance/MI on the *transformed & selected* design matrix."""
    clf = pipeline.named_steps["classifier"]
    enc = pipeline.named_steps.get("onehot_transformer")
    Xt = enc.transform(X) if enc is not None else (X.to_numpy() if hasattr(X, 'to_numpy') else np.asarray(X))

    sel = pipeline.named_steps.get("feature_selection", "passthrough")
    if sel != "passthrough" and sel is not None and hasattr(sel, "get_support"):
        mask = np.asarray(sel.get_support()).astype(bool)
        Xt = Xt[:, mask]

    if hasattr(clf, "feature_importances_"):
        scores = np.asarray(clf.feature_importances_)
    else:
        lin = _linear_importance(clf)
        scores = lin if lin is not None else mutual_info_classif(Xt, y, discrete_features='auto')

    # Safe alignment
    m = min(len(sel_feats), len(scores))
    pairs = [(sel_feats[i], float(scores[i])) for i in range(m)]
    return sorted(pairs, key=lambda x: x[1], reverse=True)

def make_registry_entry(meta: Dict[str, Any], pipeline, X_train: pd.DataFrame,
                        y_train: pd.Series, best_params: Dict[str, Any],
                        metrics: Dict[str, Dict[str, float]], top_k: int = 5) -> Dict[str, Any]:
    feats_all = list(X_train.columns)
    sel_feats = get_selected_features(pipeline, feats_all)
    top = compute_feature_scores(pipeline, X_train, y_train, sel_feats)[:top_k]
    params = to_nested_params(best_params)
    core = {"meta": meta, "tuned_params": params, "n_selected": len(sel_feats),
            "selected_features": sel_feats, "top_features": top, "metrics": metrics}
    uid = hashlib.md5(json.dumps({"m": meta, "p": params}, sort_keys=True).encode()).hexdigest()[:10]
    core["id"], core["created_at"] = uid, int(time.time())

    return core

class RegistryBuffer:
    def __init__(self, path: str):
        self.path, self._buf = path, []
        os.makedirs(os.path.dirname(path), exist_ok=True)
    def add(self, entry: Dict[str, Any]): self._buf.append(entry)
    def flush(self):
        with open(self.path, "a", encoding="utf-8") as f:
            for e in self._buf: f.write(json.dumps(e, ensure_ascii=False) + "\n")
        self._buf.clear()

def load_registry(jsonl_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(jsonl_path): return []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        entries = [json.loads(l) for l in f if l.strip()]
        base_entries = [e for e in entries if e["meta"]["model"] not in [Models.VHE, Models.SHE]]
        return base_entries

def best_per_model(entries: List[dict], set_name="test", metric="Average Score") -> List[dict]:
    best = {}
    for e in entries:
        m = e["meta"]["model"]
        s = e.get("metrics", {}).get(set_name, {}).get(metric)
        if s is None: continue
        if m not in best or s > best[m][0]: best[m] = (s, e)
    return [b[1] for b in best.values()]

def select_top_n_models(best: List[dict], n: int, metric = "Average Score") -> Tuple[List[dict], Dict[str, Any]]:
    best_sorted = sorted(best, key=lambda e: e["metrics"]["test"][metric], reverse=True)
    take = best_sorted[:max(1, n)]
    top_models = [e["meta"]["model"] for e in take]
    tuned_params = {e["meta"]["model"]: e.get("tuned_params", {}).get("classifier", {}) for e in take}
    return top_models, tuned_params

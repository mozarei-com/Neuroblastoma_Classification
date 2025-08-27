import os, json, hashlib, time
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from sklearn.feature_selection import mutual_info_classif


def to_nested_params(best_params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out = {"classifier": {}, "feature_selection": {}}
    for k, v in (best_params or {}).items():
        if "__" in k:
            step, p = k.split("__", 1)
            if step in out: out[step][p] = v
    return out

def get_selected_features(pipeline, feature_names: List[str]) -> List[str]:
    sel = pipeline.named_steps.get("feature_selection", "passthrough")
    if sel == "passthrough" or sel is None: return list(feature_names)
    if hasattr(sel, "get_support"):
        names = getattr(sel, "feature_names_in_", feature_names)
        mask = sel.get_support()
        return list(np.array(names)[mask])
    if hasattr(sel, "selected_features_"): return list(sel.selected_features_)
    try: return list(sel.get_feature_names_out())
    except: return list(feature_names)

def _linear_importance(clf) -> np.ndarray:
    coef = getattr(clf, "coef_", None)
    if coef is None: return None
    arr = np.abs(np.atleast_2d(coef))
    return arr.mean(axis=0)

def compute_feature_scores(pipeline, X: pd.DataFrame, y: pd.Series, sel_feats: List[str]) -> List[Tuple[str, float]]:
    clf = pipeline.named_steps["classifier"]
    Xs = X[sel_feats]
    if hasattr(clf, "feature_importances_"):
        scores = np.asarray(clf.feature_importances_)
    else:
        lin = _linear_importance(clf)
        scores = lin if lin is not None else mutual_info_classif(Xs, y, discrete_features='auto')
    return sorted([(f, float(s)) for f, s in zip(sel_feats, scores)], key=lambda x: x[1], reverse=True)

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
        base_entries = [e for e in entries if e["meta"]["model"] not in ["Voting", "Stacking"]]
        return base_entries

def best_per_model(entries: List[dict], set_name="test", metric="Average Score") -> List[dict]:
    best = {}

    for e in entries:
        m = e["meta"]["model"]
        s = e.get("metrics", {}).get(set_name, {}).get(metric)
        if s is None: continue
        if m not in best or s > best[m][0]: best[m] = (s, e)
    return [b[1] for b in best.values()]

def select_top_n_models(best: List[dict], n: int, metric = "Average Score") -> Tuple[List[dict], str, str]:
    best_sorted = sorted(best, key=lambda e: e["metrics"]["test"][metric], reverse=True)
    take = best_sorted[:max(1, n)]
    top_models = [e["meta"]["model"] for e in take]
    tuned_params = {e["meta"]["model"]: e.get("tuned_params", {}).get("classifier", {}) for e in take}
    return top_models, tuned_params
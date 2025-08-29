from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from nb_classification.imputation.knn_imputer import GowerKNNImputer
from nb_classification.imputation.mice_imputer import MICEImputer
from nb_classification.imputation.imputation_eval_utils import create_missing_pattern, \
    evaluate_imputation_data
from nb_classification.settings.settings import RANDOM_STATE
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()


def _to_numpy_dfaware(x) -> Tuple[np.ndarray, Dict]:
    if isinstance(x, pd.DataFrame):
        return x.to_numpy(dtype=float), {"columns": list(x.columns), "index": x.index, "is_df": True}
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr, {"is_df": False}


def _from_numpy_dfaware(arr: np.ndarray, meta: Dict):
    if meta.get("is_df"):
        return pd.DataFrame(arr, index=meta["index"], columns=meta["columns"])
    return arr


def _cat_mask_from_var_types(var_types: List[str]) -> np.ndarray:
    return np.array([t in ("nominal", "binary") for t in var_types], dtype=bool)

def _ordinal_mask_from_types(var_types: list[str]) -> np.ndarray:
    return np.array([t == "ordinal" for t in var_types], dtype=bool)


def _mice_methods_from_types(var_types: List[str]) -> List[str]:
    map_ = {"numeric": "pmm", "nominal": "polyreg", "binary": "logreg", "ordinal": "rf"}
    return [map_.get(t, "pmm") for t in var_types]


@dataclass
class EvalConfig:
    n_iter: int = 5
    missing_rate: float = 0.1
    mechanism: str = "mcar"
    random_state: Optional[int] = RANDOM_STATE


class ImputationEngine:
    """Orchestrates imputation, evaluation, model selection, and saving outputs."""

    def __init__(
        self,
        original_data: Union[pd.DataFrame, np.ndarray],
        var_types: List[str],
        output_dir: Union[str, Path] = "./imputation_outputs",
        random_state: Optional[int] = RANDOM_STATE,
    ) -> None:
        self.X, self._meta = _to_numpy_dfaware(original_data)
        self.var_types = list(var_types)
        if len(self.var_types) != self.X.shape[1]:
            raise ValueError("Length of var_types must equal number of columns.")
        self.output_dir = Path(output_dir); self.output_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.eval_results_: Optional[pd.DataFrame] = None
        self.eval_results_path_: Optional[str] = None
        logger.info("ImputationEngine initialized with shape=%s", self.X.shape)

    def _build_imputer(self, method: str, **kwargs):
        if method.lower() in {"knn","gower_knn","gower"}:
            cat_mask = _cat_mask_from_var_types(self.var_types)
            ord_mask = _ordinal_mask_from_types(self.var_types)
            return GowerKNNImputer(cat_features=cat_mask, ordinal_features=ord_mask, **kwargs)
        if method.lower() == "mice":
            methods = _mice_methods_from_types(self.var_types)
            return MICEImputer(methods=methods, **kwargs)
        raise ValueError(f"Unknown imputation method: {method}")

    def impute(
        self,
        imputation_method: str,
        save_csv: bool = False,
        filename: Optional[str] = None,
        **imputer_kwargs,
    ) -> Union[pd.DataFrame, np.ndarray]:
        """Impute original data with selected method. Returns imputed dataset."""
        imp = self._build_imputer(imputation_method, **imputer_kwargs)
        X_imp = imp.fit_transform(self.X)
        out = _from_numpy_dfaware(X_imp, self._meta)
        if save_csv:
            name = filename or f"imputed_{imputation_method}.csv"
            path = self.output_dir / name
            (out if isinstance(out, pd.DataFrame) else pd.DataFrame(out)).to_csv(path, index=False)
            logger.info("Saved imputed data to %s", path)
        return out


    def _single_eval(self, method: str, seed: int, cfg: EvalConfig, **imputer_kwargs) -> Dict[str, float]:
        """One Monte-Carlo evaluation run with stratified MCAR for categoricals."""
        Xmiss, mask = create_missing_pattern(
            _from_numpy_dfaware(self.X, self._meta),
            missing_rate=cfg.missing_rate,
            mechanism=cfg.mechanism,
            random_state=seed,
            var_types=self.var_types,
            stratify_categorical=False,
            min_per_class=1,
        )
        imp = self._build_imputer(method, **imputer_kwargs)
        X_imp = imp.fit_transform(Xmiss)
        return evaluate_imputation_data(self.X, X_imp, mask, self.var_types)


    def evaluate_imputers(
        self,
        methods: Iterable[str] = ("gower_knn", "mice"),
        cfg: EvalConfig = EvalConfig(),
        save_csv: bool = True,
        filename: str = "imputation_eval.csv",
        imputer_kwargs: Optional[Dict[str, Dict]] = None,
    ) -> pd.DataFrame:
        """Monte-Carlo evaluation for each method (means & stds over iterations)."""
        rng = np.random.default_rng(cfg.random_state or self.random_state)
        summaries = []
        for method in methods:
            kwargs = (imputer_kwargs or {}).get(method, {})
            records = []
            for _ in range(int(cfg.n_iter)):
                seed = int(rng.integers(0, 2**31 - 1))
                metrics = self._single_eval(method, seed, cfg, **kwargs)
                records.append(metrics)
            df = pd.DataFrame(records)
            mean = df.mean(numeric_only=True).rename(lambda c: f"{c}_mean")
            std = df.std(ddof=0, numeric_only=True).rename(lambda c: f"{c}_std")
            row = pd.concat([mean, std]).to_dict(); row["method"] = method
            summaries.append(row)
            logger.info("Evaluated %s over %d runs.", method, cfg.n_iter)
        res = pd.DataFrame(summaries).set_index("method").reset_index()
        if save_csv:
            path = self.output_dir / filename; res.to_csv(path, index=False)
            self.eval_results_path_ = str(path); logger.info("Saved evaluation to %s", path)
        self.eval_results_ = res
        return res

    def best_imputer(self, metric: str = "gower_mean", larger_is_better: bool = False) -> Tuple[str, Dict]:
        """Return (method, row_dict) of the best method by metric_mean column."""
        if self.eval_results_ is None: raise RuntimeError("Run evaluate_imputers() first.")
        col = f"{metric}_mean"
        if col not in self.eval_results_.columns:
            raise ValueError(f"Metric '{metric}' not found in results.")
        idx = self.eval_results_[col].idxmax() if larger_is_better else self.eval_results_[col].idxmin()
        row = self.eval_results_.iloc[int(idx)]
        return str(row["method"]), row.to_dict()

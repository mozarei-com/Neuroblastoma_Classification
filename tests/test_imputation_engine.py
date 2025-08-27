import os, sys
from pathlib import Path
import numpy as np
import pandas as pd

from nb_classification.settings.settings import BASE_DATA_DIR

from nb_classification.imputation.imputation_engine import ImputationEngine, EvalConfig

def make_synthetic(n=50, p_num=10, p_nom=10, p_ord=5, p_bin=5, seed=42):
    rng = np.random.default_rng(seed)
    X_num = rng.normal(0, 1, size=(n, p_num))
    X_nom = rng.integers(0, 5, size=(n, p_nom))
    X_ord = rng.integers(1, 6, size=(n, p_ord))
    X_bin = rng.integers(0, 2, size=(n, p_bin))
    X = np.column_stack([X_num, X_nom, X_ord, X_bin]).astype(float)

    mask = rng.random(X.shape) < 0.05
    X[mask] = np.nan
    cols = [f"num_{i}" for i in range(p_num)] + \
           [f"nom_{i}" for i in range(p_nom)] + \
           [f"ord_{i}" for i in range(p_ord)] + \
           [f"bin_{i}" for i in range(p_bin)]
    df = pd.DataFrame(X, columns=cols)
    var_types = (["numeric"]*p_num) + (["nominal"]*p_nom) + (["ordinal"]*p_ord) + (["binary"]*p_bin)
    return df, var_types

def main():
    df, var_types = make_synthetic()
    outdir = Path(BASE_DATA_DIR); outdir.mkdir(exist_ok=True)
    engine = ImputationEngine(df, var_types, output_dir=outdir, random_state=123)

    cfg = EvalConfig(n_iter=3, missing_rate=0.2, mechanism="mcar", random_state=7)
    results = engine.evaluate_imputers(methods=("gower_knn","mice"), cfg=cfg, save_csv=True)
    print("Evaluation results:\n", results.head())

    best, row = engine.best_imputer(metric="gower_mean", larger_is_better=False)
    print("Best imputer:", best)

    imputed = engine.impute(best, save_csv=True, filename=f"synthetic_imputed_{best}.csv")
    imp_path = outdir / f"synthetic_imputed_{best}.csv"
    print("Saved imputed dataset to:", imp_path)
    print("Saved evaluation CSV to:", engine.eval_results_path_)

if __name__ == "__main__":
    main()

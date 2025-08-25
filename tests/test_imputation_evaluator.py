# test_imputation_evaluator.py
import numpy as np
import pandas as pd
from nb_classification.imputation.imputation_evaluator import evaluate_imputation

def make_synthetic(n=50, seed=7):
    rng = np.random.default_rng(seed)
    # Numeric (3 cols)
    num = rng.normal(loc=[0, 10, -3], scale=[1, 5, 2], size=(n, 3))
    # Ordinal (2 cols; levels 0..4)
    ord_cols = np.stack([rng.integers(0, 5, n), rng.integers(0, 5, n)], axis=1)
    # Nominal (2 cols; classes 0..3)
    nom_cols = np.stack([rng.integers(0, 4, n), rng.integers(0, 4, n)], axis=1)
    # Binary (2 cols; 0/1)
    bin_cols = rng.integers(0, 2, size=(n, 2))
    X = np.concatenate([num, ord_cols, nom_cols, bin_cols], axis=1)
    cols = [f"num{i}" for i in range(3)] + [f"ord{i}" for i in range(2)] + \
           [f"nom{i}" for i in range(2)] + [f"bin{i}" for i in range(2)]
    df = pd.DataFrame(X, columns=cols)

    # Generate a mask (20% missing at random)
    mask = rng.random(df.shape) < 0.20

    # Create an "imputed" version with some noise/errors ONLY at masked cells
    imp = df.copy()
    # numeric: add noise
    for c in ["num0", "num1", "num2"]:
        noise = rng.normal(0, 0.5, n)
        imp.loc[mask[:, imp.columns.get_loc(c)], c] = df.loc[mask[:, imp.columns.get_loc(c)], c] + noise[mask[:, imp.columns.get_loc(c)]]
    # ordinal/nominal: flip to a random allowed class (simulate some mistakes)
    def flip_to_other(v, k):  # not guaranteed different, OK for test
        return int(rng.integers(0, k))
    for c, k in [("ord0", 5), ("ord1", 5), ("nom0", 4), ("nom1", 4)]:
        idx = mask[:, imp.columns.get_loc(c)]
        imp.loc[idx, c] = [flip_to_other(v, k) for v in df.loc[idx, c]]

    # binary: flip with prob 0.2 on masked positions
    for c in ["bin0", "bin1"]:
        j = imp.columns.get_loc(c)
        idx = mask[:, j]
        flips = (rng.random(np.sum(idx)) < 0.2).astype(int)
        imp.loc[idx, c] = (imp.loc[idx, c].astype(int).values ^ flips)

    var_types = {
        "num0": "numeric", "num1": "numeric", "num2": "numeric",
        "ord0": "ordinal", "ord1": "ordinal",
        "nom0": "nominal", "nom1": "nominal",
        "bin0": "binary", "bin1": "binary",
    }

    return df, imp, var_types, mask

if __name__ == "__main__":
    original, imputed, var_types, mask = make_synthetic()
    scores = evaluate_imputation(original, imputed, var_types, mask=mask, log_details=False)
    print("Evaluation metrics (averaged across applicable columns):")
    for k, v in scores.items():
        print(f"  {k:>12}: {v:.4f}" if np.isfinite(v) else f"  {k:>12}: nan")

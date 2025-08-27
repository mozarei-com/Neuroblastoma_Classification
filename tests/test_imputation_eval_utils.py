import numpy as np, pandas as pd
from nb_classification.imputation.imputation_eval_utils import create_missing_pattern, \
    evaluate_imputation_data

def make_data(n=50, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "num1": rng.normal(0,1,n),
        "num2": rng.uniform(-3,3,n),
        "ord1": rng.integers(0,5,n),
        "nom1": rng.integers(0,4,n),
        "bin1": rng.integers(0,2,n),
    })
    df.loc[rng.choice(n, size=5, replace=False), "num1"] = np.nan
    return df, ["numeric","numeric","ordinal","nominal","binary"]

def simple_imputer(df, mask, var_types):
    rng = np.random.default_rng(0)
    imp = df.copy(deep=True)
    for j, t in enumerate(var_types):
        m = mask[:, j]
        if not m.any(): continue
        col = df.iloc[:, j]
        if t == "numeric":
            val = float(np.nanmean(col.values))
            imp.iloc[m, j] = val + rng.normal(0, 0.05, m.sum())
        else:
            vals, counts = np.unique(col.dropna().values, return_counts=True)
            imp.iloc[m, j] = vals[np.argmax(counts)] if len(vals) else 0
    return imp

def main():
    df, var_types = make_data()
    for mech in ["mcar","mar","mnar","block","monotone"]:
        df_miss, mask = create_missing_pattern(df, missing_rate=0.25, mechanism=mech, random_state=123)
        assert np.all(mask <= ~pd.isna(df.values))
        imp = simple_imputer(df, mask, var_types)
        metrics = evaluate_imputation_data(df, imp, mask, var_types)
        print(mech, "→ masked:", int(mask.sum()), "gower_mean:", round(metrics["gower_mean"], 3))

if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
from nb_classification.imputation.mice_imputer import MICEImputer

rng = np.random.RandomState(42)

# ---- Create synthetic data ----
N = 160
# Numeric
age = rng.normal(50, 10, size=N)
chol = rng.normal(200, 30, size=N)
# Binary (encoded 0/1)
hyp = (rng.rand(N) < 0.35).astype(int)
# Ordered categorical 0<1<2
pain = rng.choice([0, 1, 2], size=N, p=[0.5, 0.3, 0.2])
# Unordered categorical with 4 levels (0..3)
color = rng.randint(0, 4, size=N)

X = pd.DataFrame({
    "age": age,
    "chol": chol,
    "hyp": hyp,
    "pain": pain,
    "color": color,
})

# ---- Inject missingness ----
for col, pct in {"age": 0.15, "chol": 0.2, "hyp": 0.1, "pain": 0.2, "color": 0.25}.items():
    mask = rng.rand(N) < pct
    X.loc[mask, col] = np.nan

# ---- Specify methods per column ----
methods = [
    "pmm",       # age -> numeric
    "rf",        # chol -> numeric via RF
    "logreg",    # hyp -> binary logistic
    "polr",      # pain -> ordered
    "polyreg",   # color -> unordered multinomial
]

# ---- Fit & transform ----
imp = MICEImputer(methods=methods, max_iter=8, random_state=7, k_pmm=5, verbose=1)
X_imp = imp.fit_transform(X)

# ---- Checks ----
assert not np.isnan(X_imp.values).any(), "Imputed data still contains NaNs!"

# Sanity: categorical ranges intact
assert set(np.unique(X_imp["hyp"])) <= {0, 1}
assert set(np.unique(X_imp["pain"])) <= {0, 1, 2}
assert set(np.unique(X_imp["color"])) <= {0, 1, 2, 3}

print("Imputation complete. Sample of imputed dataset:\n", X_imp.head())
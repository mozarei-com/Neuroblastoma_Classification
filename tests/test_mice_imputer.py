import numpy as np
import pandas as pd
from nb_classification.imputation.mice_imputer import MICEImputer

rng = np.random.RandomState(42)


N = 160

age = rng.normal(50, 10, size=N)
chol = rng.normal(200, 30, size=N)

hyp = (rng.rand(N) < 0.35).astype(int)

pain = rng.choice([0, 1, 2], size=N, p=[0.5, 0.3, 0.2])

color = rng.randint(0, 4, size=N)

X = pd.DataFrame({
    "age": age,
    "chol": chol,
    "hyp": hyp,
    "pain": pain,
    "color": color,
})


for col, pct in {"age": 0.15, "chol": 0.2, "hyp": 0.1, "pain": 0.2, "color": 0.25}.items():
    mask = rng.rand(N) < pct
    X.loc[mask, col] = np.nan


methods = [
    "pmm",       # age -> numeric
    "rf",        # chol -> numeric via RF
    "logreg",    # hyp -> binary logistic
    "polr",      # pain -> ordered
    "polyreg",   # color -> unordered multinomial
]


imp = MICEImputer(methods=methods, max_iter=8, random_state=7, k_pmm=5, verbose=1)
X_imp = imp.fit_transform(X)


assert not np.isnan(X_imp.values).any(), "Imputed data still contains NaNs!"
assert set(np.unique(X_imp["hyp"])) <= {0, 1}
assert set(np.unique(X_imp["pain"])) <= {0, 1, 2}
assert set(np.unique(X_imp["color"])) <= {0, 1, 2, 3}

print("Imputation complete. Sample of imputed dataset:\n", X_imp.head())
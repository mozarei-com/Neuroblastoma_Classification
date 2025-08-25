# test_gower_knn_imputer.py
import numpy as np
from nb_classification.imputation.knn_imputer import GowerKNNImputer

def _make_mixed(n=160, p_num=15, p_cat=15, seed=0):
    rng = np.random.default_rng(seed)
    # Numeric: correlated + noise
    Xnum = rng.normal(size=(n, p_num))
    Xnum += rng.normal(scale=0.5, size=(n, 1))  # add shared component
    # Categorical: small cardinality integers
    cats = []
    for j in range(p_cat):
        k = rng.integers(3, 8)  # 3..7 categories
        cats.append(rng.integers(0, k, size=(n, 1)))
    Xcat = np.hstack(cats).astype(float)  # float to allow NaNs
    X = np.hstack([Xnum, Xcat])
    # Inject missingness (MCAR-ish)
    miss_mask = rng.uniform(size=X.shape) < 0.12
    X[miss_mask] = np.nan
    return X, np.r_[np.zeros(p_num, dtype=bool), np.ones(p_cat, dtype=bool)]

def _make_pure_cat(n=120, p=8, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 5, size=(n, p)).astype(float)
    X[rng.uniform(size=X.shape) < 0.2] = np.nan
    return X

def test_fit_transform_mixed():
    X, cat_mask = _make_mixed()
    imputer = GowerKNNImputer(n_neighbors=5, cat_features=cat_mask, verbose=1)
    X_imp = imputer.fit_transform(X)
    assert X_imp.shape == X.shape
    # Columns with at least one observed value should end up with no NaNs
    for j in range(X.shape[1]):
        if np.any(~np.isnan(X[:, j])):
            assert not np.any(np.isnan(X_imp[:, j]))

def test_transform_new_data():
    X, cat_mask = _make_mixed(seed=42)
    imputer = GowerKNNImputer(n_neighbors=7, cat_features=cat_mask)
    imputer.fit(X)
    # New "test" data with missingness
    X_new = X.copy()
    X_new[X_new.shape[0]//3: X_new.shape[0]//3 + 10, 0] = np.nan
    X_new[5:15, -1] = np.nan
    X_imp = imputer.transform(X_new)
    assert X_imp.shape == X_new.shape
    assert not np.any(np.isnan(X_imp[5:15, -1]))

def test_pure_categorical():
    X = _make_pure_cat()
    imputer = GowerKNNImputer(n_neighbors=3, cat_features=np.ones(X.shape[1], dtype=bool))
    X_imp = imputer.fit_transform(X)
    assert not np.any(np.isnan(X_imp))

if __name__ == "__main__":
    test_fit_transform_mixed()
    test_transform_new_data()
    test_pure_categorical()
    print("All tests passed ✅")

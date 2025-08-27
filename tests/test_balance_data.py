import numpy as np
import pandas as pd
from collections import Counter

from nb_classification.data_handler.balance_data import balance_data

def _make_mixed_dataset(n_samples=50, random_state=42):
    rng = np.random.default_rng(random_state)

    num = rng.normal(size=(n_samples, 10))
    nominal = rng.integers(0, 5, size=(n_samples, 10))
    ordinal = rng.integers(0, 4, size=(n_samples, 5))
    binary = rng.integers(0, 2, size=(n_samples, 5))
    X = np.hstack([num, nominal, ordinal, binary]).astype(float)
    var_types = (["numeric"] * 10) + (["nominal"] * 10) + (["ordinal"] * 5) + (["binary"] * 5)

    y = np.array([0] * 38 + [1] * 12)
    rng.shuffle(y)

    cols = [f"num_{i}" for i in range(10)] + \
           [f"nom_{i}" for i in range(10)] + \
           [f"ord_{i}" for i in range(5)] + \
           [f"bin_{i}" for i in range(5)]
    X_df = pd.DataFrame(X, columns=cols)
    return X_df, pd.Series(y, name="target"), var_types

def _make_pure_categorical(n_samples=40, random_state=0):
    rng = np.random.default_rng(random_state)

    nominal = rng.integers(0, 4, size=(n_samples, 8))
    binary = rng.integers(0, 2, size=(n_samples, 4))
    X = np.hstack([nominal, binary])
    var_types = ["nominal"] * 8 + ["binary"] * 4

    # Imbalanced 2-class
    y = np.array([0] * 30 + [1] * 10)
    rng.shuffle(y)

    cols = [f"nom_{i}" for i in range(8)] + [f"bin_{i}" for i in range(4)]
    X_df = pd.DataFrame(X, columns=cols)
    return X_df, pd.Series(y, name="target"), var_types

def _check_balanced(y_before, y_after):
    before = Counter(y_before)
    after = Counter(y_after)
    print("Before:", before)
    print("After :", after)
    assert len(after) == len(before)
    assert len(set(after.values())) == 1, "Classes are not equally represented after resampling."

def test_mixed():
    X, y, var_types = _make_mixed_dataset()
    Xb, yb = balance_data(X, y, var_types, random_state=7)
    assert Xb.shape[0] == yb.shape[0]
    _check_balanced(y, yb)
    print("Mixed dataset balanced shape:", Xb.shape)

def test_pure_categorical():
    X, y, var_types = _make_pure_categorical()
    Xb, yb = balance_data(X, y, var_types, random_state=13)
    assert Xb.shape[0] == yb.shape[0]
    _check_balanced(y, yb)
    print("Purely categorical balanced shape:", Xb.shape)

if __name__ == "__main__":
    test_mixed()
    test_pure_categorical()
    print("All tests passed.")

import numpy as np
import pandas as pd
from collections import Counter
from typing import Iterable, List, Sequence, Tuple, Union, Optional

from nb_classification.data_handler.balance_data import balance_data_smotenc, _indices_for
from nb_classification.utils.logging_setup import get_logger
logger = get_logger()

ArrayLike = Union["pd.DataFrame", "pd.Series", np.ndarray, Sequence]

def _make_mixed_dataset(
    n_samples: int = 50, random_state: int = 0
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(random_state)

    num = rng.normal(0, 1, size=(n_samples, 10))
    nom = rng.integers(0, 4, size=(n_samples, 10))
    ord_ = rng.integers(1, 6, size=(n_samples, 5))
    bin_ = rng.integers(0, 2, size=(n_samples, 5))

    X = np.concatenate([num, nom, ord_, bin_], axis=1)
    var_types = (["numeric"] * 10) + (["nominal"] * 10) + (["ordinal"] * 5) + (["binary"] * 5)

    y = np.array([1] * 5 + [0] * (n_samples - 5))
    rng.shuffle(y)
    return X, y, var_types


def _make_pure_categorical(n_samples: int = 60, random_state: int = 1) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(random_state)
    nom = rng.integers(0, 5, size=(n_samples, 6))
    bin_ = rng.integers(0, 2, size=(n_samples, 4))
    ord_ = rng.integers(0, 4, size=(n_samples, 3))
    X = np.concatenate([nom, bin_, ord_], axis=1)
    var_types = (["nominal"] * 6) + (["binary"] * 4) + (["ordinal"] * 3)
    y = np.array([2] * 2 + [1] * 18 + [0] * 40)
    rng.shuffle(y)
    return X, y, var_types


def _assert_balanced(y_before: ArrayLike, y_after: ArrayLike) -> None:
    yb = y_before if isinstance(y_before, np.ndarray) else np.asarray(y_before)
    ya = y_after if isinstance(y_after, np.ndarray) else np.asarray(y_after)
    cb, ca = Counter(yb), Counter(ya)
    target = max(cb.values())
    assert all(v == target for v in ca.values()), f"Unbalanced result: {ca} (expected all == {target})"


def _run_tests() -> None:
    logger.info("Test 1: mixed dataset, high-dim/low-sample")
    X, y, var_types = _make_mixed_dataset(n_samples=50, random_state=42)
    Xb, yb = balance_data_smotenc(X, y, var_types, random_state=7)
    _assert_balanced(y, yb)
    ord_cols = _indices_for(var_types, {"ordinal"})
    for j in ord_cols:
        assert np.allclose(Xb[:, j], np.rint(Xb[:, j]))
        assert Xb[:, j].min() >= X[:, j].min() and Xb[:, j].max() <= X[:, j].max()

    logger.info("Test 2: purely categorical dataset (multi-class)")
    Xc, yc, vt2 = _make_pure_categorical()
    Xcb, ycb = balance_data_smotenc(Xc, yc, vt2, random_state=0)
    _assert_balanced(yc, ycb)
    cat_cols = _indices_for(vt2, {"nominal", "binary"})
    assert all(np.issubdtype(Xcb[:, j].dtype, np.integer) for j in cat_cols)

    logger.info("Test 3: passthrough=True returns unchanged")
    Xp, yp, vtp = _make_mixed_dataset(n_samples=40, random_state=4)
    Xpp, ypp = balance_data_smotenc(Xp, yp, vtp, passthrough=True)
    assert np.shares_memory(Xp, Xpp) or np.array_equal(Xp, Xpp)
    assert np.shares_memory(yp, ypp) or np.array_equal(yp, ypp)

    logger.info("Test 4: minority count < 2 -> safe no-op")
    Xs, ys, vts = _make_mixed_dataset(n_samples=30, random_state=9)
    ys[:] = 0
    ys[0] = 1
    Xs2, ys2 = balance_data_smotenc(Xs, ys, vts, random_state=3)
    assert np.array_equal(ys, ys2), "Expected no change when minority<2."

    logger.info("All tests passed ✅")

if __name__ == "__main__":
    _run_tests()

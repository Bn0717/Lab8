import warnings

import numpy as np
import pytest

from arrays import zscore_rows


def test_zscore_rows_mean_zero_std_one():
    x=np.array([[1.0, 4.0, 9.0, 16.0], [10.0, 20.0, 30.0, 40.0], [3.0, 1.0, 2.0, 7.0]])
    z=zscore_rows(x)
    assert z.mean(axis=1)==pytest.approx([0.0, 0.0, 0.0])
    assert z.std(axis=1)==pytest.approx([1.0, 1.0, 1.0])


def test_zscore_rows_constant_row_is_zero_without_warning():
    x=np.array([[7, 7, 7, 7], [0, 0, 0, 0], [1, 2, 3, 4]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z=zscore_rows(x)
    assert z[0].tolist()==[0.0, 0.0, 0.0, 0.0]
    assert z[1].tolist()==[0.0, 0.0, 0.0, 0.0]
    assert np.all(np.isfinite(z))


def test_zscore_rows_keeps_shape_and_input():
    x=np.array([[1, 2, 3], [4, 6, 8]])
    before=x.copy()
    z=zscore_rows(x)
    assert z.shape==x.shape
    assert z.dtype==float
    assert np.array_equal(x, before)

"""Check the published example triangles and their loaders."""

import numpy as np
import pytest

from reserving.data import NegativeIncrementalPaymentsWarning
from reserving.data.example_triangles import load_genins_triangle, load_raa_triangle


def test_genins_triangle() -> None:
    triangle = load_genins_triangle()
    cumulative_payments = triangle.cumulative_payments

    assert cumulative_payments.shape == (10, 10)
    np.testing.assert_array_equal(
        cumulative_payments[0],
        [
            357848,
            1124788,
            1735330,
            2218270,
            2745596,
            3319994,
            3466336,
            3606286,
            3833515,
            3901463,
        ],
    )
    np.testing.assert_array_equal(cumulative_payments[-1], [344014] + [np.nan] * 9)
    assert np.count_nonzero(~np.isnan(cumulative_payments)) == 55


def test_raa_triangle() -> None:
    # Preserve the source's negative increment and the Triangle warning.
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()

    incremental_payments = triangle.to_incremental().to_numpy()

    assert triangle.cumulative_payments.shape == (10, 10)
    np.testing.assert_array_equal(
        incremental_payments[0],
        [5012, 3257, 2638, 898, 1734, 2642, 1828, 599, 54, 172],
    )
    np.testing.assert_array_equal(incremental_payments[-1], [2063] + [np.nan] * 9)
    assert incremental_payments[1, 6] == -103
    assert np.count_nonzero(~np.isnan(incremental_payments)) == 55

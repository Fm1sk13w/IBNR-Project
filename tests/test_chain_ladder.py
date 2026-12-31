"""Compare chain-ladder results with the two published examples."""

import numpy as np
import pytest

from reserving.data import NegativeIncrementalPaymentsWarning
from reserving.data.example_triangles import load_genins_triangle, load_raa_triangle
from reserving.models.chain_ladder import ChainLadder


def test_genins_chain_ladder() -> None:
    """Reproduce Mack (1993), Tables 1 and 2, using the no-tail default."""
    estimate = ChainLadder().estimate(load_genins_triangle())
    development_factors = estimate.development_factors
    assert development_factors is not None

    # The first three factors have two decimal places; the others have three.
    np.testing.assert_allclose(
        development_factors[:3], [3.49, 1.75, 1.46], atol=0.005, rtol=0
    )
    np.testing.assert_allclose(
        development_factors[3:],
        [1.174, 1.104, 1.086, 1.054, 1.077, 1.018],
        atol=0.0005,
        rtol=0,
    )

    # Mack reports reserves in thousands, rounded to the nearest thousand.
    np.testing.assert_allclose(
        estimate.reserves / 1000,
        [0, 95, 470, 710, 985, 1419, 2178, 3920, 4279, 4626],
        atol=0.5,
        rtol=0,
    )
    assert estimate.total_reserve / 1000 == pytest.approx(18681, abs=0.5, rel=0)


def test_raa_chain_ladder() -> None:
    """Reproduce England and Verrall (2002), Tables 12 and 13."""
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()

    estimate = ChainLadder().estimate(triangle)
    development_factors = estimate.development_factors
    assert development_factors is not None

    np.testing.assert_allclose(
        development_factors,
        [2.999, 1.624, 1.271, 1.172, 1.113, 1.042, 1.033, 1.017, 1.009],
        atol=0.0005,
        rtol=0,
    )
    np.testing.assert_allclose(
        estimate.reserves,
        [0, 154, 617, 1636, 2747, 3649, 5435, 10907, 10650, 16339],
        atol=0.5,
        rtol=0,
    )
    assert estimate.total_reserve == pytest.approx(52135, abs=0.5, rel=0)

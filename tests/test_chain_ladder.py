"""Tests for the deterministic chain-ladder reserving method."""

import numpy as np
import pytest

from reserving.data import NegativeIncrementalPaymentsWarning, Triangle
from reserving.data.example_triangles import load_genins_triangle, load_raa_triangle
from reserving.models.base import (
    ReserveEstimate,
    ReservingMethod,
    estimates_to_dataframe,
)
from reserving.models.chain_ladder import (
    ChainLadder,
    complete_cumulative_payments,
    compute_reserves,
    compute_total_reserve,
    compute_ultimate_claims,
    estimate_development_factors,
)

NAN = np.nan

HAND_CHECKED_CUMULATIVE_PAYMENTS = [
    [100.0, 150.0, 175.0],
    [110.0, 168.0, NAN],
    [120.0, NAN, NAN],
]


def test_hand_checked_three_by_three_example() -> None:
    triangle = Triangle.from_cumulative(
        HAND_CHECKED_CUMULATIVE_PAYMENTS,
        accident_years=[2021, 2022, 2023],
    )
    # Exact factors: f_1 = (150 + 168) / (100 + 110) = 53/35, f_2 = 175 / 150 = 7/6.
    expected_factors = np.array([53.0 / 35.0, 7.0 / 6.0])
    expected_completed = np.array(
        [
            [100.0, 150.0, 175.0],
            [110.0, 168.0, 196.0],
            [120.0, 120.0 * 53.0 / 35.0, 212.0],
        ]
    )
    expected_ultimates = np.array([175.0, 196.0, 212.0])
    expected_reserves = np.array([0.0, 28.0, 92.0])

    np.testing.assert_allclose(estimate_development_factors(triangle), expected_factors)
    np.testing.assert_allclose(
        complete_cumulative_payments(triangle), expected_completed
    )
    np.testing.assert_allclose(compute_ultimate_claims(triangle), expected_ultimates)
    np.testing.assert_allclose(compute_reserves(triangle), expected_reserves)
    assert compute_total_reserve(triangle) == pytest.approx(120.0)

    method: ReservingMethod = ChainLadder()
    estimate = method.estimate(triangle)

    assert isinstance(estimate, ReserveEstimate)
    assert estimate.method_name == "Chain-ladder"
    assert estimate.accident_years == (2021, 2022, 2023)
    assert estimate.development_factors is not None
    assert estimate.completed_cumulative_payments is not None
    np.testing.assert_allclose(estimate.development_factors, expected_factors)
    np.testing.assert_allclose(
        estimate.completed_cumulative_payments, expected_completed
    )
    np.testing.assert_allclose(estimate.ultimate_claims, expected_ultimates)
    np.testing.assert_allclose(estimate.reserves, expected_reserves)
    assert estimate.total_reserve == pytest.approx(120.0)
    assert estimate.prediction_errors is None
    assert estimate.total_prediction_error is None
    assert estimate.simulated_total_reserves is None

    # The completed triangle is accessible and protected against mutation.
    with pytest.raises(ValueError, match="read-only"):
        estimate.completed_cumulative_payments[0, 0] = -1.0

    comparison_table = estimates_to_dataframe(estimate)
    assert len(comparison_table) == 4
    assert comparison_table.loc[3, "accident_year"] == "Total"
    assert comparison_table.loc[3, "reserves"] == pytest.approx(120.0)


def test_genins_reproduces_mack_1993_tables_1_and_2() -> None:
    """Reproduce development factors and reserves from Mack (1993), pp. 221."""
    triangle = load_genins_triangle()
    estimate = ChainLadder().estimate(triangle)

    assert estimate.development_factors is not None
    # Mack reports the first three factors to 2 decimals and the remaining six to 3.
    np.testing.assert_array_equal(
        np.round(estimate.development_factors[:3], 2),
        [3.49, 1.75, 1.46],
    )
    np.testing.assert_array_equal(
        np.round(estimate.development_factors[3:], 3),
        [1.174, 1.104, 1.086, 1.054, 1.077, 1.018],
    )

    published_reserves_in_thousands = np.array(
        [0, 95, 470, 710, 985, 1419, 2178, 3920, 4279, 4626]
    )
    np.testing.assert_array_equal(
        np.rint(estimate.reserves / 1000.0),
        published_reserves_in_thousands,
    )
    assert round(estimate.total_reserve / 1000.0) == 18_681


def test_raa_reproduces_england_and_verrall_2002_table_1() -> None:
    """Reproduce development factors and reserves from E&V (2002), Table 1."""
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()

    estimate = ChainLadder().estimate(triangle)

    assert estimate.development_factors is not None
    published_factors = np.array(
        [2.999, 1.624, 1.271, 1.172, 1.113, 1.042, 1.033, 1.017, 1.009]
    )
    np.testing.assert_array_equal(
        np.round(estimate.development_factors, 3),
        published_factors,
    )

    published_reserves = np.array(
        [0, 154, 617, 1636, 2747, 3649, 5435, 10907, 10650, 16339]
    )
    np.testing.assert_array_equal(np.rint(estimate.reserves), published_reserves)
    assert round(estimate.total_reserve) == 52_135


def test_tail_factor_extends_ultimate_claims_and_reserves() -> None:
    triangle = Triangle.from_cumulative(HAND_CHECKED_CUMULATIVE_PAYMENTS)
    tail_factor = 1.05

    base_estimate = ChainLadder().estimate(triangle)
    tail_estimate = ChainLadder(tail_factor=tail_factor).estimate(triangle)

    assert tail_estimate.completed_cumulative_payments is not None
    assert base_estimate.completed_cumulative_payments is not None
    # Completed payments through age n are unaffected by development beyond age n.
    np.testing.assert_allclose(
        tail_estimate.completed_cumulative_payments,
        base_estimate.completed_cumulative_payments,
    )

    expected_ultimates = base_estimate.ultimate_claims * tail_factor
    expected_reserves = expected_ultimates - triangle.latest_cumulative_payments
    np.testing.assert_allclose(tail_estimate.ultimate_claims, expected_ultimates)
    np.testing.assert_allclose(tail_estimate.reserves, expected_reserves)
    assert tail_estimate.total_reserve == pytest.approx(
        float(np.sum(expected_reserves))
    )

    # Functional helpers produce identical results with tail_factor.
    np.testing.assert_allclose(
        compute_ultimate_claims(triangle, tail_factor=tail_factor),
        expected_ultimates,
    )
    np.testing.assert_allclose(
        compute_reserves(triangle, tail_factor=tail_factor),
        expected_reserves,
    )
    assert compute_total_reserve(triangle, tail_factor=tail_factor) == pytest.approx(
        tail_estimate.total_reserve
    )


def test_custom_development_factors_override_estimation() -> None:
    triangle = Triangle.from_cumulative(HAND_CHECKED_CUMULATIVE_PAYMENTS)
    custom_factors = [1.5, 1.2]

    completed = complete_cumulative_payments(
        triangle=triangle,
        development_factors=custom_factors,
    )
    expected_completed = np.array(
        [
            [100.0, 150.0, 175.0],
            [110.0, 168.0, 168.0 * 1.2],
            [120.0, 120.0 * 1.5, 120.0 * 1.5 * 1.2],
        ]
    )
    np.testing.assert_allclose(completed, expected_completed)
    np.testing.assert_allclose(
        compute_ultimate_claims(triangle, development_factors=custom_factors),
        expected_completed[:, -1],
    )


def test_zero_column_sum_raises_value_error() -> None:
    triangle = Triangle.from_cumulative([[0.0, 0.0], [0.0, NAN]])

    with pytest.raises(ValueError, match="Cannot estimate development factor"):
        estimate_development_factors(triangle)


@pytest.mark.parametrize("invalid_tail_factor", [0.0, -1.0, np.nan, np.inf, True])
def test_invalid_tail_factor_rejected(invalid_tail_factor: float) -> None:
    with pytest.raises(ValueError, match="tail_factor"):
        ChainLadder(tail_factor=invalid_tail_factor)


@pytest.mark.parametrize(
    "invalid_factors, message",
    [
        ([1.5], "Expected 2 development factors"),
        ([[1.5, 1.2]], "one-dimensional"),
        ([1.5, np.nan], "finite"),
        ([1.5, np.inf], "finite"),
        ([True, False], "booleans"),
    ],
)
def test_invalid_precomputed_development_factors_rejected(
    invalid_factors: object, message: str
) -> None:
    triangle = Triangle.from_cumulative(HAND_CHECKED_CUMULATIVE_PAYMENTS)

    with pytest.raises(ValueError, match=message):
        complete_cumulative_payments(
            triangle=triangle,
            development_factors=invalid_factors,  # type: ignore[arg-type]
        )

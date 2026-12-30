"""Tests for the Bornhuetter-Ferguson reserving method."""

import numpy as np
import pytest

from reserving.data import NegativeIncrementalPaymentsWarning, Triangle
from reserving.data.example_triangles import load_genins_triangle, load_raa_triangle
from reserving.models.base import (
    ReserveEstimate,
    ReservingMethod,
    estimates_to_dataframe,
)
from reserving.models.bornhuetter_ferguson import (
    BornhuetterFerguson,
    compute_expected_paid_proportions,
    expected_ultimate_claims_from_premium,
)

NAN = np.nan

HAND_CHECKED_CUMULATIVE_PAYMENTS = [
    [100.0, 150.0, 175.0],
    [110.0, 168.0, NAN],
    [120.0, NAN, NAN],
]


def _chain_ladder_ultimate_claims(triangle: Triangle) -> np.ndarray:
    """Compute chain-ladder ultimate claims directly for benchmark priors."""
    cumulative_payments = triangle.cumulative_payments
    number_of_development_ages = triangle.number_of_development_ages
    development_factors = np.array(
        [
            np.sum(
                cumulative_payments[
                    : number_of_development_ages - 1 - development_age_index,
                    development_age_index + 1,
                ]
            )
            / np.sum(
                cumulative_payments[
                    : number_of_development_ages - 1 - development_age_index,
                    development_age_index,
                ]
            )
            for development_age_index in range(number_of_development_ages - 1)
        ],
        dtype=float,
    )
    expected_paid_proportions = compute_expected_paid_proportions(development_factors)
    return triangle.latest_cumulative_payments / expected_paid_proportions


def test_hand_checked_three_by_three_example() -> None:
    triangle = Triangle.from_cumulative(
        HAND_CHECKED_CUMULATIVE_PAYMENTS,
        accident_years=[2021, 2022, 2023],
    )
    # Exact factors: f_1 = (150 + 168) / (100 + 110) = 53/35, f_2 = 175 / 150 = 7/6.
    # Paid proportions: p = [1, 6/7, 30/53].
    # Chosen priors give exact integer reserves: [0, 30, 115], total = 145.
    expected_ultimate_claims = [180.0, 210.0, 265.0]
    method: ReservingMethod = BornhuetterFerguson(
        expected_ultimate_claims=expected_ultimate_claims
    )

    estimate = method.estimate(triangle)

    assert isinstance(estimate, ReserveEstimate)
    assert estimate.method_name == "Bornhuetter-Ferguson"
    assert estimate.accident_years == (2021, 2022, 2023)
    assert estimate.development_factors is not None
    np.testing.assert_allclose(estimate.development_factors, [53.0 / 35.0, 7.0 / 6.0])
    np.testing.assert_allclose(estimate.reserves, [0.0, 30.0, 115.0])
    np.testing.assert_allclose(estimate.ultimate_claims, [175.0, 198.0, 235.0])
    assert estimate.total_reserve == pytest.approx(145.0)
    assert estimate.prediction_errors is None
    assert estimate.total_prediction_error is None
    assert estimate.simulated_total_reserves is None

    expected_completed_payments = np.array(
        [
            [100.0, 150.0, 175.0],
            [110.0, 168.0, 198.0],
            [120.0, 120.0 + 265.0 * (6.0 / 7.0 - 30.0 / 53.0), 235.0],
        ]
    )
    assert estimate.completed_cumulative_payments is not None
    np.testing.assert_allclose(
        estimate.completed_cumulative_payments, expected_completed_payments
    )

    comparison_table = estimates_to_dataframe(estimate)
    assert len(comparison_table) == 4
    assert comparison_table.loc[3, "accident_year"] == "Total"
    assert comparison_table.loc[3, "reserves"] == pytest.approx(145.0)


def test_raa_reproduces_england_and_verrall_table_31() -> None:
    """Reproduce Table 31 of England and Verrall (2002), p. 493."""
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()

    # England and Verrall (Section 7.11.9, Table 31) keep the chain-ladder
    # ultimate for accident years 1..9 and set the prior for year 10 to 16,000.
    prior_expected_ultimate_claims = _chain_ladder_ultimate_claims(triangle)
    prior_expected_ultimate_claims[-1] = 16_000.0

    estimate = BornhuetterFerguson(
        expected_ultimate_claims=prior_expected_ultimate_claims
    ).estimate(triangle)

    published_reserves = np.array(
        [0, 154, 617, 1636, 2747, 3649, 5435, 10907, 10650, 14206]
    )
    np.testing.assert_array_equal(np.rint(estimate.reserves), published_reserves)
    assert round(float(estimate.reserves[-1])) == 14_206
    assert round(estimate.total_reserve) == 50_002


def test_chain_ladder_prior_reproduces_genins_chain_ladder_reserves() -> None:
    """Using chain-ladder ultimates as priors reproduces chain-ladder reserves."""
    triangle = load_genins_triangle()
    chain_ladder_ultimates = _chain_ladder_ultimate_claims(triangle)

    estimate = BornhuetterFerguson(
        expected_ultimate_claims=chain_ladder_ultimates
    ).estimate(triangle)

    # Published reserves in thousands from Mack (1993), Table 2.
    published_reserves_in_thousands = np.array(
        [0, 95, 470, 710, 985, 1419, 2178, 3920, 4279, 4626]
    )
    np.testing.assert_array_equal(
        np.rint(estimate.reserves / 1000.0), published_reserves_in_thousands
    )
    assert round(estimate.total_reserve / 1000.0) == 18_681
    np.testing.assert_allclose(estimate.ultimate_claims, chain_ladder_ultimates)


def test_tail_factor_scales_paid_proportions_and_adds_tail_reserve() -> None:
    triangle = Triangle.from_cumulative(HAND_CHECKED_CUMULATIVE_PAYMENTS)
    expected_ultimate_claims = np.array([210.0, 210.0, 265.0])
    tail_factor = 1.05

    estimate = BornhuetterFerguson(
        expected_ultimate_claims=expected_ultimate_claims,
        tail_factor=tail_factor,
    ).estimate(triangle)

    expected_proportions = np.array(
        [
            1.0 / tail_factor,
            1.0 / ((7.0 / 6.0) * tail_factor),
            1.0 / ((53.0 / 30.0) * tail_factor),
        ]
    )
    expected_reserves = expected_ultimate_claims * (1.0 - expected_proportions)

    np.testing.assert_allclose(estimate.reserves, expected_reserves)
    np.testing.assert_allclose(
        estimate.ultimate_claims,
        triangle.latest_cumulative_payments + expected_reserves,
    )
    assert estimate.total_reserve == pytest.approx(float(np.sum(expected_reserves)))

    # Completed cumulative payments run through the last observed age (before tail).
    assert estimate.completed_cumulative_payments is not None
    tail_reserve_per_year = expected_ultimate_claims * (1.0 - 1.0 / tail_factor)
    np.testing.assert_allclose(
        estimate.ultimate_claims - estimate.completed_cumulative_payments[:, -1],
        tail_reserve_per_year,
    )


def test_expected_ultimate_claims_from_premium_scalar_and_vector() -> None:
    earned_premiums = [1000.0, 1200.0, 1500.0]

    scalar_result = expected_ultimate_claims_from_premium(
        earned_premiums=earned_premiums,
        assumed_loss_ratio=0.65,
    )
    np.testing.assert_allclose(scalar_result, [650.0, 780.0, 975.0])

    vector_result = expected_ultimate_claims_from_premium(
        earned_premiums=earned_premiums,
        assumed_loss_ratio=[0.60, 0.65, 0.70],
    )
    np.testing.assert_allclose(vector_result, [600.0, 780.0, 1050.0])


def test_from_premium_constructor_matches_direct_prior() -> None:
    triangle = Triangle.from_cumulative(HAND_CHECKED_CUMULATIVE_PAYMENTS)
    earned_premiums = [300.0, 350.0, 400.0]
    assumed_loss_ratio = 0.6

    direct_estimate = BornhuetterFerguson(
        expected_ultimate_claims=expected_ultimate_claims_from_premium(
            earned_premiums=earned_premiums,
            assumed_loss_ratio=assumed_loss_ratio,
        )
    ).estimate(triangle)
    premium_estimate = BornhuetterFerguson.from_premium(
        earned_premiums=earned_premiums,
        assumed_loss_ratio=assumed_loss_ratio,
    ).estimate(triangle)

    np.testing.assert_allclose(premium_estimate.reserves, direct_estimate.reserves)
    np.testing.assert_allclose(
        premium_estimate.ultimate_claims, direct_estimate.ultimate_claims
    )
    assert premium_estimate.total_reserve == pytest.approx(
        direct_estimate.total_reserve
    )


def test_prior_array_is_copied_and_read_only() -> None:
    prior = np.array([180.0, 210.0, 265.0])
    method = BornhuetterFerguson(expected_ultimate_claims=prior)

    prior[0] = 9999.0

    assert method.expected_ultimate_claims[0] == 180.0
    assert method.tail_factor == 1.0
    with pytest.raises(ValueError, match="read-only"):
        method.expected_ultimate_claims[0] = 1.0


def test_mismatched_prior_length_raises_value_error() -> None:
    triangle = Triangle.from_cumulative(HAND_CHECKED_CUMULATIVE_PAYMENTS)
    method = BornhuetterFerguson(expected_ultimate_claims=[180.0, 210.0])

    with pytest.raises(ValueError, match="Expected 3 prior expected ultimate claims"):
        method.estimate(triangle)


@pytest.mark.parametrize(
    "invalid_prior, message",
    [
        ([180.0], "at least 2"),
        ([[180.0, 210.0]], "one-dimensional"),
        ([180.0, -5.0, 265.0], "non-negative"),
        ([180.0, np.nan, 265.0], "finite"),
        ([180.0, np.inf, 265.0], "finite"),
    ],
)
def test_invalid_expected_ultimate_claims_rejected(
    invalid_prior: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        BornhuetterFerguson(expected_ultimate_claims=invalid_prior)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_tail_factor", [0.0, -1.0, np.nan, np.inf, True])
def test_invalid_tail_factor_rejected(invalid_tail_factor: float) -> None:
    with pytest.raises(ValueError, match="tail_factor"):
        BornhuetterFerguson(
            expected_ultimate_claims=[180.0, 210.0, 265.0],
            tail_factor=invalid_tail_factor,
        )


@pytest.mark.parametrize(
    "development_factors, message",
    [
        ([], "at least 1"),
        ([1.2, 0.0], "strictly positive"),
        ([1.2, -0.5], "strictly positive"),
        ([1.2, np.nan], "finite"),
    ],
)
def test_invalid_development_factors_rejected(
    development_factors: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_expected_paid_proportions(development_factors)


@pytest.mark.parametrize(
    "earned_premiums, assumed_loss_ratio, message",
    [
        ([], 0.6, "at least 1"),
        ([-100.0, 200.0], 0.6, "non-negative"),
        ([100.0, 200.0], -0.1, "non-negative"),
        ([100.0, 200.0], [0.6, 0.7, 0.8], "Expected 2 loss ratio"),
        ([100.0, 200.0], np.nan, "finite"),
    ],
)
def test_invalid_premium_helper_inputs_rejected(
    earned_premiums: list[float],
    assumed_loss_ratio: float | list[float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        expected_ultimate_claims_from_premium(earned_premiums, assumed_loss_ratio)


def test_zero_column_sum_in_triangle_raises_value_error() -> None:
    triangle = Triangle.from_cumulative([[0.0, 0.0], [0.0, NAN]])
    method = BornhuetterFerguson(expected_ultimate_claims=[100.0, 100.0])

    with pytest.raises(ValueError, match="Cannot estimate development factor"):
        method.estimate(triangle)

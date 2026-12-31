"""Check individual prediction errors from Mack's model."""

import numpy as np
import pytest

from reserving.data import NegativeIncrementalPaymentsWarning, Triangle
from reserving.data.example_triangles import load_genins_triangle, load_raa_triangle
from reserving.models.chain_ladder import ChainLadder, estimate_development_factors
from reserving.models.mack import (
    Mack,
    calculate_estimation_variance,
    calculate_prediction_errors,
    calculate_process_variance,
    estimate_variance_parameters,
)


def test_genins_mack() -> None:
    """Reproduce Mack (1993), Table 3, with his final-variance extrapolation."""
    estimate = Mack().estimate(load_genins_triangle())
    prediction_errors = estimate.prediction_errors
    assert prediction_errors is not None

    # The oldest accident year has no reserve or prediction error without a tail.
    assert prediction_errors[0] == 0
    relative_prediction_errors = 100 * prediction_errors[1:] / estimate.reserves[1:]
    np.testing.assert_allclose(
        relative_prediction_errors,
        [80, 26, 19, 27, 29, 26, 22, 23, 29],
        atol=0.5,
        rtol=0,
    )


def test_raa_mack() -> None:
    """Reproduce England and Verrall (2002), Table 13."""
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()

    # Table 13 sets the final variance to the component for the step 7 -> 8.
    # Compute that value from the data, not from its rounded printed value.
    development_factors = estimate_development_factors(triangle)
    variance_parameters = estimate_variance_parameters(triangle, development_factors)
    estimate = Mack(last_variance_parameter=float(variance_parameters[-3])).estimate(
        triangle
    )

    prediction_errors = estimate.prediction_errors
    assert prediction_errors is not None
    np.testing.assert_allclose(
        prediction_errors,
        [0, 206, 623, 747, 1469, 2002, 2209, 5358, 6333, 24566],
        atol=0.5,
        rtol=0,
    )


def test_mack_variance_components_small_triangle() -> None:
    """Check the separate variance calculations against a hand calculation."""
    triangle = Triangle.from_cumulative(
        [[100, 140, 168], [100, 160, np.nan], [120, np.nan, np.nan]]
    )
    chain_ladder_estimate = ChainLadder().estimate(triangle)
    development_factors = chain_ladder_estimate.development_factors
    completed_cumulative_payments = chain_ladder_estimate.completed_cumulative_payments
    assert development_factors is not None
    assert completed_cumulative_payments is not None

    # With factors 1.5 and 1.2, the first variance component is 2.0.
    # The second is supplied because the triangle is too small to extrapolate it.
    variance_parameters = estimate_variance_parameters(
        triangle, development_factors, last_variance_parameter=1.0
    )
    np.testing.assert_allclose(variance_parameters, [2.0, 1.0])

    process_variance = calculate_process_variance(
        triangle,
        completed_cumulative_payments,
        development_factors,
        variance_parameters,
    )
    estimation_variance = calculate_estimation_variance(
        triangle,
        completed_cumulative_payments,
        development_factors,
        variance_parameters,
    )
    # Ultimate claims are 168, 192, 216. Observed volume sums are 200 and 140.
    expected_process_variance = np.array([0, 160, 525.6])
    expected_estimation_variance = np.array([0, 1280 / 7, 207.36 + 1620 / 7])
    np.testing.assert_allclose(process_variance, expected_process_variance)
    np.testing.assert_allclose(estimation_variance, expected_estimation_variance)
    np.testing.assert_allclose(
        calculate_prediction_errors(process_variance, estimation_variance),
        np.sqrt(expected_process_variance + expected_estimation_variance),
    )

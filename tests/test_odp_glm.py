"""Tests for the over-dispersed Poisson GLM and its analytic prediction errors."""

import numpy as np
import pytest

from reserving.data import NegativeIncrementalPaymentsWarning, Triangle
from reserving.data.example_triangles import load_genins_triangle, load_raa_triangle
from reserving.models.base import (
    ReserveEstimate,
    ReservingMethod,
    estimates_to_dataframe,
)
from reserving.models.bootstrap import (
    BootstrapChainLadder,
    compute_pearson_residuals,
    estimate_dispersion_parameter,
)
from reserving.models.chain_ladder import ChainLadder
from reserving.models.odp_glm import (
    OverDispersedPoissonFit,
    OverDispersedPoissonGLM,
    compute_dispersion_parameter,
)

NAN = np.nan

EXACT_CHAIN_LADDER_CUMULATIVE_PAYMENTS = [
    [100.0, 200.0, 300.0],
    [150.0, 300.0, NAN],
    [200.0, NAN, NAN],
]


def test_genins_reserves_match_chain_ladder_and_error_matches_bootstrap() -> None:
    """Verify GenIns reserves match chain-ladder and PE is within 10% of bootstrap."""
    triangle = load_genins_triangle()
    chain_ladder_estimate = ChainLadder().estimate(triangle)

    model = OverDispersedPoissonGLM()
    assert model.fitted_model is None
    assert model.dispersion_parameter is None

    method: ReservingMethod = model
    glm_estimate = method.estimate(triangle)

    assert isinstance(glm_estimate, ReserveEstimate)
    assert glm_estimate.method_name == "Over-dispersed Poisson GLM"
    assert glm_estimate.accident_years == triangle.accident_years
    assert model.fitted_model is not None
    assert model.dispersion_parameter is not None
    assert model.dispersion_parameter > 0.0

    # Reserves, ultimates, and completed payments reproduce chain-ladder identically.
    np.testing.assert_allclose(glm_estimate.reserves, chain_ladder_estimate.reserves)
    np.testing.assert_allclose(
        glm_estimate.ultimate_claims, chain_ladder_estimate.ultimate_claims
    )
    assert glm_estimate.total_reserve == pytest.approx(
        chain_ladder_estimate.total_reserve
    )
    assert glm_estimate.completed_cumulative_payments is not None
    assert chain_ladder_estimate.completed_cumulative_payments is not None
    np.testing.assert_allclose(
        glm_estimate.completed_cumulative_payments,
        chain_ladder_estimate.completed_cumulative_payments,
    )

    # Prediction variance equals process variance plus estimation variance.
    assert glm_estimate.process_variance is not None
    assert glm_estimate.estimation_variance is not None
    assert glm_estimate.prediction_errors is not None
    assert glm_estimate.total_process_variance is not None
    assert glm_estimate.total_estimation_variance is not None
    assert glm_estimate.total_prediction_error is not None

    assert glm_estimate.prediction_errors[0] == 0.0
    np.testing.assert_allclose(
        glm_estimate.prediction_errors**2,
        glm_estimate.process_variance + glm_estimate.estimation_variance,
    )
    assert glm_estimate.total_prediction_error**2 == pytest.approx(
        glm_estimate.total_process_variance + glm_estimate.total_estimation_variance
    )
    # Process variance is additive across accident years; estimation variance
    # includes positive cross-year covariances from shared column parameters.
    assert glm_estimate.total_process_variance == pytest.approx(
        float(np.sum(glm_estimate.process_variance))
    )
    assert glm_estimate.total_estimation_variance > float(
        np.sum(glm_estimate.estimation_variance)
    )

    # Issue #16: GenIns analytic prediction error is within ~10% of bootstrap SD.
    bootstrap_estimate = BootstrapChainLadder(
        number_of_simulations=2000,
        random_seed=42,
    ).estimate(triangle)
    assert bootstrap_estimate.total_prediction_error is not None
    assert glm_estimate.total_prediction_error == pytest.approx(
        bootstrap_estimate.total_prediction_error, rel=0.10
    )


def test_raa_reproduces_england_and_verrall_tables_2_3_and_7() -> None:
    """Reproduce RAA parameters, dispersion, scaled variances, and prediction errors."""
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()

    chain_ladder_estimate = ChainLadder().estimate(triangle)

    # Deviance dispersion reproduces the S-PLUS numbers in E&V Tables 2 and 3.
    deviance_model = OverDispersedPoissonGLM(dispersion_method="deviance")
    deviance_fit = deviance_model.fit(triangle)
    assert isinstance(deviance_fit, OverDispersedPoissonFit)

    # Parameter estimates match England and Verrall (2002), Table 2 (p. 465).
    published_parameters = np.array(
        [
            7.6551,
            -0.1108,
            0.2459,
            0.4213,
            0.4291,
            0.0348,
            -0.0593,
            0.2432,
            -0.1603,
            -0.0232,
            0.6928,
            0.6260,
            0.2769,
            0.0606,
            -0.1958,
            -1.0831,
            -1.2737,
            -1.9159,
            -2.5076,
        ]
    )
    np.testing.assert_allclose(
        deviance_fit.fitted_model.params.to_numpy(),
        published_parameters,
        atol=1e-4,
        rtol=0.0,
    )
    assert deviance_fit.dispersion_parameter == pytest.approx(1049.8, abs=0.1)

    # Reserves match chain-ladder (Table 1 / Table 3: overall 52,135).
    estimate = deviance_fit.estimate
    np.testing.assert_allclose(estimate.reserves, chain_ladder_estimate.reserves)
    assert round(estimate.total_reserve) == 52_135

    # Prediction errors match England and Verrall (2002), Table 3 (p. 467).
    published_prediction_errors = np.array(
        [0, 556, 1120, 1775, 2231, 2440, 3124, 5032, 6075, 12987],
        dtype=float,
    )
    assert estimate.prediction_errors is not None
    assert estimate.total_prediction_error is not None
    np.testing.assert_allclose(
        estimate.prediction_errors,
        published_prediction_errors,
        atol=2.0,
        rtol=0.0,
    )
    assert estimate.total_prediction_error == pytest.approx(18_193.0, abs=3.0)

    # Scaled variances match England and Verrall (2002), Table 7 (p. 471).
    assert estimate.total_process_variance is not None
    assert estimate.total_estimation_variance is not None
    scaled_total_process = (
        estimate.total_process_variance / deviance_fit.dispersion_parameter
    )
    scaled_total_estimation = (
        estimate.total_estimation_variance / deviance_fit.dispersion_parameter
    )
    assert scaled_total_process == pytest.approx(52_135.0, abs=1.0)
    assert scaled_total_estimation == pytest.approx(263_155.0, rel=1e-3)

    # Default Pearson dispersion matches the Appendix 3 bootstrap dispersion.
    pearson_model = OverDispersedPoissonGLM(dispersion_method="pearson")
    pearson_estimate = pearson_model.estimate(triangle)
    bootstrap_dispersion = estimate_dispersion_parameter(
        compute_pearson_residuals(triangle)
    )
    assert pearson_model.dispersion_parameter == pytest.approx(bootstrap_dispersion)
    assert pearson_estimate.total_prediction_error is not None
    assert pearson_estimate.total_prediction_error == pytest.approx(
        estimate.total_prediction_error
        * np.sqrt(bootstrap_dispersion / deviance_fit.dispersion_parameter)
    )

    comparison_table = estimates_to_dataframe(pearson_estimate)
    assert len(comparison_table) == 11
    assert comparison_table.loc[10, "accident_year"] == "Total"
    assert comparison_table.loc[10, "prediction_errors"] == pytest.approx(
        pearson_estimate.total_prediction_error
    )


def test_zero_residual_triangle_gives_zero_dispersion_and_zero_error() -> None:
    triangle = Triangle.from_cumulative(
        EXACT_CHAIN_LADDER_CUMULATIVE_PAYMENTS,
        accident_years=[2021, 2022, 2023],
    )
    chain_ladder_estimate = ChainLadder().estimate(triangle)

    model = OverDispersedPoissonGLM()
    fit = model.fit(triangle)

    assert fit.dispersion_parameter == pytest.approx(0.0, abs=1e-20)
    np.testing.assert_allclose(fit.estimate.reserves, chain_ladder_estimate.reserves)
    assert fit.estimate.prediction_errors is not None
    np.testing.assert_allclose(fit.estimate.prediction_errors, 0.0, atol=1e-10)
    assert fit.estimate.total_prediction_error == pytest.approx(0.0, abs=1e-10)

    # Fit arrays are read-only.
    with pytest.raises(ValueError, match="read-only"):
        fit.expected_incremental_payments[0, 0] = -1.0
    with pytest.raises(ValueError, match="read-only"):
        fit.parameter_covariance[0, 0] = -1.0


def test_large_negative_increment_converges_when_marginals_are_positive() -> None:
    """Isolated negative increment below -mean(X) still reproduces chain-ladder."""
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = Triangle.from_incremental(
            [
                [100.0, 200.0, 50.0],
                [150.0, -90.0, NAN],
                [80.0, NAN, NAN],
            ]
        )

    chain_ladder_estimate = ChainLadder().estimate(triangle)
    glm_estimate = OverDispersedPoissonGLM().estimate(triangle)

    np.testing.assert_allclose(glm_estimate.reserves, chain_ladder_estimate.reserves)
    assert glm_estimate.total_reserve == pytest.approx(
        chain_ladder_estimate.total_reserve
    )


def test_two_by_two_triangle_raises_value_error() -> None:
    triangle = Triangle.from_cumulative([[100.0, 150.0], [110.0, NAN]])

    with pytest.raises(ValueError, match="at least 3 accident years"):
        OverDispersedPoissonGLM().estimate(triangle)


def test_non_positive_column_sum_raises_value_error() -> None:
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = Triangle.from_incremental(
            [
                [100.0, -20.0, 30.0],
                [120.0, -10.0, NAN],
                [110.0, NAN, NAN],
            ]
        )

    with pytest.raises(ValueError, match="development-age column sums"):
        OverDispersedPoissonGLM().estimate(triangle)


def test_non_positive_row_sum_raises_value_error() -> None:
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = Triangle.from_incremental(
            [
                [100.0, 50.0, 25.0],
                [10.0, -20.0, NAN],
                [120.0, NAN, NAN],
            ]
        )

    with pytest.raises(ValueError, match="accident-year sums"):
        OverDispersedPoissonGLM().estimate(triangle)


def test_development_factor_below_one_raises_value_error() -> None:
    # All observed row and column sums are positive, but the first factor is 0.625.
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = Triangle.from_incremental(
            [
                [-50.0, 10.0, 100.0],
                [10.0, 5.0, NAN],
                [100.0, NAN, NAN],
            ]
        )

    with pytest.raises(ValueError, match="development factors"):
        OverDispersedPoissonGLM().estimate(triangle)


def test_invalid_dispersion_method_rejected() -> None:
    with pytest.raises(ValueError, match="dispersion_method"):
        OverDispersedPoissonGLM(dispersion_method="invalid")  # type: ignore[arg-type]


def test_compute_dispersion_parameter_validation() -> None:
    with pytest.raises(ValueError, match="degrees_of_freedom"):
        compute_dispersion_parameter([10.0], [10.0], degrees_of_freedom=0)

    with pytest.raises(ValueError, match="matching lengths"):
        compute_dispersion_parameter([10.0, 20.0], [10.0], degrees_of_freedom=1)

    with pytest.raises(ValueError, match="finite positive"):
        compute_dispersion_parameter([10.0], [0.0], degrees_of_freedom=1)

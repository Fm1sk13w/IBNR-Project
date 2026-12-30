"""Tests for the bootstrap chain-ladder reserving method."""

import time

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
    DEFAULT_RESERVE_PERCENTILES,
    BootstrapChainLadder,
    adjust_pearson_residuals,
    compute_fitted_past_incremental_payments,
    compute_pearson_residuals,
    compute_reserve_percentiles,
    estimate_dispersion_parameter,
)
from reserving.models.chain_ladder import ChainLadder

NAN = np.nan

# Exact proportional development: f_1 = 2.0, f_2 = 1.5 across all rows -> zero error.
EXACT_CHAIN_LADDER_CUMULATIVE_PAYMENTS = [
    [100.0, 200.0, 300.0],
    [150.0, 300.0, NAN],
    [200.0, NAN, NAN],
]


def test_zero_residual_triangle_reproduces_chain_ladder_exactly() -> None:
    triangle = Triangle.from_cumulative(
        EXACT_CHAIN_LADDER_CUMULATIVE_PAYMENTS,
        accident_years=[2021, 2022, 2023],
    )
    chain_ladder_estimate = ChainLadder().estimate(triangle)

    fitted_incremental = compute_fitted_past_incremental_payments(triangle)
    np.testing.assert_allclose(
        fitted_incremental[~triangle.future_cells_mask],
        triangle.to_incremental().to_numpy()[~triangle.future_cells_mask],
    )

    pearson_residuals = compute_pearson_residuals(triangle, fitted_incremental)
    np.testing.assert_allclose(
        pearson_residuals[~triangle.future_cells_mask], 0.0, atol=1e-12
    )
    assert estimate_dispersion_parameter(pearson_residuals) == pytest.approx(
        0.0, abs=1e-24
    )

    method: ReservingMethod = BootstrapChainLadder(
        number_of_simulations=200,
        random_seed=7,
    )
    estimate = method.estimate(triangle)

    assert isinstance(estimate, ReserveEstimate)
    assert estimate.method_name == "Bootstrap chain-ladder"
    assert estimate.accident_years == (2021, 2022, 2023)
    np.testing.assert_allclose(estimate.reserves, chain_ladder_estimate.reserves)
    np.testing.assert_allclose(
        estimate.ultimate_claims, chain_ladder_estimate.ultimate_claims
    )
    assert estimate.total_reserve == pytest.approx(chain_ladder_estimate.total_reserve)
    assert estimate.prediction_errors is not None
    np.testing.assert_allclose(estimate.prediction_errors, 0.0, atol=1e-12)
    assert estimate.total_prediction_error == pytest.approx(0.0, abs=1e-12)
    assert estimate.simulated_total_reserves is not None
    assert estimate.simulated_total_reserves.shape == (200,)
    np.testing.assert_allclose(
        estimate.simulated_total_reserves, chain_ladder_estimate.total_reserve
    )


def test_step_helpers_on_raa_match_appendix_3_properties() -> None:
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()

    fitted_incremental = compute_fitted_past_incremental_payments(triangle)
    observed_mask = ~triangle.future_cells_mask
    assert np.all(fitted_incremental[observed_mask] > 0.0)
    assert np.all(np.isnan(fitted_incremental[triangle.future_cells_mask]))

    # Fitted row sums match the observed cumulative payments on the latest diagonal.
    fitted_row_sums = np.nansum(fitted_incremental, axis=1)
    np.testing.assert_allclose(fitted_row_sums, triangle.latest_cumulative_payments)

    residuals = compute_pearson_residuals(triangle, fitted_incremental)
    # Corner cells (1, 10) and (10, 1) have structural zero residual.
    assert residuals[0, -1] == pytest.approx(0.0, abs=1e-12)
    assert residuals[-1, 0] == pytest.approx(0.0, abs=1e-12)

    dispersion_parameter = estimate_dispersion_parameter(residuals)
    adjusted_residuals = adjust_pearson_residuals(residuals)

    # Keeping all 55 cells in the pool makes mean(r_adj^2) == dispersion_parameter.
    assert np.mean(adjusted_residuals[observed_mask] ** 2) == pytest.approx(
        dispersion_parameter
    )


def test_raa_matches_england_and_verrall_tables_33_and_34() -> None:
    """Check RAA bootstrap mean, prediction error, percentiles, and runtime."""
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()

    start_time = time.perf_counter()
    estimate = BootstrapChainLadder(
        number_of_simulations=3000,
        random_seed=42,
    ).estimate(triangle)
    elapsed_seconds = time.perf_counter() - start_time

    assert elapsed_seconds < 5.0
    assert estimate.simulated_total_reserves is not None
    assert estimate.simulated_total_reserves.shape == (3000,)
    assert estimate.prediction_errors is not None
    assert estimate.total_prediction_error is not None

    # Oldest accident year is fully developed (zero reserve and zero error).
    assert estimate.reserves[0] == 0.0
    assert estimate.prediction_errors[0] == 0.0

    # England and Verrall (2002), Table 33: chain-ladder reserve 52,135,
    # bootstrap mean 53,210, bootstrap prediction error 19,267 (analytic 18,193).
    assert estimate.total_reserve == pytest.approx(52_135.0, rel=0.08)
    assert estimate.total_prediction_error == pytest.approx(19_267.0, rel=0.12)

    # England and Verrall (2002), Table 34: median ~51,059 and 95th ~87,668.
    percentiles = compute_reserve_percentiles(estimate.simulated_total_reserves)
    assert tuple(percentiles.index) == DEFAULT_RESERVE_PERCENTILES
    assert np.all(np.diff(percentiles.to_numpy()) >= 0.0)
    assert percentiles.loc[50.0] == pytest.approx(51_059.0, rel=0.10)
    assert percentiles.loc[95.0] == pytest.approx(87_668.0, rel=0.12)

    comparison_table = estimates_to_dataframe(estimate)
    assert len(comparison_table) == 11
    assert comparison_table.loc[10, "accident_year"] == "Total"
    assert comparison_table.loc[10, "prediction_errors"] == pytest.approx(
        estimate.total_prediction_error
    )


def test_genins_bootstrap_mean_close_to_chain_ladder() -> None:
    triangle = load_genins_triangle()
    chain_ladder_estimate = ChainLadder().estimate(triangle)
    bootstrap_estimate = BootstrapChainLadder(
        number_of_simulations=1000,
        random_seed=123,
    ).estimate(triangle)

    assert bootstrap_estimate.total_prediction_error is not None
    assert bootstrap_estimate.total_prediction_error > 0.0
    assert bootstrap_estimate.total_reserve == pytest.approx(
        chain_ladder_estimate.total_reserve, rel=0.05
    )


def test_same_seed_and_generator_are_reproducible() -> None:
    triangle = load_genins_triangle()

    estimate_from_int_first = BootstrapChainLadder(
        number_of_simulations=200,
        random_seed=2026,
    ).estimate(triangle)
    estimate_from_int_second = BootstrapChainLadder(
        number_of_simulations=200,
        random_seed=2026,
    ).estimate(triangle)
    estimate_from_generator = BootstrapChainLadder(
        number_of_simulations=200,
        random_seed=np.random.default_rng(2026),
    ).estimate(triangle)
    estimate_different_seed = BootstrapChainLadder(
        number_of_simulations=200,
        random_seed=9999,
    ).estimate(triangle)

    assert estimate_from_int_first.simulated_total_reserves is not None
    assert estimate_from_int_second.simulated_total_reserves is not None
    assert estimate_from_generator.simulated_total_reserves is not None
    assert estimate_different_seed.simulated_total_reserves is not None

    np.testing.assert_array_equal(
        estimate_from_int_first.simulated_total_reserves,
        estimate_from_int_second.simulated_total_reserves,
    )
    np.testing.assert_array_equal(
        estimate_from_int_first.simulated_total_reserves,
        estimate_from_generator.simulated_total_reserves,
    )
    assert not np.array_equal(
        estimate_from_int_first.simulated_total_reserves,
        estimate_different_seed.simulated_total_reserves,
    )


def test_tail_factor_increases_bootstrap_reserves_including_oldest_year() -> None:
    triangle = Triangle.from_cumulative(EXACT_CHAIN_LADDER_CUMULATIVE_PAYMENTS)
    tail_factor = 1.10

    chain_ladder_estimate = ChainLadder(tail_factor=tail_factor).estimate(triangle)
    bootstrap_estimate = BootstrapChainLadder(
        number_of_simulations=100,
        random_seed=5,
        tail_factor=tail_factor,
    ).estimate(triangle)

    np.testing.assert_allclose(
        bootstrap_estimate.reserves, chain_ladder_estimate.reserves
    )
    assert bootstrap_estimate.total_reserve == pytest.approx(
        chain_ladder_estimate.total_reserve
    )


def test_compute_reserve_percentiles_hand_checked() -> None:
    simulated = np.linspace(0.0, 100.0, 101)
    percentiles = compute_reserve_percentiles(simulated)

    assert tuple(percentiles.index) == DEFAULT_RESERVE_PERCENTILES
    np.testing.assert_allclose(percentiles.to_numpy(), DEFAULT_RESERVE_PERCENTILES)

    custom = compute_reserve_percentiles(simulated, percentiles=[10.0, 50.0, 90.0])
    np.testing.assert_allclose(custom.to_numpy(), [10.0, 50.0, 90.0])


def test_two_by_two_triangle_raises_value_error() -> None:
    triangle = Triangle.from_cumulative([[100.0, 150.0], [110.0, NAN]])
    method = BootstrapChainLadder(number_of_simulations=50, random_seed=1)

    with pytest.raises(ValueError, match="at least 3 accident years"):
        method.estimate(triangle)


def test_non_positive_fitted_increment_raises_value_error() -> None:
    # Development factor from age 1 to 2 is < 1, yielding a negative fitted increment.
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = Triangle.from_cumulative(
            [
                [100.0, 80.0, 90.0],
                [120.0, 96.0, NAN],
                [110.0, NAN, NAN],
            ]
        )

    with pytest.raises(ValueError, match="strictly positive"):
        BootstrapChainLadder(number_of_simulations=50, random_seed=1).estimate(triangle)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"number_of_simulations": 1}, "at least 2"),
        ({"number_of_simulations": True}, "integer"),
        ({"random_seed": "abc"}, "random_seed"),
        ({"random_seed": True}, "random_seed"),
        ({"tail_factor": 0.0}, "tail_factor"),
        ({"tail_factor": -1.0}, "tail_factor"),
    ],
)
def test_invalid_bootstrap_constructor_arguments_rejected(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        BootstrapChainLadder(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "simulated, percentiles, message",
    [
        ([], [50.0], "at least 1"),
        ([1.0, np.nan], [50.0], "finite"),
        ([1.0, 2.0], [-1.0, 50.0], "between 0 and 100"),
        ([1.0, 2.0], [50.0, 101.0], "between 0 and 100"),
    ],
)
def test_invalid_percentile_inputs_rejected(
    simulated: list[float], percentiles: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compute_reserve_percentiles(simulated, percentiles=percentiles)

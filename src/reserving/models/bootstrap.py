"""Bootstrap chain-ladder reserving method.

This module implements the two-stage over-dispersed Poisson bootstrap procedure
from England and Verrall (2002), Section 8.2 and Appendix 3 (pp. 517-518):

1. Estimate standard chain-ladder development factors and reconstruct fitted
   past cumulative and incremental payments by backwards recursion from the
   latest diagonal.
2. Compute unscaled Pearson residuals, the Pearson dispersion parameter
   ``dispersion_parameter``, and degrees-of-freedom adjusted residuals.
3. Repeat ``number_of_simulations`` times: resample adjusted residuals with
   replacement, construct a pseudo-triangle of incremental and cumulative
   payments, refit chain-ladder factors, project future incremental payments,
   and simulate process noise from a Gamma process distribution matching the
   over-dispersed Poisson mean and variance.
4. Summarize the simulated reserve distribution into a ``ReserveEstimate`` with
   ``simulated_total_reserves`` populated.

Design choices documented here:

- **Corner cells:** The two corner cells ``(1, n)`` and ``(n, 1)`` always have
  zero Pearson residual because each is fitted by its own unique column or row
  parameter. Both cells are kept in the resampling pool of all
  ``n * (n + 1) / 2`` observed cells so that the Appendix 3 bias adjustment
  ``sqrt(n_obs / degrees_of_freedom)`` yields an exact average squared resampled
  residual equal to ``dispersion_parameter``.
- **Process distribution:** Future incremental payments are simulated from a
  Gamma distribution with ``shape = mean / dispersion_parameter`` and
  ``scale = dispersion_parameter``, which matches the over-dispersed Poisson
  mean ``mean`` and variance ``dispersion_parameter * mean``. When a resampled
  pseudo-triangle yields a negative projected future increment, a signed Gamma
  draw ``-Gamma(|mean| / dispersion_parameter, dispersion_parameter)`` is used
  so the conditional mean remains unbiased instead of shifting reserves upward
  by truncating negative increments to zero.

Variable names follow ``docs/notation.md``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from reserving.data import Triangle
from reserving.models.base import FloatArray, ReserveEstimate
from reserving.models.chain_ladder import estimate_development_factors

# Percentiles reported in Table 34 of England and Verrall (2002), p. 497.
DEFAULT_RESERVE_PERCENTILES: tuple[float, ...] = (
    1.0,
    5.0,
    10.0,
    25.0,
    50.0,
    75.0,
    90.0,
    95.0,
    99.0,
)


def compute_fitted_past_incremental_payments(
    triangle: Triangle,
    development_factors: npt.ArrayLike | None = None,
) -> FloatArray:
    """Compute fitted past incremental payments by backwards chain-ladder recursion.

    Starting from the observed cumulative payments on the latest diagonal
    ``C_{i,d_i}``, fitted past cumulative payments are reconstructed recursively
    via ``C_hat_{i,k} = C_hat_{i,k+1} / f_k`` for ``k = d_i - 1, ..., 1``, and
    then differenced across development ages to obtain ``m_hat_{i,k}``.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims run-off triangle.
    development_factors : array-like, optional
        Precomputed development factors ``f_1, ..., f_{n-1}``. When omitted,
        the factors are estimated from ``triangle``.

    Returns
    -------
    FloatArray
        Square array of shape ``(n, n)`` holding fitted incremental payments in
        observed cells and NaN in future cells.

    Raises
    ------
    ValueError
        If ``development_factors`` are invalid or contain non-positive values.
    """
    factors = _resolve_positive_development_factors(triangle, development_factors)
    number_of_accident_years = triangle.number_of_accident_years
    fitted_cumulative_payments = np.full(
        (number_of_accident_years, number_of_accident_years), np.nan, dtype=float
    )
    latest_cumulative_payments = triangle.latest_cumulative_payments

    for accident_year_index in range(number_of_accident_years):
        latest_age_index = number_of_accident_years - 1 - accident_year_index
        fitted_cumulative_payments[accident_year_index, latest_age_index] = (
            latest_cumulative_payments[accident_year_index]
        )
        for development_age_index in range(latest_age_index - 1, -1, -1):
            fitted_cumulative_payments[accident_year_index, development_age_index] = (
                fitted_cumulative_payments[
                    accident_year_index, development_age_index + 1
                ]
                / factors[development_age_index]
            )

    fitted_incremental_payments = np.diff(
        fitted_cumulative_payments, axis=1, prepend=0.0
    )
    fitted_incremental_payments[triangle.future_cells_mask] = np.nan
    return fitted_incremental_payments


def compute_pearson_residuals(
    triangle: Triangle,
    fitted_incremental_payments: npt.ArrayLike | None = None,
) -> FloatArray:
    """Compute unscaled Pearson residuals for the observed triangle.

    Following England and Verrall (2002), Equation A3.1:

    ``r_{i,k}^{(P)} = (X_{i,k} - m_hat_{i,k}) / sqrt(m_hat_{i,k})``.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims run-off triangle.
    fitted_incremental_payments : array-like, optional
        Precomputed fitted past incremental payments ``m_hat_{i,k}`` with NaN
        in future cells. Computed by backwards recursion when omitted.

    Returns
    -------
    FloatArray
        Square array of shape ``(n, n)`` holding unscaled Pearson residuals in
        observed cells and NaN in future cells.

    Raises
    ------
    ValueError
        If any observed fitted incremental payment is not strictly positive or
        if a supplied fitted array does not match the triangle shape.
    """
    if fitted_incremental_payments is None:
        fitted = compute_fitted_past_incremental_payments(triangle)
    else:
        fitted = np.array(fitted_incremental_payments, dtype=float, copy=True)
        expected_shape = (
            triangle.number_of_accident_years,
            triangle.number_of_development_ages,
        )
        if fitted.shape != expected_shape:
            raise ValueError(
                f"Expected fitted_incremental_payments with shape {expected_shape}, "
                f"got {fitted.shape}."
            )

    observed_mask = ~triangle.future_cells_mask
    observed_fitted = fitted[observed_mask]
    if not np.all(np.isfinite(observed_fitted)) or np.any(observed_fitted <= 0.0):
        raise ValueError(
            "All observed fitted incremental payments must be finite and strictly "
            "positive to compute Pearson residuals."
        )

    incremental_payments = triangle.to_incremental().to_numpy(dtype=float)
    pearson_residuals = np.full_like(fitted, np.nan, dtype=float)
    pearson_residuals[observed_mask] = (
        incremental_payments[observed_mask] - observed_fitted
    ) / np.sqrt(observed_fitted)
    return pearson_residuals


def estimate_dispersion_parameter(pearson_residuals: npt.ArrayLike) -> float:
    """Estimate the Pearson scale (dispersion) parameter ``phi``.

    Following England and Verrall (2002), Appendix 3:

    ``phi = sum(r_{i,k}^{(P)2}) / (n * (n + 1) / 2 - 2n + 1)``.

    Parameters
    ----------
    pearson_residuals : array-like
        Square ``(n, n)`` array of unscaled Pearson residuals with NaN in future
        cells, where ``n >= 3``.

    Returns
    -------
    float
        Estimated Pearson dispersion parameter ``phi``.

    Raises
    ------
    ValueError
        If the residual table does not form a valid run-off triangle with at
        least three accident years (required for positive degrees of freedom).
    """
    residuals, observed_mask, _, degrees_of_freedom = _validate_residual_triangle(
        pearson_residuals
    )
    observed_residuals = residuals[observed_mask]
    return float(np.sum(observed_residuals**2) / degrees_of_freedom)


def adjust_pearson_residuals(pearson_residuals: npt.ArrayLike) -> FloatArray:
    """Apply the degrees-of-freedom bias adjustment to Pearson residuals.

    Following England and Verrall (2002), Appendix 3:

    ``r_{i,k}^{adj} = sqrt(n_obs / degrees_of_freedom) * r_{i,k}^{(P)}``,

    where ``n_obs = n * (n + 1) / 2`` and
    ``degrees_of_freedom = n_obs - (2n - 1)``.

    Parameters
    ----------
    pearson_residuals : array-like
        Square ``(n, n)`` array of unscaled Pearson residuals with NaN in future
        cells, where ``n >= 3``.

    Returns
    -------
    FloatArray
        Square ``(n, n)`` array of adjusted Pearson residuals with NaN in future
        cells.
    """
    residuals, observed_mask, number_of_observations, degrees_of_freedom = (
        _validate_residual_triangle(pearson_residuals)
    )
    adjustment_factor = float(np.sqrt(number_of_observations / degrees_of_freedom))
    adjusted_residuals = np.full_like(residuals, np.nan, dtype=float)
    adjusted_residuals[observed_mask] = residuals[observed_mask] * adjustment_factor
    return adjusted_residuals


def compute_reserve_percentiles(
    simulated_total_reserves: npt.ArrayLike,
    percentiles: Sequence[float] = DEFAULT_RESERVE_PERCENTILES,
) -> pd.Series:
    """Summarize simulated total reserves by selected percentiles.

    The default percentiles match Table 34 of England and Verrall (2002):
    1st, 5th, 10th, 25th, 50th, 75th, 90th, 95th, and 99th.

    Parameters
    ----------
    simulated_total_reserves : array-like
        One-dimensional sequence of simulated total reserve outcomes.
    percentiles : sequence of float, default=DEFAULT_RESERVE_PERCENTILES
        Percentile levels in ``[0, 100]`` to compute.

    Returns
    -------
    pandas.Series
        Reserve percentiles indexed by percentile level.

    Raises
    ------
    ValueError
        If ``simulated_total_reserves`` is empty, not one-dimensional, or
        contains non-finite values, or if ``percentiles`` is empty or outside
        ``[0, 100]``.
    """
    reserves_array = _to_validated_finite_vector(
        simulated_total_reserves,
        name="simulated_total_reserves",
        minimum_length=1,
    )
    percentiles_array = _to_validated_finite_vector(
        list(percentiles),
        name="percentiles",
        minimum_length=1,
    )
    if np.any((percentiles_array < 0.0) | (percentiles_array > 100.0)):
        raise ValueError("percentiles must lie between 0 and 100 inclusive.")

    percentile_values = np.percentile(reserves_array, percentiles_array)
    return pd.Series(
        percentile_values,
        index=pd.Index(percentiles_array, name="percentile"),
        name="reserve",
        dtype=float,
    )


class BootstrapChainLadder:
    """Two-stage over-dispersed Poisson bootstrap for chain-ladder reserving.

    Implements ``ReservingMethod`` following England and Verrall (2002),
    Section 8.2 and Appendix 3.

    Both structural zero-residual corner cells ``(1, n)`` and ``(n, 1)`` are
    retained in the resampling pool so that the Appendix 3 degrees-of-freedom
    scaling factor ``sqrt(n_obs / degrees_of_freedom)`` preserves the Pearson
    dispersion parameter ``phi``. Process error is simulated with a Gamma
    distribution matching mean ``m_tilde`` and variance ``phi * m_tilde``
    (using a signed Gamma draw if a pseudo-triangle produces a negative
    projected increment).

    Parameters
    ----------
    number_of_simulations : int, default=1000
        Number of bootstrap iterations ``N`` (must be at least 2).
    random_seed : int, numpy.random.Generator, or None, default=None
        Seed or NumPy random generator for reproducible simulations. Passing an
        integer creates a fresh ``numpy.random.default_rng(random_seed)`` on
        each call to ``estimate``.
    tail_factor : float, default=1.0
        Optional development factor applied after the last observed development
        age ``n``. Default 1.0 assumes no tail development beyond age ``n``.

    Raises
    ------
    ValueError
        If ``number_of_simulations < 2``, ``random_seed`` has an unsupported
        type, or ``tail_factor`` is not finite and strictly positive.
    """

    def __init__(
        self,
        number_of_simulations: int = 1000,
        random_seed: int | np.random.Generator | None = None,
        tail_factor: float = 1.0,
    ) -> None:
        if isinstance(number_of_simulations, bool) or not isinstance(
            number_of_simulations, (int, np.integer)
        ):
            raise ValueError(
                "number_of_simulations must be an integer, got "
                f"{number_of_simulations!r}."
            )
        if int(number_of_simulations) < 2:
            raise ValueError(
                "number_of_simulations must be at least 2, got "
                f"{number_of_simulations}."
            )
        if random_seed is not None and (
            isinstance(random_seed, bool)
            or not isinstance(random_seed, (int, np.integer, np.random.Generator))
        ):
            raise ValueError(
                "random_seed must be an integer, a numpy.random.Generator, or None, "
                f"got {random_seed!r}."
            )

        self._number_of_simulations = int(number_of_simulations)
        self._random_seed = (
            int(random_seed)
            if isinstance(random_seed, (int, np.integer))
            else random_seed
        )
        self._tail_factor = _validate_tail_factor(tail_factor)

    @property
    def number_of_simulations(self) -> int:
        """Number of bootstrap iterations."""
        return self._number_of_simulations

    @property
    def tail_factor(self) -> float:
        """Development factor applied beyond the last observed development age."""
        return self._tail_factor

    def estimate(self, triangle: Triangle) -> ReserveEstimate:
        """Simulate the predictive reserve distribution for a run-off triangle.

        Parameters
        ----------
        triangle : Triangle
            Observed cumulative claims run-off triangle with at least three
            accident years.

        Returns
        -------
        ReserveEstimate
            Reserve estimate containing bootstrap mean reserves and ultimate
            claims, sample standard deviations as ``prediction_errors`` and
            ``total_prediction_error``, the full array of
            ``simulated_total_reserves``, and the observed chain-ladder
            ``development_factors``.

        Raises
        ------
        ValueError
            If the triangle has fewer than three accident years, has
            non-positive development factors or fitted incremental payments.
        RuntimeError
            If resampled pseudo-triangles repeatedly produce non-positive
            column sums preventing chain-ladder refitting.
        """
        number_of_accident_years = triangle.number_of_accident_years
        if number_of_accident_years < 3:
            raise ValueError(
                "The bootstrap requires at least 3 accident years for positive "
                f"degrees of freedom, got {number_of_accident_years}."
            )

        development_factors = estimate_development_factors(triangle)
        fitted_incremental_payments = compute_fitted_past_incremental_payments(
            triangle=triangle,
            development_factors=development_factors,
        )
        pearson_residuals = compute_pearson_residuals(
            triangle=triangle,
            fitted_incremental_payments=fitted_incremental_payments,
        )
        dispersion_parameter = estimate_dispersion_parameter(pearson_residuals)
        adjusted_residuals = adjust_pearson_residuals(pearson_residuals)

        generator = (
            self._random_seed
            if isinstance(self._random_seed, np.random.Generator)
            else np.random.default_rng(self._random_seed)
        )

        simulated_reserves = _run_bootstrap_simulations(
            triangle=triangle,
            fitted_incremental_payments=fitted_incremental_payments,
            adjusted_residuals=adjusted_residuals,
            dispersion_parameter=dispersion_parameter,
            number_of_simulations=self._number_of_simulations,
            tail_factor=self._tail_factor,
            generator=generator,
        )
        simulated_total_reserves = np.sum(simulated_reserves, axis=1)

        reserves = np.mean(simulated_reserves, axis=0)
        ultimate_claims = triangle.latest_cumulative_payments + reserves
        total_reserve = float(np.mean(simulated_total_reserves))
        prediction_errors = np.std(simulated_reserves, axis=0, ddof=1)
        total_prediction_error = float(np.std(simulated_total_reserves, ddof=1))

        return ReserveEstimate(
            method_name="Bootstrap chain-ladder",
            accident_years=triangle.accident_years,
            ultimate_claims=ultimate_claims,
            reserves=reserves,
            total_reserve=total_reserve,
            prediction_errors=prediction_errors,
            total_prediction_error=total_prediction_error,
            simulated_total_reserves=simulated_total_reserves,
            development_factors=development_factors,
        )


def _run_bootstrap_simulations(
    triangle: Triangle,
    fitted_incremental_payments: FloatArray,
    adjusted_residuals: FloatArray,
    dispersion_parameter: float,
    number_of_simulations: int,
    tail_factor: float,
    generator: np.random.Generator,
) -> FloatArray:
    """Execute the Appendix 3 bootstrap resampling and process-error loop."""
    number_of_accident_years = triangle.number_of_accident_years
    observed_mask = ~triangle.future_cells_mask
    future_mask = triangle.future_cells_mask

    observed_rows, observed_columns = np.where(observed_mask)
    observed_fitted = fitted_incremental_payments[observed_mask]
    sqrt_observed_fitted = np.sqrt(observed_fitted)
    residual_pool = adjusted_residuals[observed_mask]
    number_of_observations = len(residual_pool)

    simulated_reserves = np.empty(
        (number_of_simulations, number_of_accident_years), dtype=float
    )
    pseudo_incremental = np.zeros(
        (number_of_accident_years, number_of_accident_years), dtype=float
    )
    pseudo_factors = np.empty(number_of_accident_years - 1, dtype=float)

    completed_simulations = 0
    attempts = 0
    maximum_attempts = 10 * number_of_simulations

    while completed_simulations < number_of_simulations:
        attempts += 1
        if attempts > maximum_attempts:
            raise RuntimeError(
                "Too many bootstrap pseudo-triangles had non-positive cumulative "
                "column sums during chain-ladder refitting."
            )

        resampled_residuals = generator.choice(
            residual_pool, size=number_of_observations, replace=True
        )
        pseudo_incremental.fill(0.0)
        pseudo_incremental[observed_rows, observed_columns] = (
            resampled_residuals * sqrt_observed_fitted + observed_fitted
        )
        pseudo_cumulative = np.cumsum(pseudo_incremental, axis=1)

        # Refit volume-weighted chain-ladder factors on the pseudo-cumulative data.
        valid_pseudo_triangle = True
        for development_age_index in range(number_of_accident_years - 1):
            observed_count = number_of_accident_years - 1 - development_age_index
            current_sum = float(
                np.sum(pseudo_cumulative[:observed_count, development_age_index])
            )
            if current_sum <= 0.0:
                valid_pseudo_triangle = False
                break
            next_sum = float(
                np.sum(pseudo_cumulative[:observed_count, development_age_index + 1])
            )
            pseudo_factors[development_age_index] = next_sum / current_sum

        if not valid_pseudo_triangle:
            continue

        # Project future cumulative payments from the pseudo latest diagonal.
        for accident_year_index in range(1, number_of_accident_years):
            latest_development_age = number_of_accident_years - accident_year_index
            for development_age_index in range(
                latest_development_age, number_of_accident_years
            ):
                pseudo_cumulative[accident_year_index, development_age_index] = (
                    pseudo_cumulative[accident_year_index, development_age_index - 1]
                    * pseudo_factors[development_age_index - 1]
                )

        projected_incremental = np.diff(pseudo_cumulative, axis=1, prepend=0.0)
        future_means = projected_incremental[future_mask]
        simulated_future_values = _simulate_process_payments(
            expected_payments=future_means,
            dispersion_parameter=dispersion_parameter,
            generator=generator,
        )

        simulated_future_grid = np.zeros(
            (number_of_accident_years, number_of_accident_years), dtype=float
        )
        simulated_future_grid[future_mask] = simulated_future_values
        accident_year_reserves = np.sum(simulated_future_grid, axis=1)

        if tail_factor != 1.0:
            expected_tail_payments = pseudo_cumulative[:, -1] * (tail_factor - 1.0)
            accident_year_reserves = (
                accident_year_reserves
                + _simulate_process_payments(
                    expected_payments=expected_tail_payments,
                    dispersion_parameter=dispersion_parameter,
                    generator=generator,
                )
            )

        simulated_reserves[completed_simulations] = accident_year_reserves
        completed_simulations += 1

    return simulated_reserves


def _simulate_process_payments(
    expected_payments: FloatArray,
    dispersion_parameter: float,
    generator: np.random.Generator,
) -> FloatArray:
    """Simulate future payments with mean ``m`` and variance ``phi * |m|``."""
    if dispersion_parameter == 0.0:
        return expected_payments.copy()

    simulated = np.zeros_like(expected_payments, dtype=float)
    absolute_means = np.abs(expected_payments)
    nonzero_mask = absolute_means > 0.0
    if np.any(nonzero_mask):
        draws = generator.gamma(
            shape=absolute_means[nonzero_mask] / dispersion_parameter,
            scale=dispersion_parameter,
        )
        simulated[nonzero_mask] = np.sign(expected_payments[nonzero_mask]) * draws
    return simulated


def _resolve_positive_development_factors(
    triangle: Triangle,
    development_factors: npt.ArrayLike | None,
) -> FloatArray:
    """Return strictly positive development factors, estimating them if omitted."""
    if development_factors is None:
        factors = estimate_development_factors(triangle)
    else:
        factors = _to_validated_finite_vector(
            development_factors,
            name="development_factors",
            minimum_length=1,
        )
        expected_length = triangle.number_of_development_ages - 1
        if len(factors) != expected_length:
            raise ValueError(
                f"Expected {expected_length} development factors to match the "
                f"triangle, got {len(factors)}."
            )

    if np.any(factors <= 0.0):
        raise ValueError(
            "development_factors must be strictly positive for backwards recursion."
        )
    return factors


def _validate_residual_triangle(
    pearson_residuals: npt.ArrayLike,
) -> tuple[FloatArray, npt.NDArray[np.bool_], int, int]:
    """Validate a residual triangle and return its mask and degrees of freedom."""
    try:
        residuals = np.array(pearson_residuals, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "pearson_residuals must be a square two-dimensional table of numbers."
        ) from error

    if residuals.ndim != 2 or residuals.shape[0] != residuals.shape[1]:
        raise ValueError(
            f"pearson_residuals must be square, got shape {residuals.shape}."
        )

    number_of_accident_years = residuals.shape[0]
    if number_of_accident_years < 3:
        raise ValueError(
            "At least 3 accident years are required for positive degrees of "
            f"freedom, got {number_of_accident_years}."
        )

    accident_year_indices, development_age_indices = np.indices(
        (number_of_accident_years, number_of_accident_years)
    )
    future_mask = (
        accident_year_indices + development_age_indices >= number_of_accident_years
    )
    observed_mask = ~future_mask

    if not np.all(np.isfinite(residuals[observed_mask])):
        raise ValueError(
            "pearson_residuals must contain finite numbers in all observed cells."
        )
    if not np.all(np.isnan(residuals[future_mask])):
        raise ValueError("pearson_residuals must contain NaN in all future cells.")

    number_of_observations = (
        number_of_accident_years * (number_of_accident_years + 1) // 2
    )
    number_of_parameters = 2 * number_of_accident_years - 1
    degrees_of_freedom = number_of_observations - number_of_parameters
    return residuals, observed_mask, number_of_observations, degrees_of_freedom


def _validate_tail_factor(tail_factor: float) -> float:
    """Ensure the tail factor is a finite, strictly positive real number."""
    if isinstance(tail_factor, bool) or not isinstance(
        tail_factor, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"tail_factor must be a positive real number, got {tail_factor!r}."
        )
    validated_value = float(tail_factor)
    if not np.isfinite(validated_value) or validated_value <= 0.0:
        raise ValueError(
            f"tail_factor must be finite and strictly positive, got {tail_factor}."
        )
    return validated_value


def _to_validated_finite_vector(
    values: npt.ArrayLike,
    name: str,
    minimum_length: int,
) -> FloatArray:
    """Convert an input into a finite 1D float array of at least minimum_length."""
    raw_array = np.asarray(values)
    if raw_array.dtype == bool:
        raise ValueError(f"{name} must contain numeric values, not booleans.")
    try:
        array = np.array(raw_array, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{name} must be a one-dimensional sequence of numbers."
        ) from error

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}.")
    if len(array) < minimum_length:
        raise ValueError(
            f"{name} must have at least {minimum_length} value(s), got {len(array)}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite numbers.")
    return array

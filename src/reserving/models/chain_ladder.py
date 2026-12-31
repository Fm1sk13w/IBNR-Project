"""Deterministic chain-ladder reserving method."""

import numpy as np

from reserving.data import Triangle
from reserving.models.base import FloatArray, ReserveEstimate


def estimate_development_factors(triangle: Triangle) -> FloatArray:
    """Estimate the volume-weighted chain-ladder development factors.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims triangle.

    Returns
    -------
    FloatArray
        One development factor for each successive pair of development ages.

    Raises
    ------
    ValueError
        If the observed cumulative payments sum to zero at a development step.
    """
    cumulative_payments = triangle.cumulative_payments
    number_of_development_ages = triangle.number_of_development_ages
    development_factors: FloatArray = np.empty(number_of_development_ages - 1)

    for development_age_index in range(number_of_development_ages - 1):
        # Use only accident years with observations at both consecutive ages.
        number_of_observed_pairs = (
            number_of_development_ages - development_age_index - 1
        )
        current_cumulative_payments = cumulative_payments[
            :number_of_observed_pairs, development_age_index
        ]
        next_cumulative_payments = cumulative_payments[
            :number_of_observed_pairs, development_age_index + 1
        ]
        current_payment_sum = np.sum(current_cumulative_payments)
        if current_payment_sum == 0:
            raise ValueError(
                "Cannot estimate a development factor with zero observed payments "
                f"at development age {development_age_index + 1}."
            )

        development_factors[development_age_index] = (
            np.sum(next_cumulative_payments) / current_payment_sum
        )

    return development_factors


def complete_triangle(
    triangle: Triangle,
    development_factors: FloatArray,
) -> FloatArray:
    """Complete future cumulative claims using the development factors.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims triangle.
    development_factors : FloatArray
        Factors for the successive development ages.

    Returns
    -------
    FloatArray
        Completed cumulative array through the final development age.
    """
    number_of_development_ages = triangle.number_of_development_ages
    if development_factors.shape != (number_of_development_ages - 1,):
        raise ValueError("One development factor is required per age transition.")

    # Triangle is read-only, so predictions are written to a separate copy.
    completed_cumulative_payments = triangle.cumulative_payments.copy()

    for accident_year_index, latest_development_age in enumerate(
        triangle.latest_development_ages
    ):
        for development_age_index in range(
            latest_development_age, number_of_development_ages
        ):
            previous_cumulative_payment = completed_cumulative_payments[
                accident_year_index, development_age_index - 1
            ]
            development_factor = development_factors[development_age_index - 1]
            completed_cumulative_payments[
                accident_year_index, development_age_index
            ] = previous_cumulative_payment * development_factor

    return completed_cumulative_payments


def calculate_ultimate_claims(
    completed_cumulative_payments: FloatArray,
    tail_factor: float = 1.0,
) -> FloatArray:
    """Calculate ultimate claims from the completed cumulative triangle.

    Parameters
    ----------
    completed_cumulative_payments : FloatArray
        Completed array of cumulative claims through the final development age.
    tail_factor : float, default 1.0
        Multiplicative adjustment for development beyond the last age.

    Returns
    -------
    FloatArray
        Ultimate claims for each accident year.

    Raises
    ------
    ValueError
        If the tail factor is not finite and positive.
    """
    if not np.isfinite(tail_factor) or tail_factor <= 0:
        raise ValueError("The tail factor must be finite and positive.")

    return completed_cumulative_payments[:, -1] * tail_factor


def calculate_reserves(
    ultimate_claims: FloatArray,
    latest_cumulative_payments: FloatArray,
) -> FloatArray:
    """Calculate the outstanding reserve for each accident year.

    Parameters
    ----------
    ultimate_claims : FloatArray
        Estimated ultimate claims.
    latest_cumulative_payments : FloatArray
        Latest observed cumulative claims for the same accident years.

    Returns
    -------
    FloatArray
        Individual accident-year reserve estimates.
    """
    return ultimate_claims - latest_cumulative_payments


def calculate_total_reserve(reserves: FloatArray) -> float:
    """Sum the outstanding reserves of all accident years.

    Parameters
    ----------
    reserves : FloatArray
        Individual reserve estimates.

    Returns
    -------
    float
        Total predicted outstanding reserve.
    """
    return float(np.sum(reserves))


class ChainLadder:
    """Chain-ladder reserving method.

    Parameters
    ----------
    tail_factor : float, default 1.0
        Adjustment for development beyond the last observed age.
    """

    def __init__(self, tail_factor: float = 1.0) -> None:
        self.tail_factor = tail_factor

    def estimate(self, triangle: Triangle) -> ReserveEstimate:
        """Fit chain-ladder and estimate outstanding claims.

        Parameters
        ----------
        triangle : Triangle
            Observed claims triangle.

        Returns
        -------
        ReserveEstimate
            Point estimates, development factors and completed triangle.
        """
        development_factors = estimate_development_factors(triangle)
        completed_cumulative_payments = complete_triangle(triangle, development_factors)
        ultimate_claims = calculate_ultimate_claims(
            completed_cumulative_payments, self.tail_factor
        )
        latest_cumulative_payments = triangle.latest_cumulative_payments
        reserves = calculate_reserves(ultimate_claims, latest_cumulative_payments)
        total_reserve = calculate_total_reserve(reserves)

        return ReserveEstimate(
            method_name="Chain-ladder",
            accident_years=triangle.accident_years,
            ultimate_claims=ultimate_claims,
            reserves=reserves,
            total_reserve=total_reserve,
            development_factors=development_factors,
            completed_cumulative_payments=completed_cumulative_payments,
        )

"""Deterministic chain-ladder claims reserving method.

This module implements the standard volume-weighted chain-ladder method described
in Mack (1993), Section 2, and England and Verrall (2002), Section 2.1:

- ``development_factors``:
  ``f_k = sum_{j=1}^{n-k} C_{j,k+1} / sum_{j=1}^{n-k} C_{j,k}`` for
  ``k = 1, ..., n - 1``.
- ``completed_cumulative_payments``:
  ``C_{i,k}`` for observed cells and ``C_{i,k-1} * f_{k-1}`` for future cells
  up to development age ``n``.
- ``ultimate_claims``:
  ``C_{i,n} * tail_factor`` for each accident year ``i = 1, ..., n``.
- ``reserves`` and ``total_reserve``:
  ``R_i = ultimate_claims_i - C_{i,d_i}`` and ``R = sum_i R_i``.

Variable names follow ``docs/notation.md``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from reserving.data import Triangle
from reserving.models.base import FloatArray, ReserveEstimate


def estimate_development_factors(triangle: Triangle) -> FloatArray:
    """Estimate volume-weighted chain-ladder development factors.

    For each development age ``k = 1, ..., n - 1``, the factor projecting from
    age ``k`` to age ``k + 1`` is computed as the ratio of the sum of observed
    cumulative payments at age ``k + 1`` to the sum at age ``k``, using only
    the ``n - k`` accident years observed at both ages.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims run-off triangle.

    Returns
    -------
    FloatArray
        One-dimensional array of length ``n - 1`` containing the estimated
        development factors ``f_1, ..., f_{n-1}``.

    Raises
    ------
    ValueError
        If the sum of observed cumulative payments at any starting development
        age is not strictly positive.
    """
    cumulative_payments = triangle.cumulative_payments
    number_of_development_ages = triangle.number_of_development_ages
    development_factors = np.empty(number_of_development_ages - 1, dtype=float)

    for development_age_index in range(number_of_development_ages - 1):
        observed_accident_years = number_of_development_ages - 1 - development_age_index
        current_column_sum = float(
            np.sum(cumulative_payments[:observed_accident_years, development_age_index])
        )
        next_column_sum = float(
            np.sum(
                cumulative_payments[:observed_accident_years, development_age_index + 1]
            )
        )
        if current_column_sum <= 0.0:
            raise ValueError(
                "Cannot estimate development factor from development age "
                f"{development_age_index + 1} to {development_age_index + 2}: "
                f"sum of observed cumulative payments is {current_column_sum}."
            )
        development_factors[development_age_index] = (
            next_column_sum / current_column_sum
        )

    return development_factors


def complete_cumulative_payments(
    triangle: Triangle,
    development_factors: npt.ArrayLike | None = None,
) -> FloatArray:
    """Project future cumulative payments to complete the square triangle.

    Observed cells on and above the latest diagonal are kept unchanged. Future
    cells below the latest diagonal are filled recursively by multiplying the
    previous development age by the corresponding development factor through
    development age ``n``.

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
        Square array of shape ``(n, n)`` holding observed and predicted
        cumulative payments through the last observed development age ``n``.

    Raises
    ------
    ValueError
        If supplied ``development_factors`` do not have length ``n - 1`` or
        contain non-finite values.
    """
    factors = _resolve_development_factors(triangle, development_factors)
    completed_cumulative_payments = triangle.cumulative_payments.copy()
    number_of_accident_years = triangle.number_of_accident_years
    number_of_development_ages = triangle.number_of_development_ages

    for accident_year_index in range(number_of_accident_years):
        latest_development_age = int(
            triangle.latest_development_ages[accident_year_index]
        )
        for development_age_index in range(
            latest_development_age, number_of_development_ages
        ):
            completed_cumulative_payments[
                accident_year_index, development_age_index
            ] = (
                completed_cumulative_payments[
                    accident_year_index, development_age_index - 1
                ]
                * factors[development_age_index - 1]
            )

    return completed_cumulative_payments


def compute_ultimate_claims(
    triangle: Triangle,
    development_factors: npt.ArrayLike | None = None,
    tail_factor: float = 1.0,
) -> FloatArray:
    """Compute chain-ladder estimated ultimate claims for each accident year.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims run-off triangle.
    development_factors : array-like, optional
        Precomputed development factors ``f_1, ..., f_{n-1}``. When omitted,
        the factors are estimated from ``triangle``.
    tail_factor : float, default=1.0
        Development factor applied after the last observed development age ``n``.
        A value of 1.0 assumes no further development beyond age ``n``.

    Returns
    -------
    FloatArray
        Estimated ultimate claims for each accident year.

    Raises
    ------
    ValueError
        If ``tail_factor`` is not finite and strictly positive, or if
        ``development_factors`` are invalid.
    """
    validated_tail_factor = _validate_tail_factor(tail_factor)
    completed_cumulative_payments = complete_cumulative_payments(
        triangle=triangle,
        development_factors=development_factors,
    )
    return np.asarray(
        completed_cumulative_payments[:, -1] * validated_tail_factor, dtype=float
    )


def compute_reserves(
    triangle: Triangle,
    development_factors: npt.ArrayLike | None = None,
    tail_factor: float = 1.0,
) -> FloatArray:
    """Compute chain-ladder outstanding reserve estimates per accident year.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims run-off triangle.
    development_factors : array-like, optional
        Precomputed development factors ``f_1, ..., f_{n-1}``. When omitted,
        the factors are estimated from ``triangle``.
    tail_factor : float, default=1.0
        Development factor applied after the last observed development age ``n``.

    Returns
    -------
    FloatArray
        Estimated outstanding claims reserves ``R_i`` for each accident year.
    """
    ultimate_claims = compute_ultimate_claims(
        triangle=triangle,
        development_factors=development_factors,
        tail_factor=tail_factor,
    )
    return np.asarray(
        ultimate_claims - triangle.latest_cumulative_payments, dtype=float
    )


def compute_total_reserve(
    triangle: Triangle,
    development_factors: npt.ArrayLike | None = None,
    tail_factor: float = 1.0,
) -> float:
    """Compute the chain-ladder total outstanding reserve across all accident years.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims run-off triangle.
    development_factors : array-like, optional
        Precomputed development factors ``f_1, ..., f_{n-1}``. When omitted,
        the factors are estimated from ``triangle``.
    tail_factor : float, default=1.0
        Development factor applied after the last observed development age ``n``.

    Returns
    -------
    float
        Total outstanding claims reserve ``R = sum_i R_i``.
    """
    reserves = compute_reserves(
        triangle=triangle,
        development_factors=development_factors,
        tail_factor=tail_factor,
    )
    return float(np.sum(reserves))


class ChainLadder:
    """Deterministic chain-ladder reserving method following ``ReservingMethod``.

    Parameters
    ----------
    tail_factor : float, default=1.0
        Optional development factor applied after the last observed development
        age ``n``. Default 1.0 means no development beyond age ``n``.

    Raises
    ------
    ValueError
        If ``tail_factor`` is not finite and strictly positive.
    """

    def __init__(self, tail_factor: float = 1.0) -> None:
        self._tail_factor = _validate_tail_factor(tail_factor)

    @property
    def tail_factor(self) -> float:
        """Development factor applied beyond the last observed development age."""
        return self._tail_factor

    def estimate(self, triangle: Triangle) -> ReserveEstimate:
        """Estimate outstanding claims reserves using the chain-ladder method.

        Parameters
        ----------
        triangle : Triangle
            Observed cumulative claims run-off triangle.

        Returns
        -------
        ReserveEstimate
            Point estimates of ultimate claims and reserves, together with
            ``development_factors`` and ``completed_cumulative_payments``
            through the last observed development age.
        """
        development_factors = estimate_development_factors(triangle)
        completed_cumulative_payments = complete_cumulative_payments(
            triangle=triangle,
            development_factors=development_factors,
        )
        ultimate_claims = completed_cumulative_payments[:, -1] * self._tail_factor
        reserves = ultimate_claims - triangle.latest_cumulative_payments
        total_reserve = float(np.sum(reserves))

        return ReserveEstimate(
            method_name="Chain-ladder",
            accident_years=triangle.accident_years,
            ultimate_claims=ultimate_claims,
            reserves=reserves,
            total_reserve=total_reserve,
            development_factors=development_factors,
            completed_cumulative_payments=completed_cumulative_payments,
        )


def _resolve_development_factors(
    triangle: Triangle,
    development_factors: npt.ArrayLike | None,
) -> FloatArray:
    """Return validated development factors, estimating them when omitted."""
    if development_factors is None:
        return estimate_development_factors(triangle)

    raw_array = np.asarray(development_factors)
    if raw_array.dtype == bool:
        raise ValueError(
            "development_factors must contain numeric values, not booleans."
        )
    try:
        factors = np.array(raw_array, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "development_factors must be a one-dimensional sequence of numbers."
        ) from error

    expected_length = triangle.number_of_development_ages - 1
    if factors.ndim != 1:
        raise ValueError(
            f"development_factors must be one-dimensional, got shape {factors.shape}."
        )
    if len(factors) != expected_length:
        raise ValueError(
            f"Expected {expected_length} development factors to match the triangle, "
            f"got {len(factors)}."
        )
    if not np.all(np.isfinite(factors)):
        raise ValueError("development_factors must contain only finite numbers.")
    return factors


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

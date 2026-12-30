"""Bornhuetter-Ferguson claims reserving method.

This module implements the deterministic Bornhuetter-Ferguson method described in
England and Verrall (2002), Section 6.2. External prior estimates of ultimate
claims are combined with development factors estimated from the run-off triangle:

- ``expected_paid_proportions``: ``p_i = (tail_factor * prod_{k=d_i}^{n-1} f_k)^{-1}``
- ``reserves``: ``R_i = B_i * (1 - p_i)``
- ``ultimate_claims``: ``C_{i,n}^{BF} = C_{i,d_i} + R_i``

Variable names follow ``docs/notation.md``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from reserving.data import Triangle
from reserving.models.base import FloatArray, ReserveEstimate


def expected_ultimate_claims_from_premium(
    earned_premiums: npt.ArrayLike,
    assumed_loss_ratio: float | npt.ArrayLike,
) -> FloatArray:
    """Build prior expected ultimate claims from earned premiums and loss ratios.

    Parameters
    ----------
    earned_premiums : array-like
        One-dimensional sequence of non-negative earned premiums, one per accident
        year in the order of the triangle rows.
    assumed_loss_ratio : float or array-like
        Assumed ultimate loss ratio, either a single non-negative number applied
        to every accident year or one non-negative value per accident year.

    Returns
    -------
    FloatArray
        Prior expected ultimate claims ``B_i`` for each accident year.

    Raises
    ------
    ValueError
        If the premiums or loss ratios are not finite non-negative numbers, are
        empty, have more than one dimension, or have mismatched lengths.
    """
    premiums = _to_validated_non_negative_vector(
        earned_premiums,
        name="earned_premiums",
        minimum_length=1,
    )
    loss_ratios = _to_validated_loss_ratio(
        assumed_loss_ratio, expected_length=len(premiums)
    )
    return np.asarray(premiums * loss_ratios, dtype=float)


def compute_expected_paid_proportions(
    development_factors: npt.ArrayLike,
    tail_factor: float = 1.0,
) -> FloatArray:
    """Compute the expected paid proportion of ultimate claims per accident year.

    For accident year ``i`` with latest observed development age
    ``d_i = n + 1 - i``, the expected paid proportion is

    ``p_i = (tail_factor * prod_{k=d_i}^{n-1} f_k)^{-1}``.

    Parameters
    ----------
    development_factors : array-like
        Estimated chain-ladder development factors ``f_1, ..., f_{n-1}``, where
        ``f_k`` projects from development age ``k`` to ``k + 1``.
    tail_factor : float, default=1.0
        Development factor applied after the last observed development age ``n``.
        A value of 1.0 means no further development beyond age ``n``.

    Returns
    -------
    FloatArray
        Expected paid proportions ``p_i`` for accident years ``1, ..., n``.

    Raises
    ------
    ValueError
        If ``development_factors`` is empty, not one-dimensional, or contains
        non-positive or non-finite values, or if ``tail_factor`` is not finite
        and strictly positive.
    """
    factors = _to_validated_positive_vector(
        development_factors, name="development_factors", minimum_length=1
    )
    validated_tail_factor = _validate_tail_factor(tail_factor)

    # Reverse the factors so the cumulative product at index i multiplies the
    # remaining factors from latest age d_i = n - i up to n - 1.
    cumulative_development_factors = (
        np.concatenate(([1.0], np.cumprod(factors[::-1]))) * validated_tail_factor
    )
    return np.asarray(1.0 / cumulative_development_factors, dtype=float)


class BornhuetterFerguson:
    """Bornhuetter-Ferguson reserving method following ``ReservingMethod``.

    Parameters
    ----------
    expected_ultimate_claims : array-like
        External prior estimate of ultimate claims ``B_i`` for each accident year,
        ordered from the oldest to the youngest accident year.
    tail_factor : float, default=1.0
        Optional development factor applied after the last observed development
        age ``n``. Default 1.0 assumes no tail development beyond age ``n``.

    Raises
    ------
    ValueError
        If ``expected_ultimate_claims`` has fewer than two entries, is not
        one-dimensional, or contains negative or non-finite values, or if
        ``tail_factor`` is not finite and strictly positive.
    """

    def __init__(
        self,
        expected_ultimate_claims: npt.ArrayLike,
        tail_factor: float = 1.0,
    ) -> None:
        validated_expected_ultimate_claims = _to_validated_non_negative_vector(
            expected_ultimate_claims,
            name="expected_ultimate_claims",
            minimum_length=2,
        )
        validated_expected_ultimate_claims.setflags(write=False)
        self._expected_ultimate_claims = validated_expected_ultimate_claims
        self._tail_factor = _validate_tail_factor(tail_factor)

    @classmethod
    def from_premium(
        cls,
        earned_premiums: npt.ArrayLike,
        assumed_loss_ratio: float | npt.ArrayLike,
        tail_factor: float = 1.0,
    ) -> BornhuetterFerguson:
        """Create a Bornhuetter-Ferguson model from earned premiums and loss ratios.

        Parameters
        ----------
        earned_premiums : array-like
            Earned premiums for each accident year, from oldest to youngest.
        assumed_loss_ratio : float or array-like
            Single assumed loss ratio or one loss ratio per accident year.
        tail_factor : float, default=1.0
            Optional tail factor applied after the last observed development age.

        Returns
        -------
        BornhuetterFerguson
            Configured Bornhuetter-Ferguson model instance.
        """
        expected_ultimate_claims = expected_ultimate_claims_from_premium(
            earned_premiums=earned_premiums,
            assumed_loss_ratio=assumed_loss_ratio,
        )
        return cls(
            expected_ultimate_claims=expected_ultimate_claims,
            tail_factor=tail_factor,
        )

    @property
    def expected_ultimate_claims(self) -> FloatArray:
        """Read-only array of prior expected ultimate claims ``B_i``."""
        return self._expected_ultimate_claims

    @property
    def tail_factor(self) -> float:
        """Development factor applied beyond the last observed development age."""
        return self._tail_factor

    def estimate(self, triangle: Triangle) -> ReserveEstimate:
        """Estimate outstanding claims reserves using the Bornhuetter-Ferguson method.

        Parameters
        ----------
        triangle : Triangle
            Observed cumulative claims run-off triangle.

        Returns
        -------
        ReserveEstimate
            Deterministic reserve predictions, ultimate claims, estimated
            development factors, and completed cumulative payments through the
            last development age in the triangle.

        Raises
        ------
        ValueError
            If the length of ``expected_ultimate_claims`` does not match the
            number of accident years in ``triangle``, or if chain-ladder
            development factors cannot be estimated as strictly positive numbers.
        """
        number_of_accident_years = triangle.number_of_accident_years
        if len(self._expected_ultimate_claims) != number_of_accident_years:
            raise ValueError(
                f"Expected {number_of_accident_years} prior expected ultimate "
                f"claims values to match the triangle, got "
                f"{len(self._expected_ultimate_claims)}."
            )

        development_factors = _estimate_development_factors(triangle)
        expected_paid_proportions = compute_expected_paid_proportions(
            development_factors=development_factors,
            tail_factor=self._tail_factor,
        )

        reserves = self._expected_ultimate_claims * (1.0 - expected_paid_proportions)
        ultimate_claims = triangle.latest_cumulative_payments + reserves
        total_reserve = float(np.sum(reserves))
        completed_cumulative_payments = _complete_cumulative_payments(
            triangle=triangle,
            expected_ultimate_claims=self._expected_ultimate_claims,
            expected_paid_proportions=expected_paid_proportions,
        )

        return ReserveEstimate(
            method_name="Bornhuetter-Ferguson",
            accident_years=triangle.accident_years,
            ultimate_claims=ultimate_claims,
            reserves=reserves,
            total_reserve=total_reserve,
            development_factors=development_factors,
            completed_cumulative_payments=completed_cumulative_payments,
        )


def _estimate_development_factors(triangle: Triangle) -> FloatArray:
    """Estimate volume-weighted chain-ladder development factors from a triangle."""
    # TO DO: reuse chain-ladder development factor estimation from
    # reserving.models.chain_ladder once issue #9 is merged.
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
                f"sum of cumulative payments is {current_column_sum}."
            )
        development_factor = next_column_sum / current_column_sum
        if development_factor <= 0.0:
            raise ValueError(
                "Estimated development factor from development age "
                f"{development_age_index + 1} to {development_age_index + 2} "
                f"must be strictly positive, got {development_factor}."
            )
        development_factors[development_age_index] = development_factor

    return development_factors


def _complete_cumulative_payments(
    triangle: Triangle,
    expected_ultimate_claims: FloatArray,
    expected_paid_proportions: FloatArray,
) -> FloatArray:
    """Fill future cells of the cumulative triangle using the BF payment pattern."""
    completed_cumulative_payments = triangle.cumulative_payments.copy()
    number_of_accident_years = triangle.number_of_accident_years
    latest_cumulative_payments = triangle.latest_cumulative_payments

    # expected_paid_proportions is ordered by accident year (latest ages n, ..., 1),
    # so reversing it gives the expected cumulative paid share at ages 1, ..., n.
    expected_paid_proportions_by_age = expected_paid_proportions[::-1]

    for accident_year_index in range(number_of_accident_years):
        latest_development_age = int(
            triangle.latest_development_ages[accident_year_index]
        )
        if latest_development_age >= number_of_accident_years:
            continue
        future_paid_proportions = expected_paid_proportions_by_age[
            latest_development_age:
        ]
        paid_proportion_at_latest_age = expected_paid_proportions[accident_year_index]
        completed_cumulative_payments[accident_year_index, latest_development_age:] = (
            latest_cumulative_payments[accident_year_index]
            + expected_ultimate_claims[accident_year_index]
            * (future_paid_proportions - paid_proportion_at_latest_age)
        )

    return completed_cumulative_payments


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


def _to_validated_non_negative_vector(
    values: npt.ArrayLike,
    name: str,
    minimum_length: int,
) -> FloatArray:
    """Convert an input into a finite, non-negative 1D float array."""
    array = _to_validated_finite_vector(
        values=values, name=name, minimum_length=minimum_length
    )
    if np.any(array < 0.0):
        raise ValueError(f"{name} must contain only non-negative values.")
    return array


def _to_validated_positive_vector(
    values: npt.ArrayLike,
    name: str,
    minimum_length: int,
) -> FloatArray:
    """Convert an input into a finite, strictly positive 1D float array."""
    array = _to_validated_finite_vector(
        values=values, name=name, minimum_length=minimum_length
    )
    if np.any(array <= 0.0):
        raise ValueError(f"{name} must contain only strictly positive values.")
    return array


def _to_validated_finite_vector(
    values: npt.ArrayLike,
    name: str,
    minimum_length: int,
) -> FloatArray:
    """Convert an input into a finite 1D float array of at least minimum_length."""
    try:
        raw_array = np.asarray(values)
        if raw_array.dtype == bool:
            raise ValueError(f"{name} must contain numeric values, not booleans.")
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


def _to_validated_loss_ratio(
    assumed_loss_ratio: float | npt.ArrayLike,
    expected_length: int,
) -> FloatArray:
    """Validate a scalar or per-year non-negative assumed loss ratio."""
    try:
        raw_array = np.asarray(assumed_loss_ratio)
        if raw_array.dtype == bool:
            raise ValueError("assumed_loss_ratio must be numeric, not boolean.")
        loss_ratio_array = np.array(raw_array, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "assumed_loss_ratio must be a number or a one-dimensional sequence of "
            "numbers."
        ) from error

    if loss_ratio_array.ndim == 0:
        scalar_value = float(loss_ratio_array)
        if not np.isfinite(scalar_value) or scalar_value < 0.0:
            raise ValueError(
                "assumed_loss_ratio must be finite and non-negative, got "
                f"{scalar_value}."
            )
        return np.full(expected_length, scalar_value, dtype=float)

    if loss_ratio_array.ndim != 1:
        raise ValueError(
            "assumed_loss_ratio must be a scalar or one-dimensional sequence, got "
            f"shape {loss_ratio_array.shape}."
        )
    if len(loss_ratio_array) != expected_length:
        raise ValueError(
            f"Expected {expected_length} loss ratio values to match earned_premiums, "
            f"got {len(loss_ratio_array)}."
        )
    if not np.all(np.isfinite(loss_ratio_array)) or np.any(loss_ratio_array < 0.0):
        raise ValueError(
            "assumed_loss_ratio must contain only finite non-negative values."
        )
    return loss_ratio_array

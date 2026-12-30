"""Distribution-free Mack prediction errors for individual accident years."""

import numpy as np

from reserving.data import Triangle
from reserving.models.base import FloatArray, ReserveEstimate
from reserving.models.chain_ladder import ChainLadder


def estimate_last_variance_parameter(variance_parameters: FloatArray) -> float:
    """Extrapolate the last Mack variance component.

    Parameters
    ----------
    variance_parameters : FloatArray
        Previously estimated variance components, excluding the last step.

    Returns
    -------
    float
        Final variance component according to Mack (1993), Section 3.

    Raises
    ------
    ValueError
        If fewer than two previous components are available.
    """
    if len(variance_parameters) < 2:
        raise ValueError(
            "At least two previous variance parameters are needed to extrapolate "
            "the last one. Supply last_variance_parameter for a smaller triangle."
        )

    previous_variance_parameter = float(variance_parameters[-1])
    second_previous_variance_parameter = float(variance_parameters[-2])

    # The minimum is zero if either of the preceding components is zero.
    if min(previous_variance_parameter, second_previous_variance_parameter) == 0:
        return 0.0

    return min(
        previous_variance_parameter**2 / second_previous_variance_parameter,
        previous_variance_parameter,
        second_previous_variance_parameter,
    )


def estimate_variance_parameters(
    triangle: Triangle,
    development_factors: FloatArray,
    last_variance_parameter: float | None = None,
) -> FloatArray:
    """Estimate the weighted variance components of the development factors.

    Parameters
    ----------
    triangle : Triangle
        Observed cumulative claims triangle.
    development_factors : FloatArray
        Volume-weighted chain-ladder factors.
    last_variance_parameter : float, optional
        Explicit final component; if omitted, apply Mack's extrapolation.

    Returns
    -------
    FloatArray
        One nonnegative variance parameter per development step.

    Raises
    ------
    ValueError
        If a required cumulative weight or factor is nonpositive, or the supplied
        final variance is negative or nonfinite.
    """
    cumulative_payments = triangle.cumulative_payments
    number_of_development_ages = triangle.number_of_development_ages
    number_of_development_steps = number_of_development_ages - 1
    if (
        development_factors.shape != (number_of_development_steps,)
        or not np.all(np.isfinite(development_factors))
        or np.any(development_factors <= 0)
    ):
        raise ValueError("Mack's model requires positive, finite development factors.")

    variance_parameters: FloatArray = np.empty(number_of_development_steps)

    for development_age_index in range(number_of_development_steps):
        number_of_observed_pairs = number_of_development_steps - development_age_index
        current_cumulative_payments = cumulative_payments[
            :number_of_observed_pairs, development_age_index
        ]
        if np.any(current_cumulative_payments <= 0):
            raise ValueError("Mack's model requires positive cumulative weights.")

        # The final step has only one pair and no residual degrees of freedom.
        if number_of_observed_pairs == 1:
            break

        next_cumulative_payments = cumulative_payments[
            :number_of_observed_pairs, development_age_index + 1
        ]
        individual_development_factors = (
            next_cumulative_payments / current_cumulative_payments
        )
        deviations = (
            individual_development_factors - development_factors[development_age_index]
        )
        variance_parameters[development_age_index] = np.sum(
            current_cumulative_payments * deviations**2
        ) / (number_of_observed_pairs - 1)

    if last_variance_parameter is None:
        last_variance_parameter = estimate_last_variance_parameter(
            variance_parameters[:-1]
        )
    if not np.isfinite(last_variance_parameter) or last_variance_parameter < 0:
        raise ValueError("The final variance parameter must be finite and nonnegative.")

    variance_parameters[-1] = last_variance_parameter
    return variance_parameters


def calculate_process_variance(
    triangle: Triangle,
    completed_cumulative_payments: FloatArray,
    development_factors: FloatArray,
    variance_parameters: FloatArray,
) -> FloatArray:
    """Estimate the process variance of each accident-year reserve.

    Parameters
    ----------
    triangle : Triangle
        Observed claims and latest development ages.
    completed_cumulative_payments : FloatArray
        Chain-ladder forecast through the final development age.
    development_factors : FloatArray
        Estimated development factors.
    variance_parameters : FloatArray
        Estimated Mack variance parameters.

    Returns
    -------
    FloatArray
        Process variance per accident year.
    """
    ultimate_claims = completed_cumulative_payments[:, -1]
    process_variance: FloatArray = np.zeros(triangle.number_of_accident_years)

    for accident_year_index, latest_development_age in enumerate(
        triangle.latest_development_ages
    ):
        # The first factor used is the one starting at the latest observed age.
        first_future_step_index = latest_development_age - 1
        future_cumulative_payments = completed_cumulative_payments[
            accident_year_index, first_future_step_index:-1
        ]
        if np.any(future_cumulative_payments <= 0):
            raise ValueError("Future cumulative weights must be positive for Mack.")

        future_development_factors = development_factors[first_future_step_index:]
        future_variance_parameters = variance_parameters[first_future_step_index:]
        ultimate_claim = ultimate_claims[accident_year_index]
        process_variance[accident_year_index] = ultimate_claim**2 * np.sum(
            future_variance_parameters
            / (future_development_factors**2 * future_cumulative_payments)
        )

    return process_variance


def calculate_estimation_variance(
    triangle: Triangle,
    completed_cumulative_payments: FloatArray,
    development_factors: FloatArray,
    variance_parameters: FloatArray,
) -> FloatArray:
    """Estimate the estimation variance of each accident-year reserve.

    Parameters
    ----------
    triangle : Triangle
        Observed claims and latest development ages.
    completed_cumulative_payments : FloatArray
        Chain-ladder forecast through the final development age.
    development_factors : FloatArray
        Estimated development factors.
    variance_parameters : FloatArray
        Estimated Mack variance parameters.

    Returns
    -------
    FloatArray
        Estimation variance per accident year.
    """
    cumulative_payments = triangle.cumulative_payments
    number_of_development_ages = triangle.number_of_development_ages
    observed_cumulative_payment_sums: FloatArray = np.empty(
        number_of_development_ages - 1
    )

    # Use the same observed pairs as the chain-ladder factor estimator.
    for development_age_index in range(number_of_development_ages - 1):
        number_of_observed_pairs = (
            number_of_development_ages - development_age_index - 1
        )
        observed_cumulative_payment_sums[development_age_index] = np.sum(
            cumulative_payments[:number_of_observed_pairs, development_age_index]
        )
    if np.any(observed_cumulative_payment_sums <= 0):
        raise ValueError("Mack's model requires positive observed cumulative sums.")

    ultimate_claims = completed_cumulative_payments[:, -1]
    estimation_variance: FloatArray = np.zeros(triangle.number_of_accident_years)

    for accident_year_index, latest_development_age in enumerate(
        triangle.latest_development_ages
    ):
        first_future_step_index = latest_development_age - 1
        future_development_factors = development_factors[first_future_step_index:]
        future_variance_parameters = variance_parameters[first_future_step_index:]
        future_observed_payment_sums = observed_cumulative_payment_sums[
            first_future_step_index:
        ]
        ultimate_claim = ultimate_claims[accident_year_index]
        estimation_variance[accident_year_index] = ultimate_claim**2 * np.sum(
            future_variance_parameters
            / (future_development_factors**2 * future_observed_payment_sums)
        )

    return estimation_variance


def calculate_prediction_errors(
    process_variance: FloatArray,
    estimation_variance: FloatArray,
) -> FloatArray:
    """Combine the process and estimation variances into prediction errors.

    Parameters
    ----------
    process_variance : FloatArray
        Process variances per accident year.
    estimation_variance : FloatArray
        Estimation variances for the same accident years.

    Returns
    -------
    FloatArray
        Root mean squared prediction error per accident year.
    """
    mean_squared_prediction_error = process_variance + estimation_variance
    return np.sqrt(mean_squared_prediction_error)


class Mack:
    """Mack reserving model without a tail factor.

    Parameters
    ----------
    last_variance_parameter : float, optional
        Explicit final variance component instead of Mack's extrapolation.
    """

    def __init__(self, last_variance_parameter: float | None = None) -> None:
        self.last_variance_parameter = last_variance_parameter

    def estimate(self, triangle: Triangle) -> ReserveEstimate:
        """Estimate reserves and individual accident-year prediction errors.

        Parameters
        ----------
        triangle : Triangle
            Observed claims triangle.

        Returns
        -------
        ReserveEstimate
            Chain-ladder estimates, separate variance components and individual
            prediction errors.
        """
        chain_ladder_estimate = ChainLadder().estimate(triangle)
        development_factors = chain_ladder_estimate.development_factors
        completed_cumulative_payments = (
            chain_ladder_estimate.completed_cumulative_payments
        )
        if development_factors is None or completed_cumulative_payments is None:
            raise ValueError("Mack's model requires completed chain-ladder results.")

        variance_parameters = estimate_variance_parameters(
            triangle, development_factors, self.last_variance_parameter
        )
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
        prediction_errors = calculate_prediction_errors(
            process_variance, estimation_variance
        )

        # Total prediction error requires the covariance adjustment in issue #11.
        return ReserveEstimate(
            method_name="Mack",
            accident_years=triangle.accident_years,
            ultimate_claims=chain_ladder_estimate.ultimate_claims,
            reserves=chain_ladder_estimate.reserves,
            total_reserve=chain_ladder_estimate.total_reserve,
            development_factors=development_factors,
            completed_cumulative_payments=completed_cumulative_payments,
            process_variance=process_variance,
            estimation_variance=estimation_variance,
            prediction_errors=prediction_errors,
        )

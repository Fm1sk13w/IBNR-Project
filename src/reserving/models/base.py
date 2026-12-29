"""Common result format and interface for reserving methods."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from reserving.data import Triangle

FloatArray = npt.NDArray[np.float64]

_ARRAY_FIELD_NAMES = (
    "ultimate_claims",
    "reserves",
    "prediction_errors",
    "simulated_total_reserves",
    "process_variance",
    "estimation_variance",
    "development_factors",
    "completed_cumulative_payments",
)


@dataclass(frozen=True, eq=False)
class ReserveEstimate:
    """Store the results of a reserving method.

    The result is read-only: fields cannot be reassigned and the arrays are
    read-only copies, so later code cannot change results by accident. An
    estimate is equal only to itself, because comparing arrays element by element
    does not give a single truth value.

    Attributes
    ----------
    method_name : str
        Name of the reserving method.
    accident_years : tuple of int
        Accident-year labels in the order of the triangle rows.
    ultimate_claims : FloatArray
        Estimated ultimate claims for each accident year.
    reserves : FloatArray
        Outstanding reserve estimates for each accident year.
    total_reserve : float
        Total outstanding reserve estimate.
    prediction_errors : FloatArray or None
        Prediction errors for individual accident years, if available.
    total_prediction_error : float or None
        Prediction error of the total reserve, if available.
    simulated_total_reserves : FloatArray or None
        Simulated total reserves for simulation-based methods.
    process_variance : FloatArray or None
        Process variance for each accident year, if available.
    estimation_variance : FloatArray or None
        Estimation variance for each accident year, if available.
    total_process_variance : float or None
        Process variance of the total reserve, if available.
    total_estimation_variance : float or None
        Estimation variance of the total reserve, including the covariances
        between accident years, if available.
    development_factors : FloatArray or None
        Estimated factors between successive development ages, if available.
    completed_cumulative_payments : FloatArray or None
        Observed and predicted cumulative payments through the last age,
        if available.
    """

    method_name: str
    accident_years: tuple[int, ...]
    ultimate_claims: FloatArray
    reserves: FloatArray
    total_reserve: float

    prediction_errors: FloatArray | None = None
    total_prediction_error: float | None = None
    simulated_total_reserves: FloatArray | None = None

    process_variance: FloatArray | None = None
    estimation_variance: FloatArray | None = None
    total_process_variance: float | None = None
    total_estimation_variance: float | None = None
    development_factors: FloatArray | None = None
    completed_cumulative_payments: FloatArray | None = None

    def __post_init__(self) -> None:
        """Replace every array with a read-only copy."""
        for field_name in _ARRAY_FIELD_NAMES:
            values = getattr(self, field_name)
            if values is None:
                continue
            read_only_values = np.array(values, dtype=float)
            read_only_values.setflags(write=False)
            # A frozen dataclass only allows assignment through object.__setattr__.
            object.__setattr__(self, field_name, read_only_values)


class ReservingMethod(Protocol):
    """Common interface of all reserving models."""

    def estimate(self, triangle: Triangle) -> ReserveEstimate:
        """Estimate outstanding claims from a run-off triangle.

        Parameters
        ----------
        triangle : Triangle
            Observed claims data.

        Returns
        -------
        ReserveEstimate
            Reserve predictions and any available uncertainty estimates.
        """
        ...


def estimates_to_dataframe(
    estimates: ReserveEstimate | Sequence[ReserveEstimate],
) -> pd.DataFrame:
    """Convert one or several reserve estimates into a comparison table.

    Parameters
    ----------
    estimates : ReserveEstimate or sequence of ReserveEstimate
        Model results to summarize.

    Returns
    -------
    pandas.DataFrame
        One row per accident year and one total row per model.
        Missing prediction errors are represented by NaN.
    """
    if isinstance(estimates, ReserveEstimate):
        estimates = [estimates]

    rows: list[dict[str, str | int | float]] = []

    for estimate in estimates:
        # Keep the original accident-year labels instead of array indices.
        for accident_year_index, accident_year in enumerate(estimate.accident_years):
            prediction_error = (
                float(estimate.prediction_errors[accident_year_index])
                if estimate.prediction_errors is not None
                else np.nan
            )
            rows.append(
                {
                    "method_name": estimate.method_name,
                    "accident_year": accident_year,
                    "ultimate_claims": float(
                        estimate.ultimate_claims[accident_year_index]
                    ),
                    "reserves": float(estimate.reserves[accident_year_index]),
                    "prediction_errors": prediction_error,
                }
            )

        # The total prediction error is supplied by the model, not obtained
        # by summing individual errors, which may depend on common parameters.
        rows.append(
            {
                "method_name": estimate.method_name,
                "accident_year": "Total",
                "ultimate_claims": float(np.sum(estimate.ultimate_claims)),
                "reserves": estimate.total_reserve,
                "prediction_errors": (
                    estimate.total_prediction_error
                    if estimate.total_prediction_error is not None
                    else np.nan
                ),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "method_name",
            "accident_year",
            "ultimate_claims",
            "reserves",
            "prediction_errors",
        ],
    )

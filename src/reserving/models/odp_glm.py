"""Over-dispersed Poisson GLM for claims reserving and analytic prediction errors.

This module implements the over-dispersed Poisson chain-ladder generalized linear
model and its analytic mean squared error of prediction (MSEP) formulas from
England and Verrall (2002), Sections 2.3 and 7.2 (Equations 7.1 to 7.9):

- Model specification (Equations 7.1 and 7.3):
  ``E[X_{i,k}] = m_{i,k}``, ``Var[X_{i,k}] = phi * m_{i,k}``, with log link
  ``log(m_{i,k}) = c + alpha_i + beta_k`` and corner constraints
  ``alpha_1 = beta_1 = 0``.
- Quasi-likelihood fitting (Section 2.3.5):
  Incremental payments are fitted with ``statsmodels`` using the Poisson family
  and logarithmic link. Isolated negative incremental payments (such as cell
  (2, 7) = -103 in RAA) are retained directly without dropping or reweighting
  them. A positive fitted mean in every cell requires strictly positive observed
  accident-year sums and chain-ladder development factors greater than 1.
- Over-dispersion parameter ``dispersion_parameter`` (``phi``):
  By default (``dispersion_method="pearson"``), ``phi`` is estimated from the
  Pearson chi-square statistic divided by residual degrees of freedom
  ``df = n * (n + 1) / 2 - (2n - 1)``. Setting
  ``dispersion_method="deviance"`` uses the quasi-Poisson deviance divided by
  ``df`` (setting ``X * log(X / m) = 0`` for ``X <= 0``), which reproduces the
  S-PLUS dispersion and prediction errors reported in England and Verrall (2002),
  Tables 2 and 3.
- Analytic prediction errors (Equations 7.7 to 7.9):
  For future cells ``Delta`` with design matrix ``X_future`` and fitted
  parameter covariance matrix ``Cov(theta_hat) = phi * (X_obs^T W X_obs)^{-1}``,
  the covariance matrix of future linear predictors is
  ``Cov(eta_hat) = X_future @ Cov(theta_hat) @ X_future^T``. Process variance
  sums ``phi * m_hat_{i,k}`` and estimation variance evaluates the quadratic
  forms ``m_hat^T @ Cov(eta_hat) @ m_hat`` per accident year (Equation 7.8) and
  across all future cells (Equation 7.9).

Variable names follow ``docs/notation.md``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.generalized_linear_model import GLMResultsWrapper
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from reserving.data import Triangle
from reserving.models.base import FloatArray, ReserveEstimate
from reserving.models.chain_ladder import estimate_development_factors

DispersionMethod = Literal["pearson", "deviance"]
_VALID_DISPERSION_METHODS: tuple[DispersionMethod, ...] = ("pearson", "deviance")


def build_design_matrix(
    accident_year_indices: npt.ArrayLike,
    development_age_indices: npt.ArrayLike,
    accident_years: Sequence[int],
    number_of_development_ages: int,
) -> pd.DataFrame:
    """Build the corner-constrained chain-ladder GLM design matrix.

    Uses corner constraints ``alpha_1 = 0`` and ``beta_1 = 0`` matching England
    and Verrall (2002), Section 2.3.4: an intercept column followed by
    ``n - 1`` accident-year indicator columns and ``n - 1`` development-age
    indicator columns.

    Parameters
    ----------
    accident_year_indices : array-like
        Zero-based row indices for each cell.
    development_age_indices : array-like
        Zero-based column indices for each cell.
    accident_years : sequence of int
        Labels of all ``n`` accident years in triangle order.
    number_of_development_ages : int
        Total number of development ages ``n``.

    Returns
    -------
    pandas.DataFrame
        Design matrix with ``1 + 2 * (n - 1)`` columns.
    """
    row_indices = np.asarray(accident_year_indices, dtype=int)
    column_indices = np.asarray(development_age_indices, dtype=int)
    number_of_accident_years = len(accident_years)
    number_of_rows = len(row_indices)
    number_of_parameters = (
        1 + (number_of_accident_years - 1) + (number_of_development_ages - 1)
    )

    matrix = np.zeros((number_of_rows, number_of_parameters), dtype=float)
    matrix[:, 0] = 1.0

    nonzero_rows = row_indices > 0
    if np.any(nonzero_rows):
        matrix[np.nonzero(nonzero_rows)[0], row_indices[nonzero_rows]] = 1.0

    nonzero_columns = column_indices > 0
    if np.any(nonzero_columns):
        column_offset = number_of_accident_years - 1
        matrix[
            np.nonzero(nonzero_columns)[0],
            column_offset + column_indices[nonzero_columns],
        ] = 1.0

    column_names = (
        ["intercept"]
        + [f"accident_year_{accident_year}" for accident_year in accident_years[1:]]
        + [
            f"development_age_{development_age}"
            for development_age in range(2, number_of_development_ages + 1)
        ]
    )
    return pd.DataFrame(matrix, columns=column_names)


def compute_dispersion_parameter(
    observed_incremental_payments: npt.ArrayLike,
    fitted_incremental_payments: npt.ArrayLike,
    degrees_of_freedom: int,
    method: DispersionMethod = "pearson",
) -> float:
    """Estimate the over-dispersion parameter ``phi`` from fitted increments.

    Parameters
    ----------
    observed_incremental_payments : array-like
        Observed incremental payments ``X_{i,k}`` for cells in the visible
        triangle.
    fitted_incremental_payments : array-like
        Positive fitted means ``m_hat_{i,k}`` for the same cells.
    degrees_of_freedom : int
        Residual degrees of freedom ``n * (n + 1) / 2 - (2n - 1)``.
    method : {"pearson", "deviance"}, default="pearson"
        ``"pearson"`` divides the Pearson chi-square statistic by
        ``degrees_of_freedom``; ``"deviance"`` divides the quasi-Poisson
        deviance (setting ``X * log(X / m) = 0`` for ``X <= 0``) by
        ``degrees_of_freedom``.

    Returns
    -------
    float
        Non-negative over-dispersion estimate ``phi``.

    Raises
    ------
    ValueError
        If ``method`` is unknown, ``degrees_of_freedom <= 0``, input shapes do
        not match, or fitted values are not strictly positive.
    """
    _validate_dispersion_method(method)
    if degrees_of_freedom <= 0:
        raise ValueError(
            f"degrees_of_freedom must be strictly positive, got {degrees_of_freedom}."
        )

    observed = np.asarray(observed_incremental_payments, dtype=float)
    fitted = np.asarray(fitted_incremental_payments, dtype=float)
    if observed.shape != fitted.shape or observed.ndim != 1:
        raise ValueError(
            "observed_incremental_payments and fitted_incremental_payments must "
            "be one-dimensional arrays with matching lengths."
        )
    if not np.all(np.isfinite(fitted)) or np.any(fitted <= 0.0):
        raise ValueError(
            "fitted_incremental_payments must contain only finite positive values."
        )

    if method == "pearson":
        pearson_chi_square = float(np.sum((observed - fitted) ** 2 / fitted))
        return max(pearson_chi_square / degrees_of_freedom, 0.0)

    # Quasi-Poisson unit deviance sets X * log(X / m) = 0 whenever X <= 0,
    # which reproduces the dispersion in England and Verrall (2002), Table 2.
    positive_mask = observed > 0.0
    safe_ratio = np.where(positive_mask, observed / fitted, 1.0)
    log_term = np.where(positive_mask, observed * np.log(safe_ratio), 0.0)
    quasi_deviance = float(np.sum(2.0 * (log_term - (observed - fitted))))
    return max(quasi_deviance / degrees_of_freedom, 0.0)


def compute_analytic_prediction_variances(
    future_expected_incremental_payments: npt.ArrayLike,
    future_accident_year_indices: npt.ArrayLike,
    future_design_matrix: pd.DataFrame | npt.ArrayLike,
    parameter_covariance: npt.ArrayLike,
    dispersion_parameter: float,
    number_of_accident_years: int,
) -> tuple[FloatArray, FloatArray, float, float]:
    """Compute analytic ODP GLM process and estimation variances (Equations 7.8-7.9).

    Implements England and Verrall (2002), Section 7.2.7 to 7.2.13:

    - Process variance of accident year ``i``:
      ``sum_{k in Delta_i} phi * m_hat_{i,k}``.
    - Estimation variance of accident year ``i`` (Equation 7.8):
      ``m_hat_{Delta_i}^T @ Cov(eta_hat_{Delta_i}) @ m_hat_{Delta_i}``,
      including both diagonal variances and within-year covariances.
    - Total process variance (Equation 7.9):
      ``sum_{(i,k) in Delta} phi * m_hat_{i,k}``.
    - Total estimation variance (Equation 7.9):
      ``m_hat_{Delta}^T @ Cov(eta_hat_{Delta}) @ m_hat_{Delta}``,
      including both within-year and cross-year covariances.

    Parameters
    ----------
    future_expected_incremental_payments : array-like
        Predicted incremental means ``m_hat_{i,k}`` for all future cells
        ``(i, k) in Delta``.
    future_accident_year_indices : array-like
        Zero-based accident-year index of each future cell.
    future_design_matrix : pandas.DataFrame or array-like
        Design matrix ``X_future`` evaluated at all future cells ``Delta``.
    parameter_covariance : array-like
        Estimated covariance matrix of the GLM parameters, already scaled by
        ``dispersion_parameter``.
    dispersion_parameter : float
        Estimated over-dispersion parameter ``phi``.
    number_of_accident_years : int
        Total number of accident years ``n``.

    Returns
    -------
    tuple of (FloatArray, FloatArray, float, float)
        ``(process_variance, estimation_variance, total_process_variance,
        total_estimation_variance)``.
    """
    future_means = np.asarray(future_expected_incremental_payments, dtype=float)
    row_indices = np.asarray(future_accident_year_indices, dtype=int)
    design_matrix = np.asarray(future_design_matrix, dtype=float)
    covariance = np.asarray(parameter_covariance, dtype=float)

    linear_predictor_covariance = design_matrix @ covariance @ design_matrix.T

    process_variance: FloatArray = np.zeros(number_of_accident_years, dtype=np.float64)
    estimation_variance: FloatArray = np.zeros(
        number_of_accident_years, dtype=np.float64
    )

    for accident_year_index in range(number_of_accident_years):
        cell_positions = np.nonzero(row_indices == accident_year_index)[0]
        if len(cell_positions) == 0:
            continue
        accident_year_means = future_means[cell_positions]
        accident_year_covariance = linear_predictor_covariance[
            np.ix_(cell_positions, cell_positions)
        ]
        process_variance[accident_year_index] = max(
            float(dispersion_parameter * np.sum(accident_year_means)), 0.0
        )
        estimation_variance[accident_year_index] = max(
            float(accident_year_means @ accident_year_covariance @ accident_year_means),
            0.0,
        )

    total_process_variance = max(
        float(dispersion_parameter * np.sum(future_means)), 0.0
    )
    total_estimation_variance = max(
        float(future_means @ linear_predictor_covariance @ future_means), 0.0
    )
    return (
        process_variance,
        estimation_variance,
        total_process_variance,
        total_estimation_variance,
    )


@dataclass(frozen=True, eq=False)
class OverDispersedPoissonFit:
    """Full fit artifact returned by ``OverDispersedPoissonGLM.fit``.

    Attributes
    ----------
    fitted_model : statsmodels.genmod.generalized_linear_model.GLMResultsWrapper
        Underlying fitted ``statsmodels`` Poisson GLM results object.
    dispersion_parameter : float
        Estimated over-dispersion parameter ``phi``.
    dispersion_method : {"pearson", "deviance"}
        Dispersion estimator used to compute ``dispersion_parameter``.
    expected_incremental_payments : FloatArray
        Read-only ``(n, n)`` array of fitted past and predicted future
        incremental payment means ``m_hat_{i,k}``.
    parameter_covariance : FloatArray
        Read-only parameter covariance matrix scaled by
        ``dispersion_parameter``.
    estimate : ReserveEstimate
        Standard reserving summary including analytic prediction errors and
        process/estimation variances.
    """

    fitted_model: GLMResultsWrapper
    dispersion_parameter: float
    dispersion_method: DispersionMethod
    expected_incremental_payments: FloatArray
    parameter_covariance: FloatArray
    estimate: ReserveEstimate

    def __post_init__(self) -> None:
        """Replace numpy arrays with read-only copies."""
        for field_name in ("expected_incremental_payments", "parameter_covariance"):
            read_only_copy = np.array(getattr(self, field_name), dtype=float)
            read_only_copy.setflags(write=False)
            object.__setattr__(self, field_name, read_only_copy)


class OverDispersedPoissonGLM:
    """Over-dispersed Poisson GLM reserving method following ``ReservingMethod``.

    Fits the log-linear Poisson quasi-likelihood model
    ``log(m_{i,k}) = c + alpha_i + beta_k`` (England and Verrall 2002, Sections
    2.3 and 7.2) to incremental payments and computes analytic prediction errors
    via Equations 7.7 to 7.9.

    Isolated negative incremental payments are retained directly under the
    quasi-likelihood formulation (Section 2.3.5) as long as all observed
    accident-year sums are strictly positive and all chain-ladder development
    factors are greater than 1.

    Parameters
    ----------
    dispersion_method : {"pearson", "deviance"}, default="pearson"
        Method used to estimate the over-dispersion parameter ``phi``.
        ``"pearson"`` uses Pearson chi-square divided by residual degrees of
        freedom (consistent with Appendix 3 and the bootstrap). ``"deviance"``
        uses quasi-Poisson deviance divided by residual degrees of freedom
        (reproducing England and Verrall, Tables 2 and 3).

    Raises
    ------
    ValueError
        If ``dispersion_method`` is not ``"pearson"`` or ``"deviance"``.
    """

    def __init__(self, dispersion_method: DispersionMethod = "pearson") -> None:
        _validate_dispersion_method(dispersion_method)
        self._dispersion_method: DispersionMethod = dispersion_method
        self._fitted_model: GLMResultsWrapper | None = None
        self._dispersion_parameter: float | None = None

    @property
    def dispersion_method(self) -> DispersionMethod:
        """Estimator used for the over-dispersion parameter ``phi``."""
        return self._dispersion_method

    @property
    def fitted_model(self) -> GLMResultsWrapper | None:
        """Most recently fitted ``statsmodels`` GLM results, or None before fit."""
        return self._fitted_model

    @property
    def dispersion_parameter(self) -> float | None:
        """Most recently estimated over-dispersion ``phi``, or None before fit."""
        return self._dispersion_parameter

    def fit(self, triangle: Triangle) -> OverDispersedPoissonFit:
        """Fit the over-dispersed Poisson GLM and return full fit details.

        Parameters
        ----------
        triangle : Triangle
            Observed cumulative claims run-off triangle with at least three
            accident years, strictly positive observed row and column sums of
            incremental payments, and development factors greater than 1.

        Returns
        -------
        OverDispersedPoissonFit
            Fitted ``statsmodels`` results, dispersion parameter, expected
            incremental payments, scaled parameter covariance, and
            ``ReserveEstimate``.

        Raises
        ------
        ValueError
            If the triangle has fewer than three accident years or has any
            non-positive observed row sum or column sum of incremental
            payments, or a development factor not greater than 1.
        RuntimeError
            If the ``statsmodels`` IRLS fit does not converge to finite
            parameter estimates.
        """
        number_of_accident_years = triangle.number_of_accident_years
        number_of_development_ages = triangle.number_of_development_ages
        if number_of_accident_years < 3:
            raise ValueError(
                "The over-dispersed Poisson GLM requires at least 3 accident "
                f"years for positive residual degrees of freedom, got "
                f"{number_of_accident_years}."
            )

        incremental_payments = triangle.to_incremental().to_numpy(dtype=float)
        _validate_positive_marginals(incremental_payments, triangle)

        # Positive row and column sums are not sufficient: every chain-ladder
        # factor must exceed 1, otherwise some fitted mean would not be positive.
        if np.any(estimate_development_factors(triangle) <= 1.0):
            raise ValueError(
                "Over-dispersed Poisson GLM requires all chain-ladder development "
                "factors to be greater than 1."
            )

        observed_mask = ~triangle.future_cells_mask
        future_mask = triangle.future_cells_mask
        observed_rows, observed_columns = np.where(observed_mask)
        future_rows, future_columns = np.where(future_mask)
        observed_increments = incremental_payments[observed_rows, observed_columns]

        observed_design_matrix = build_design_matrix(
            accident_year_indices=observed_rows,
            development_age_indices=observed_columns,
            accident_years=triangle.accident_years,
            number_of_development_ages=number_of_development_ages,
        )
        future_design_matrix = build_design_matrix(
            accident_year_indices=future_rows,
            development_age_indices=future_columns,
            accident_years=triangle.accident_years,
            number_of_development_ages=number_of_development_ages,
        )

        glm = sm.GLM(
            observed_increments,
            observed_design_matrix,
            family=sm.families.Poisson(link=sm.families.links.Log()),
        )
        with warnings.catch_warnings():
            # An exact zero-residual triangle has zero deviance and triggers a
            # spurious PerfectSeparationWarning despite positive marginals.
            warnings.simplefilter("ignore", PerfectSeparationWarning)
            fitted_model = glm.fit(
                scale="X2",
                tol_criterion="params",
            )

        if not fitted_model.converged or not np.all(np.isfinite(fitted_model.params)):
            raise RuntimeError(
                "Over-dispersed Poisson GLM failed to converge to finite parameters."
            )

        fitted_observed_means = np.asarray(fitted_model.fittedvalues, dtype=float)
        degrees_of_freedom = int(fitted_model.df_resid)
        dispersion_parameter = compute_dispersion_parameter(
            observed_incremental_payments=observed_increments,
            fitted_incremental_payments=fitted_observed_means,
            degrees_of_freedom=degrees_of_freedom,
            method=self._dispersion_method,
        )

        # Use normalized_cov_params * phi so zero-dispersion triangles remain
        # well-defined and both Pearson and deviance scales share the same path.
        parameter_covariance: FloatArray = (
            np.asarray(fitted_model.normalized_cov_params, dtype=np.float64)
            * dispersion_parameter
        )

        future_means: FloatArray = np.asarray(
            fitted_model.predict(future_design_matrix), dtype=np.float64
        )
        expected_incremental_payments: FloatArray = np.empty(
            (number_of_accident_years, number_of_development_ages), dtype=np.float64
        )
        expected_incremental_payments[observed_rows, observed_columns] = (
            fitted_observed_means
        )
        expected_incremental_payments[future_rows, future_columns] = future_means

        future_increment_grid: FloatArray = np.zeros(
            (number_of_accident_years, number_of_development_ages), dtype=np.float64
        )
        future_increment_grid[future_rows, future_columns] = future_means
        reserves: FloatArray = np.asarray(
            np.sum(future_increment_grid, axis=1), dtype=np.float64
        )
        ultimate_claims: FloatArray = np.asarray(
            triangle.latest_cumulative_payments + reserves, dtype=np.float64
        )
        total_reserve = float(np.sum(reserves))

        completed_cumulative_payments = _build_completed_cumulative_payments(
            triangle=triangle,
            future_increment_grid=future_increment_grid,
        )

        (
            process_variance,
            estimation_variance,
            total_process_variance,
            total_estimation_variance,
        ) = compute_analytic_prediction_variances(
            future_expected_incremental_payments=future_means,
            future_accident_year_indices=future_rows,
            future_design_matrix=future_design_matrix,
            parameter_covariance=parameter_covariance,
            dispersion_parameter=dispersion_parameter,
            number_of_accident_years=number_of_accident_years,
        )
        prediction_errors = np.sqrt(process_variance + estimation_variance)
        total_prediction_error = float(
            np.sqrt(total_process_variance + total_estimation_variance)
        )

        estimate = ReserveEstimate(
            method_name="Over-dispersed Poisson GLM",
            accident_years=triangle.accident_years,
            ultimate_claims=ultimate_claims,
            reserves=reserves,
            total_reserve=total_reserve,
            prediction_errors=prediction_errors,
            total_prediction_error=total_prediction_error,
            process_variance=process_variance,
            estimation_variance=estimation_variance,
            total_process_variance=total_process_variance,
            total_estimation_variance=total_estimation_variance,
            completed_cumulative_payments=completed_cumulative_payments,
        )

        self._fitted_model = fitted_model
        self._dispersion_parameter = dispersion_parameter

        return OverDispersedPoissonFit(
            fitted_model=fitted_model,
            dispersion_parameter=dispersion_parameter,
            dispersion_method=self._dispersion_method,
            expected_incremental_payments=expected_incremental_payments,
            parameter_covariance=parameter_covariance,
            estimate=estimate,
        )

    def estimate(self, triangle: Triangle) -> ReserveEstimate:
        """Fit the over-dispersed Poisson GLM and return a ``ReserveEstimate``.

        Parameters
        ----------
        triangle : Triangle
            Observed cumulative claims run-off triangle.

        Returns
        -------
        ReserveEstimate
            Predicted reserves, ultimate claims, completed cumulative payments,
            and analytic process/estimation variances and prediction errors.
        """
        return self.fit(triangle).estimate


def _validate_dispersion_method(method: str) -> None:
    """Validate that the requested dispersion estimator is supported."""
    if method not in _VALID_DISPERSION_METHODS:
        raise ValueError(
            "dispersion_method must be one of "
            f"{_VALID_DISPERSION_METHODS}, got {method!r}."
        )


def _validate_positive_marginals(
    incremental_payments: FloatArray,
    triangle: Triangle,
) -> None:
    """Ensure every observed row sum and column sum is strictly positive."""
    row_sums = triangle.latest_cumulative_payments
    if np.any(row_sums <= 0.0):
        invalid_years = [
            triangle.accident_years[index] for index in np.nonzero(row_sums <= 0.0)[0]
        ]
        raise ValueError(
            "Over-dispersed Poisson GLM requires strictly positive observed "
            f"accident-year sums; non-positive for accident year(s) {invalid_years}."
        )

    column_sums = np.nansum(incremental_payments, axis=0)
    if np.any(column_sums <= 0.0):
        invalid_ages = [int(index + 1) for index in np.nonzero(column_sums <= 0.0)[0]]
        raise ValueError(
            "Over-dispersed Poisson GLM requires strictly positive observed "
            f"development-age column sums; non-positive for age(s) {invalid_ages}."
        )


def _build_completed_cumulative_payments(
    triangle: Triangle,
    future_increment_grid: FloatArray,
) -> FloatArray:
    """Combine observed cumulative payments with predicted future increments."""
    completed = triangle.cumulative_payments.copy()
    number_of_accident_years = triangle.number_of_accident_years
    latest_cumulative_payments = triangle.latest_cumulative_payments

    for accident_year_index in range(number_of_accident_years):
        latest_development_age = int(
            triangle.latest_development_ages[accident_year_index]
        )
        if latest_development_age >= number_of_accident_years:
            continue
        future_cumulative = latest_cumulative_payments[accident_year_index] + np.cumsum(
            future_increment_grid[accident_year_index, latest_development_age:]
        )
        completed[accident_year_index, latest_development_age:] = future_cumulative

    return completed

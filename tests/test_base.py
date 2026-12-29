"""Tests for the shared reserving interface and comparison table."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reserving.data import Triangle
from reserving.models.base import (
    ReserveEstimate,
    ReservingMethod,
    estimates_to_dataframe,
)


class DummyMethod:
    """Return fixed example predictions for a two-year triangle."""

    def estimate(self, triangle: Triangle) -> ReserveEstimate:
        """Return illustrative point estimates without fitting a model."""
        return ReserveEstimate(
            method_name="Dummy",
            accident_years=triangle.accident_years,
            ultimate_claims=np.array([150.0, 170.0]),
            reserves=np.array([0.0, 60.0]),
            total_reserve=60.0,
        )


def test_dummy_method_and_single_estimate_dataframe() -> None:
    triangle = Triangle.from_cumulative(
        [[100.0, 150.0], [110.0, np.nan]],
        accident_years=[2024, 2025],
    )
    method: ReservingMethod = DummyMethod()
    estimate = method.estimate(triangle)

    assert isinstance(estimate, ReserveEstimate)
    assert estimate.accident_years == (2024, 2025)
    assert estimate.total_reserve == 60.0
    assert estimate.prediction_errors is None
    assert estimate.total_prediction_error is None
    assert estimate.simulated_total_reserves is None
    assert estimate.total_process_variance is None
    assert estimate.total_estimation_variance is None

    expected_table = pd.DataFrame(
        {
            "method_name": ["Dummy", "Dummy", "Dummy"],
            "accident_year": [2024, 2025, "Total"],
            "ultimate_claims": [150.0, 170.0, 320.0],
            "reserves": [0.0, 60.0, 60.0],
            "prediction_errors": [np.nan, np.nan, np.nan],
        }
    )
    pd.testing.assert_frame_equal(estimates_to_dataframe(estimate), expected_table)


def test_reserve_estimate_is_read_only() -> None:
    reserves = np.array([0.0, 60.0])
    estimate = ReserveEstimate(
        method_name="Dummy",
        accident_years=(2024, 2025),
        ultimate_claims=np.array([150.0, 170.0]),
        reserves=reserves,
        total_reserve=60.0,
    )

    # The estimate keeps its own copy, independent of the array of the caller.
    reserves[1] = -1.0

    assert estimate.reserves[1] == 60.0
    with pytest.raises(ValueError, match="read-only"):
        estimate.reserves[1] = -1.0
    with pytest.raises(FrozenInstanceError):
        estimate.total_reserve = -1.0


def test_multiple_estimates_dataframe() -> None:
    triangle = Triangle.from_cumulative(
        [[100.0, 150.0], [110.0, np.nan]],
        accident_years=[2024, 2025],
    )
    point_estimate = DummyMethod().estimate(triangle)
    stochastic_estimate = ReserveEstimate(
        method_name="Dummy stochastic",
        accident_years=triangle.accident_years,
        ultimate_claims=np.array([150.0, 170.0]),
        reserves=np.array([0.0, 60.0]),
        total_reserve=60.0,
        prediction_errors=np.array([0.0, 12.0]),
        total_prediction_error=12.0,
    )

    table = estimates_to_dataframe([point_estimate, stochastic_estimate])

    assert len(table) == 6
    assert table["method_name"].tolist() == ["Dummy"] * 3 + ["Dummy stochastic"] * 3
    assert table["accident_year"].tolist() == [2024, 2025, "Total"] * 2
    assert table.loc[:2, "prediction_errors"].isna().all()
    np.testing.assert_array_equal(
        table.loc[3:, "prediction_errors"].to_numpy(), [0.0, 12.0, 12.0]
    )

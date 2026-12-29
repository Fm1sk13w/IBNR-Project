"""Smoke tests for the three claims triangle plots."""

import matplotlib
import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes

from reserving.data import NegativeIncrementalPaymentsWarning, Triangle
from reserving.data.example_triangles import load_genins_triangle, load_raa_triangle
from reserving.visualization.triangle_plots import (
    plot_cumulative_development_curves,
    plot_individual_development_factors,
    plot_triangle_heatmap,
)

matplotlib.use("Agg")


def _check_plots(triangle: Triangle, use_existing_axes: bool) -> None:
    """Exercise all three helpers without opening interactive windows."""
    for plot_function in (
        plot_triangle_heatmap,
        plot_cumulative_development_curves,
        plot_individual_development_factors,
    ):
        axes = plt.subplots()[1] if use_existing_axes else None
        try:
            result = plot_function(triangle, axes)
            assert isinstance(result, Axes)
            if axes is not None:
                assert result is axes
        finally:
            plt.close("all")


def test_genins_plots() -> None:
    _check_plots(load_genins_triangle(), use_existing_axes=False)


def test_raa_plots() -> None:
    with pytest.warns(NegativeIncrementalPaymentsWarning):
        triangle = load_raa_triangle()
    _check_plots(triangle, use_existing_axes=True)

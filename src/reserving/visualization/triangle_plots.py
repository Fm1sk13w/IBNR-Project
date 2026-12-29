"""Reusable plots of observed claims triangles and development factors."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import StrMethodFormatter

from reserving.data import Triangle


def plot_triangle_heatmap(
    triangle: Triangle,
    axes: Axes | None = None,
) -> Axes:
    """Plot observed cumulative claims as a labelled heatmap.

    Parameters
    ----------
    triangle : Triangle
        Observed claims triangle.
    axes : matplotlib.axes.Axes, optional
        Axes to draw on; create one when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the claims heatmap.
    """
    if axes is None:
        _, axes = plt.subplots(figsize=(8, 6), layout="constrained")

    cumulative_payments: np.ma.MaskedArray = np.ma.masked_array(
        triangle.cumulative_payments, mask=triangle.future_cells_mask
    )
    development_ages = np.arange(1, triangle.number_of_development_ages + 1)

    # Future cells must look different from observed payments, including zero.
    colour_map = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
    heatmap = axes.imshow(
        cumulative_payments, cmap=colour_map, interpolation="none", aspect="auto"
    )
    colour_bar = axes.figure.colorbar(heatmap, ax=axes)
    colour_bar.set_label("Cumulative payments (source units)")
    colour_bar.formatter = StrMethodFormatter("{x:,.0f}")
    colour_bar.update_ticks()

    axes.set_xticks(development_ages - 1, labels=development_ages)
    axes.set_yticks(
        np.arange(triangle.number_of_accident_years),
        labels=[str(accident_year) for accident_year in triangle.accident_years],
    )
    axes.set_xlabel("Development age")
    axes.set_ylabel("Accident year")
    axes.set_title("Observed cumulative claims")
    return axes


def plot_cumulative_development_curves(
    triangle: Triangle,
    axes: Axes | None = None,
) -> Axes:
    """Plot observed cumulative payments by development age for each accident year.

    Parameters
    ----------
    triangle : Triangle
        Observed claims triangle.
    axes : matplotlib.axes.Axes, optional
        Axes to draw on; create one when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the cumulative development curves.
    """
    if axes is None:
        _, axes = plt.subplots(figsize=(8, 5), layout="constrained")

    cumulative_payments = triangle.cumulative_payments
    colour_map = plt.get_cmap("tab10")
    for accident_year_index, accident_year in enumerate(triangle.accident_years):
        latest_development_age = triangle.latest_development_ages[accident_year_index]
        development_ages = np.arange(1, latest_development_age + 1)

        # Each line ends at the latest observed payment for that accident year.
        axes.plot(
            development_ages,
            cumulative_payments[accident_year_index, :latest_development_age],
            marker="o",
            markersize=4,
            color=colour_map(accident_year_index % colour_map.N),
            label=str(accident_year),
        )

    axes.set_xticks(np.arange(1, triangle.number_of_development_ages + 1))
    axes.set_xlabel("Development age")
    axes.set_ylabel("Cumulative payments (source units)")
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.set_title("Cumulative development curves")
    axes.grid(axis="y", alpha=0.25)
    axes.legend(title="Accident year", loc="upper left", bbox_to_anchor=(1, 1))
    return axes


def plot_individual_development_factors(
    triangle: Triangle,
    axes: Axes | None = None,
) -> Axes:
    """Plot observed individual development ratios by starting development age.

    Parameters
    ----------
    triangle : Triangle
        Observed claims triangle.
    axes : matplotlib.axes.Axes, optional
        Axes to draw on; create one when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the observed development ratios.
    """
    if axes is None:
        _, axes = plt.subplots(figsize=(8, 5), layout="constrained")

    cumulative_payments = triangle.cumulative_payments
    colour_map = plt.get_cmap("tab10")
    for accident_year_index, accident_year in enumerate(triangle.accident_years):
        latest_development_age = triangle.latest_development_ages[accident_year_index]
        development_ages = np.arange(1, latest_development_age)
        current_cumulative_payments = cumulative_payments[
            accident_year_index, : latest_development_age - 1
        ]
        next_cumulative_payments = cumulative_payments[
            accident_year_index, 1:latest_development_age
        ]

        # Only observed pairs with a nonzero denominator define a ratio.
        valid_pairs = current_cumulative_payments != 0
        individual_development_factors = (
            next_cumulative_payments[valid_pairs]
            / current_cumulative_payments[valid_pairs]
        )
        if individual_development_factors.size:
            axes.scatter(
                development_ages[valid_pairs],
                individual_development_factors,
                color=colour_map(accident_year_index % colour_map.N),
                label=str(accident_year),
                s=30,
            )

    axes.axhline(1, color="#666666", linestyle="--", linewidth=1)
    axes.set_xticks(np.arange(1, triangle.number_of_development_ages))
    axes.set_xlabel("Starting development age")
    axes.set_ylabel("Individual development factor (dimensionless)")
    axes.set_title("Individual development factors")
    axes.grid(axis="y", alpha=0.25)
    if axes.get_legend_handles_labels()[0]:
        axes.legend(title="Accident year", loc="upper left", bbox_to_anchor=(1, 1))
    return axes

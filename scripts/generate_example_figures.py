"""Generate the six example plots for the GenIns and RAA triangles."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from reserving.data.example_triangles import load_genins_triangle, load_raa_triangle
from reserving.visualization.triangle_plots import (
    plot_cumulative_development_curves,
    plot_individual_development_factors,
    plot_triangle_heatmap,
)


def main() -> None:
    """Load both example triangles and save their plots in reports/figures."""
    matplotlib.use("Agg")

    # Resolve the output directory relative to the repository, not the terminal.
    repository_root = Path(__file__).resolve().parents[1]
    figure_directory = repository_root / "reports" / "figures"
    figure_directory.mkdir(parents=True, exist_ok=True)

    example_triangles = (
        ("GenIns", load_genins_triangle()),
        ("RAA", load_raa_triangle()),
    )
    plot_functions = (
        ("triangle_heatmap", plot_triangle_heatmap),
        ("cumulative_development_curves", plot_cumulative_development_curves),
        ("individual_development_factors", plot_individual_development_factors),
    )

    for dataset_name, triangle in example_triangles:
        for plot_name, plot_function in plot_functions:
            axes = plot_function(triangle)
            axes.set_title(f"{dataset_name} — {axes.get_title()}")
            figure_path = figure_directory / f"{dataset_name.lower()}_{plot_name}.png"
            figure = axes.figure
            figure.savefig(figure_path, dpi=180, facecolor="white")
            plt.close(figure)
            print(f"Saved {figure_path.relative_to(repository_root)}")


if __name__ == "__main__":
    main()

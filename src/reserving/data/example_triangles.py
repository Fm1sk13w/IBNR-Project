"""Load the published GenIns and RAA example triangles."""

from pathlib import Path

import pandas as pd

from reserving.data import Triangle

# In the project's editable-install layout, raw data live at the repository root.
_RAW_DATA_DIRECTORY = Path(__file__).resolve().parents[3] / "data" / "raw"


def load_genins_triangle() -> Triangle:
    """Load the GenIns cumulative claims triangle of Mack (1993).

    Returns
    -------
    Triangle
        Validated 10-year cumulative claims triangle from Table 1.
    """
    data_path = _RAW_DATA_DIRECTORY / "genins_cumulative.csv"
    cumulative_payments = pd.read_csv(data_path, index_col="accident_year")
    return Triangle.from_cumulative(cumulative_payments)


def load_raa_triangle() -> Triangle:
    """Load the RAA incremental claims triangle of England and Verrall (2002).

    Returns
    -------
    Triangle
        Validated 10-year cumulative claims triangle converted from Table 1.

    Warns
    -----
    NegativeIncrementalPaymentsWarning
        The source contains a negative increment at accident year 2, age 7.
    """
    data_path = _RAW_DATA_DIRECTORY / "raa_incremental.csv"
    incremental_payments = pd.read_csv(data_path, index_col="accident_year")
    return Triangle.from_incremental(incremental_payments)

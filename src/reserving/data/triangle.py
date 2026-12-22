"""Run-off triangle shared by all reserving methods.

The names follow ``docs/notation.md``. Rows are accident years and columns are
development ages, both counted from 1 in the formulas. A cell is observed when
``accident_year + development_age <= n + 1``, where ``n`` is the number of accident
years. All other cells lie in the future and are stored as NaN.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

# Differences smaller than this share of the cumulative value are rounding noise
# from floating point arithmetic, not real negative payments.
_RELATIVE_ROUNDING_TOLERANCE = 1e-9


class NegativeIncrementalPaymentsWarning(UserWarning):
    """A triangle contains at least one negative incremental payment."""


class Triangle:
    """Square run-off triangle of claims payments.

    The triangle is read-only: it keeps its own copy of the data, so changing the
    input afterwards has no effect.

    Parameters
    ----------
    cumulative_payments : array-like or pandas.DataFrame
        Square table of cumulative payments with NaN in the future cells. Rows are
        ordered from the oldest to the youngest accident year and columns from
        development age 1 to ``n``. Columns are read by position.
    accident_years : sequence of int, optional
        Consecutive, increasing labels of the accident years. When omitted, the
        index of a DataFrame is used, unless it is the default ``0, 1, 2, ...``
        index. In all other cases the labels are ``1, ..., n``.

    Raises
    ------
    ValueError
        If the table is not a numeric square of at least two rows, if the observed
        cells do not form a run-off triangle, or if the labels are invalid.

    Warns
    -----
    NegativeIncrementalPaymentsWarning
        If any incremental payment is negative.
    """

    def __init__(
        self,
        cumulative_payments: npt.ArrayLike | pd.DataFrame,
        accident_years: Sequence[int] | None = None,
    ) -> None:
        values = _to_validated_array(cumulative_payments)
        self._accident_years = _resolve_accident_years(
            cumulative_payments, accident_years, number_of_accident_years=len(values)
        )
        values.setflags(write=False)
        self._cumulative_payments = values
        self._warn_about_negative_increments()

    @classmethod
    def from_cumulative(
        cls,
        cumulative_payments: npt.ArrayLike | pd.DataFrame,
        accident_years: Sequence[int] | None = None,
    ) -> Triangle:
        """Create a triangle from cumulative payments.

        Parameters
        ----------
        cumulative_payments : array-like or pandas.DataFrame
            Square table of cumulative payments with NaN in the future cells.
        accident_years : sequence of int, optional
            Labels of the accident years, see the class description.

        Returns
        -------
        Triangle
            The validated triangle.
        """
        return cls(cumulative_payments, accident_years)

    @classmethod
    def from_incremental(
        cls,
        incremental_payments: npt.ArrayLike | pd.DataFrame,
        accident_years: Sequence[int] | None = None,
    ) -> Triangle:
        """Create a triangle from incremental payments.

        Parameters
        ----------
        incremental_payments : array-like or pandas.DataFrame
            Square table of the payments made at each development age, with NaN in
            the future cells.
        accident_years : sequence of int, optional
            Labels of the accident years, see the class description.

        Returns
        -------
        Triangle
            The validated triangle holding the cumulative payments.
        """
        # The shape is checked before summing, because a hole would turn all later
        # cumulative values into NaN and the error would point at the wrong cells.
        values = _to_validated_array(incremental_payments)
        resolved_accident_years = _resolve_accident_years(
            incremental_payments,
            accident_years,
            number_of_accident_years=len(values),
        )
        return cls(np.cumsum(values, axis=1), resolved_accident_years)

    @property
    def number_of_accident_years(self) -> int:
        """Number of accident years, ``n``."""
        return self._cumulative_payments.shape[0]

    @property
    def number_of_development_ages(self) -> int:
        """Number of development ages, equal to the number of accident years."""
        return self._cumulative_payments.shape[1]

    @property
    def accident_years(self) -> tuple[int, ...]:
        """Labels of the accident years, from the oldest to the youngest."""
        return self._accident_years

    @property
    def cumulative_payments(self) -> npt.NDArray[np.float64]:
        """Read-only array of cumulative payments, NaN in the future cells."""
        return self._cumulative_payments

    @property
    def latest_development_ages(self) -> npt.NDArray[np.int_]:
        """Latest observed development age of each accident year, ``d_i``.

        Ages count from 1, so the oldest accident year has age ``n`` and the
        youngest has age 1.
        """
        return np.arange(self.number_of_accident_years, 0, -1)

    @property
    def latest_cumulative_payments(self) -> npt.NDArray[np.float64]:
        """Latest observed cumulative payments of each accident year."""
        accident_year_indices = np.arange(self.number_of_accident_years)
        development_age_indices = self.latest_development_ages - 1
        return self._cumulative_payments[accident_year_indices, development_age_indices]

    @property
    def future_cells_mask(self) -> npt.NDArray[np.bool_]:
        """Boolean array that is True for the cells not observed yet."""
        return _build_future_cells_mask(self.number_of_accident_years)

    def to_cumulative(self) -> pd.DataFrame:
        """Return the cumulative payments as a labelled table.

        Returns
        -------
        pandas.DataFrame
            A copy of the data, indexed by accident year, with one column for each
            development age.
        """
        return self._to_data_frame(self._cumulative_payments.copy())

    def to_incremental(self) -> pd.DataFrame:
        """Return the incremental payments as a labelled table.

        The value at development age 1 equals the cumulative payments at that age.

        Returns
        -------
        pandas.DataFrame
            Incremental payments, indexed by accident year, with one column for
            each development age and NaN in the future cells.
        """
        return self._to_data_frame(self._incremental_array())

    def _incremental_array(self) -> npt.NDArray[np.float64]:
        """Difference the cumulative payments along the development ages."""
        return np.diff(self._cumulative_payments, axis=1, prepend=0.0)

    def _to_data_frame(self, values: npt.NDArray[np.float64]) -> pd.DataFrame:
        """Attach accident year and development age labels to an array."""
        return pd.DataFrame(
            values,
            index=pd.Index(self._accident_years, name="accident_year"),
            columns=pd.RangeIndex(
                1, self.number_of_development_ages + 1, name="development_age"
            ),
        )

    def _warn_about_negative_increments(self) -> None:
        """Warn once, listing every cell with a negative incremental payment."""
        tolerance = _RELATIVE_ROUNDING_TOLERANCE * np.maximum(
            np.abs(self._cumulative_payments), 1.0
        )
        negative_cells = np.argwhere(self._incremental_array() < -tolerance)
        if len(negative_cells) == 0:
            return
        descriptions = ", ".join(
            f"(accident year {self._accident_years[accident_year_index]}, "
            f"development age {development_age_index + 1})"
            for accident_year_index, development_age_index in negative_cells
        )
        warnings.warn(
            f"Negative incremental payments in {len(negative_cells)} cell(s): "
            f"{descriptions}.",
            NegativeIncrementalPaymentsWarning,
            stacklevel=3,
        )


def _build_future_cells_mask(number_of_accident_years: int) -> npt.NDArray[np.bool_]:
    """Mark the cells below the latest diagonal of a square table."""
    accident_year_indices, development_age_indices = np.indices(
        (number_of_accident_years, number_of_accident_years)
    )
    return accident_year_indices + development_age_indices >= number_of_accident_years


def _to_validated_array(
    table: npt.ArrayLike | pd.DataFrame,
) -> npt.NDArray[np.float64]:
    """Copy the input into a float array and check that it is a run-off triangle."""
    try:
        if isinstance(table, pd.DataFrame):
            values = np.array(table.to_numpy(dtype=float, na_value=np.nan))
        else:
            values = np.array(table, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "The triangle must be a rectangular table of numbers, with NaN in the "
            "future cells."
        ) from error

    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"The triangle must be square, got shape {values.shape}.")
    if len(values) < 2:
        raise ValueError("The triangle needs at least two accident years.")
    if np.isinf(values).any():
        raise ValueError("The triangle must not contain infinite values.")

    # The observed cells must be exactly those on and above the latest diagonal.
    is_missing = np.isnan(values)
    should_be_missing = _build_future_cells_mask(len(values))
    problems = []
    for description, wrong_cells in (
        ("missing values in observed cells", is_missing & ~should_be_missing),
        ("values in future cells", ~is_missing & should_be_missing),
    ):
        if wrong_cells.any():
            positions = ", ".join(
                f"({row_index + 1}, {column_index + 1})"
                for row_index, column_index in np.argwhere(wrong_cells)
            )
            problems.append(f"{description} at (row, development age) {positions}")
    if problems:
        raise ValueError(
            f"The observed cells do not form a run-off triangle: {'; '.join(problems)}."
        )
    return values


def _resolve_accident_years(
    table: npt.ArrayLike | pd.DataFrame,
    accident_years: Sequence[int] | None,
    number_of_accident_years: int,
) -> tuple[int, ...]:
    """Choose the accident year labels and check that they are consecutive."""
    labels: Sequence[object]
    if accident_years is not None:
        labels = list(accident_years)
    elif isinstance(table, pd.DataFrame) and not table.index.equals(
        pd.RangeIndex(number_of_accident_years)
    ):
        labels = table.index.tolist()
    else:
        labels = range(1, number_of_accident_years + 1)

    if len(labels) != number_of_accident_years:
        raise ValueError(
            f"Expected {number_of_accident_years} accident year labels, "
            f"got {len(labels)}."
        )
    integer_labels = [
        int(label) for label in labels if isinstance(label, (int, np.integer))
    ]
    first_label = integer_labels[0] if integer_labels else 0
    expected_labels = list(range(first_label, first_label + number_of_accident_years))
    if integer_labels != expected_labels:
        raise ValueError(
            "Accident year labels must be consecutive integers in increasing order, "
            f"got {list(labels)}."
        )
    return tuple(integer_labels)

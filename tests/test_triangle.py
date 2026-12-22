"""Tests of the run-off triangle on a 3 x 3 example that can be checked by hand."""

import warnings

import numpy as np
import pandas as pd
import pytest

from reserving.data import NegativeIncrementalPaymentsWarning, Triangle

NAN = np.nan

CUMULATIVE_PAYMENTS = [
    [100.0, 150.0, 175.0],
    [110.0, 168.0, NAN],
    [120.0, NAN, NAN],
]

INCREMENTAL_PAYMENTS = [
    [100.0, 50.0, 25.0],
    [110.0, 58.0, NAN],
    [120.0, NAN, NAN],
]


@pytest.fixture
def triangle() -> Triangle:
    return Triangle.from_cumulative(CUMULATIVE_PAYMENTS)


def test_dimensions_and_default_labels(triangle: Triangle) -> None:
    assert triangle.number_of_accident_years == 3
    assert triangle.number_of_development_ages == 3
    assert triangle.accident_years == (1, 2, 3)


def test_latest_diagonal(triangle: Triangle) -> None:
    np.testing.assert_array_equal(triangle.latest_development_ages, [3, 2, 1])
    np.testing.assert_array_equal(triangle.latest_cumulative_payments, [175, 168, 120])


def test_future_cells_mask(triangle: Triangle) -> None:
    expected_mask = [
        [False, False, False],
        [False, False, True],
        [False, True, True],
    ]
    np.testing.assert_array_equal(triangle.future_cells_mask, expected_mask)


def test_to_incremental(triangle: Triangle) -> None:
    np.testing.assert_array_equal(triangle.to_incremental(), INCREMENTAL_PAYMENTS)


def test_from_incremental_gives_the_cumulative_payments() -> None:
    triangle = Triangle.from_incremental(INCREMENTAL_PAYMENTS)

    np.testing.assert_array_equal(triangle.cumulative_payments, CUMULATIVE_PAYMENTS)


def test_tables_are_labelled(triangle: Triangle) -> None:
    table = triangle.to_cumulative()

    assert table.index.name == "accident_year"
    assert table.columns.name == "development_age"
    assert list(table.columns) == [1, 2, 3]


@pytest.mark.parametrize(
    "constructor, values",
    [
        (Triangle.from_cumulative, CUMULATIVE_PAYMENTS),
        (Triangle.from_incremental, INCREMENTAL_PAYMENTS),
    ],
)
def test_data_frame_index_becomes_accident_years(constructor, values) -> None:
    table = pd.DataFrame(values, index=[2001, 2002, 2003])

    assert constructor(table).accident_years == (2001, 2002, 2003)


def test_default_data_frame_index_is_not_used_as_labels() -> None:
    triangle = Triangle.from_cumulative(pd.DataFrame(CUMULATIVE_PAYMENTS))

    assert triangle.accident_years == (1, 2, 3)


def test_explicit_labels_override_the_data_frame_index() -> None:
    table = pd.DataFrame(CUMULATIVE_PAYMENTS, index=[2001, 2002, 2003])

    triangle = Triangle.from_cumulative(table, accident_years=[1991, 1992, 1993])

    assert triangle.accident_years == (1991, 1992, 1993)


def test_data_is_protected_against_changes() -> None:
    original_values = np.array(CUMULATIVE_PAYMENTS)
    triangle = Triangle.from_cumulative(original_values)

    original_values[0, 0] = -1.0
    returned_table = triangle.to_cumulative()
    returned_table.iloc[0, 0] = -1.0

    assert triangle.cumulative_payments[0, 0] == 100.0
    with pytest.raises(ValueError, match="read-only"):
        triangle.cumulative_payments[0, 0] = -1.0


@pytest.mark.parametrize(
    "values, message",
    [
        ([[1.0, 2.0, 3.0], [1.0, NAN, NAN]], "square"),
        ([1.0, 2.0, 3.0], "square"),
        ([[1.0]], "at least two"),
        ([[1.0, 2.0], [1.0]], "table of numbers"),
        ([[1.0, "a"], [1.0, NAN]], "table of numbers"),
        ([[1.0, np.inf], [1.0, NAN]], "infinite"),
        ([[1.0, NAN], [1.0, NAN]], r"missing values in observed cells.*\(1, 2\)"),
        ([[1.0, 2.0], [1.0, 2.0]], r"values in future cells.*\(2, 2\)"),
    ],
)
@pytest.mark.parametrize(
    "constructor", [Triangle.from_cumulative, Triangle.from_incremental]
)
def test_invalid_tables_are_rejected(constructor, values, message) -> None:
    with pytest.raises(ValueError, match=message):
        constructor(values)


@pytest.mark.parametrize(
    "accident_years",
    [[2001, 2002], [2001, 2003, 2004], [2003, 2002, 2001], ["a", "b", "c"]],
)
def test_invalid_accident_year_labels_are_rejected(accident_years) -> None:
    with pytest.raises(ValueError, match="(?i)accident year"):
        Triangle.from_cumulative(CUMULATIVE_PAYMENTS, accident_years=accident_years)


def test_negative_increment_is_accepted_with_a_warning() -> None:
    values = [[100.0, 90.0], [110.0, NAN]]

    with pytest.warns(
        NegativeIncrementalPaymentsWarning,
        match="accident year 1, development age 2",
    ):
        triangle = Triangle.from_cumulative(values)

    assert triangle.to_incremental().iloc[0, 1] == -10.0


def test_rounding_noise_does_not_cause_a_warning() -> None:
    values = [[0.1 + 0.2, 0.3], [1.0, NAN]]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Triangle.from_cumulative(values)

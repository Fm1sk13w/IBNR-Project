"""Smoke tests for the reserving package."""

import reserving


def test_version() -> None:
    assert isinstance(reserving.__version__, str)
    assert reserving.__version__

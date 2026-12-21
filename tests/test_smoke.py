"""Smoke tests for the reserving package."""

import reserving


def test_version() -> None:
    """Check that the package exposes a non-empty version string."""
    assert isinstance(reserving.__version__, str)
    assert reserving.__version__





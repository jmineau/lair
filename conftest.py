"""Pytest hooks for the docstring examples, which tests/conftest.py does not reach."""

import pytest

# The examples of these functions regrid with xesmf, which needs conda-forge's
# ESMF and so is missing wherever the other extras came from pip. Their tests
# `importorskip("xesmf")` for the same reason.
NEED_XESMF = {"lair.geo.regrid", "lair.geo.resample"}


def pytest_collection_modifyitems(items):
    """Skip the examples that need xesmf when it cannot be imported."""
    # importorskip, as the tests do: xesmf can install from pip and still fail to
    # import for want of ESMF
    try:
        import xesmf  # noqa: F401
    except ImportError:
        pass
    else:
        return
    skip = pytest.mark.skip(reason="needs xesmf (the regridding extra)")
    for item in items:
        if item.name in NEED_XESMF:
            item.add_marker(skip)

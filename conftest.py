"""Pytest hooks for the docstring examples, which tests/conftest.py does not reach."""

import importlib.util

import pytest

# The examples of these functions regrid with xesmf, which needs conda-forge's
# ESMF and so is missing wherever the other extras came from pip. Their tests
# `importorskip("xesmf")` for the same reason.
NEED_XESMF = {"lair.geo.regrid", "lair.geo.resample"}

# lair.transects imports scipy and pyproj inside its functions, so the module
# imports without them and only its examples fail. Leave it out of collection
# where either is missing, as in the minimum dependencies job.
collect_ignore = []
if any(importlib.util.find_spec(name) is None for name in ("scipy", "pyproj")):
    collect_ignore.append("lair/transects.py")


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

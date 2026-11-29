"""
Shared pytest configuration and fixtures for the lair test suite.

Keep this file *minimal*. Anything specific to a single module belongs in that
module's own ``tests/<module>/conftest.py`` so it travels with the module when
the module is extracted into its own package (see ``tests/README.md``).
"""

import os

import pytest

# Never reach for the NOAA GML FTP download during tests. If the CCG filter is
# absent from the cache folder (fresh checkout / CI), importing lair.background
# would otherwise try to fetch it over FTP. This only takes effect when the file
# is missing; when the filter is already in the cache folder, the real module is
# used. The filter is imported when the test modules are collected, before the
# fixture below points the cache folder elsewhere.
os.environ.setdefault("LAIR_SKIP_CCG_DOWNLOAD", "1")


@pytest.fixture(autouse=True)
def _no_real_archives(monkeypatch, tmp_path_factory):
    """
    Keep a developer's data folders and cache out of every test.

    A test that needs a folder sets it with ``monkeypatch.setenv`` or passes it;
    one that forgets fails instead of reading, or writing a cache into, a real
    archive.
    """
    for name in (
        "LAIR_INVENTORY_DIR",
        "LAIR_SOUNDING_DIR",
        "LAIR_CARBONTRACKER_DIR",
        "LAIR_GML_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LAIR_CACHE_DIR", str(tmp_path_factory.mktemp("lair_cache")))

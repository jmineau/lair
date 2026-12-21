"""
How lair.background gets, or fails to get, the NOAA CCG filter.

What setup_ccg_filter does with the download (checksums, the skip variable, the
zip's contents) is tested in tests/test_pkg.py; these tests cover the import.
Kept apart from test_background.py, which skips entirely when the filter is not
installed: these tests fake the download and the cache folder, so they run
either way and never reach NOAA.
"""

import hashlib
import importlib
import logging
import os
import sys
import zipfile

import pytest

import lair

SOURCE = "def ccgFilter():\n    return 'noaa'\n"
MODULE = "lair._noaa_ccg_filter"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty cache folder, the download allowed, and lair.background unimported."""
    monkeypatch.setenv("LAIR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("LAIR_SKIP_CCG_DOWNLOAD", raising=False)
    monkeypatch.setattr(
        lair, "_CCG_FILTER_SHA256", hashlib.sha256(SOURCE.encode()).hexdigest()
    )
    saved = {k: sys.modules.pop(k, None) for k in ("lair.background", MODULE)}
    yield tmp_path / "cache"
    for name, module in saved.items():
        sys.modules.pop(name, None)
        if module is not None:
            sys.modules[name] = module


def fake_ftp(monkeypatch, source=SOURCE, calls=None):
    """Replace lair.ftp_download with one that writes the zip it is asked for."""

    def ftp_download(host, paths, download_dir, **kwargs):
        if calls is not None:
            calls.append(host)
        with zipfile.ZipFile(
            os.path.join(download_dir, os.path.basename(paths)), "w"
        ) as z:
            z.writestr("ccg_filter.py", source)
        return True

    monkeypatch.setattr(lair, "ftp_download", ftp_download)


def import_background():
    return importlib.import_module("lair.background")


def test_first_import_fetches_into_the_cache_folder(cache, monkeypatch):
    calls = []
    fake_ftp(monkeypatch, calls=calls)
    background = import_background()
    assert calls == ["ftp.gml.noaa.gov"]
    assert (cache / "ccg_filter" / "ccg_filter.py").read_text() == SOURCE
    assert background.ccgFilter() == "noaa"
    assert sys.modules[MODULE].__file__ == str(cache / "ccg_filter" / "ccg_filter.py")


def test_later_import_uses_the_cached_file(cache, monkeypatch):
    fake_ftp(monkeypatch)
    import_background()
    for name in ("lair.background", MODULE):  # a new process, as far as lair knows
        del sys.modules[name]
    calls = []
    fake_ftp(monkeypatch, calls=calls)
    assert import_background().ccgFilter() == "noaa"
    assert calls == []


def test_old_copy_in_the_package_folder_is_ignored(cache, monkeypatch):
    # An older lair left lair/_ccg_filter.py beside __init__.py. Whatever is
    # importable under that name is not used: the checked copy is.
    import types

    old = types.ModuleType("lair._ccg_filter")
    old.ccgFilter = lambda: "old copy"
    monkeypatch.setitem(sys.modules, "lair._ccg_filter", old)
    fake_ftp(monkeypatch)
    assert import_background().ccgFilter() == "noaa"


def test_skipped_download_says_how_to_install_it(cache, monkeypatch):
    calls = []
    fake_ftp(monkeypatch, calls=calls)
    monkeypatch.setenv("LAIR_SKIP_CCG_DOWNLOAD", "1")
    with pytest.raises(ImportError, match=r"lair\.setup_ccg_filter\(\)") as info:
        import_background()
    assert not isinstance(info.value, ModuleNotFoundError)
    assert "LAIR_SKIP_CCG_DOWNLOAD" in str(info.value)
    assert calls == []
    assert not cache.exists()


def test_running_setup_once_is_enough_with_the_variable_set(cache, monkeypatch):
    # The message's advice works as given: setup_ccg_filter() downloads even
    # with LAIR_SKIP_CCG_DOWNLOAD set, and the next import uses that file.
    fake_ftp(monkeypatch)
    monkeypatch.setenv("LAIR_SKIP_CCG_DOWNLOAD", "1")
    with pytest.raises(ImportError) as info:
        import_background()
    assert "Run lair.setup_ccg_filter() once." in str(info.value)
    assert "Unset" not in str(info.value)

    lair.setup_ccg_filter()
    import_background()
    assert MODULE in sys.modules


def test_skipped_download_does_not_use_a_bad_copy(cache, monkeypatch, caplog):
    target = cache / "ccg_filter" / "ccg_filter.py"
    target.parent.mkdir(parents=True)
    target.write_text("# edited\n")
    monkeypatch.setenv("LAIR_SKIP_CCG_DOWNLOAD", "1")
    with (
        caplog.at_level(logging.WARNING, logger="lair"),
        pytest.raises(ImportError, match="LAIR_SKIP_CCG_DOWNLOAD"),
    ):
        import_background()
    assert "Not using" in caplog.text
    assert target.read_text() == "# edited\n"


def test_unmakeable_cache_folder_names_the_variable_not_ftp(
    cache, tmp_path, monkeypatch
):
    blocker = tmp_path / "blocker"
    blocker.write_text("")  # a file in the way, as in a read-only home
    monkeypatch.setenv("LAIR_CACHE_DIR", str(blocker / "cache"))
    fake_ftp(monkeypatch)
    with pytest.raises(ImportError, match="LAIR_CACHE_DIR") as info:
        import_background()
    assert "outbound FTP" not in str(info.value)


def test_failed_download_says_why(cache, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("FTP unreachable")

    monkeypatch.setattr(lair, "ftp_download", fail)
    with pytest.raises(ImportError, match=r"lair\.setup_ccg_filter\(\)") as info:
        import_background()
    assert "FTP unreachable" in str(info.value)
    assert isinstance(info.value.__cause__, OSError)
    assert not (cache / "ccg_filter" / "ccg_filter.py").exists()


def test_missing_dependency_of_the_filter_is_not_masked(cache, monkeypatch):
    # The filter is there but needs scipy, which isn't: say so, not "run
    # setup_ccg_filter()"
    needs_scipy = "import a_package_that_is_not_installed\n"
    monkeypatch.setattr(
        lair, "_CCG_FILTER_SHA256", hashlib.sha256(needs_scipy.encode()).hexdigest()
    )
    fake_ftp(monkeypatch, source=needs_scipy)
    with pytest.raises(ModuleNotFoundError) as info:
        import_background()
    assert info.value.name == "a_package_that_is_not_installed"
    assert MODULE not in sys.modules

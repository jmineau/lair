"""
lair: tools for land-air interactions research.

lair is a toolkit, one module per topic: import the module you need, as in
``from lair.meteorology import poisson`` (the API reference lists them). The
package itself holds what the modules share: the unit registry
:data:`units` with its :data:`mass_flux` context, and
:func:`setup_ccg_filter`, which fetches NOAA's CCG filter when
:mod:`lair.background` first needs it (``import lair`` downloads nothing). It
also re-exports :mod:`lair.config`, :func:`~lair.records.ftp_download` and
:func:`~lair.records.unzip`, and ``__version__``.

Importing lair changes pint for the whole process: it adds the
:data:`mass_flux` context to the registry and makes pint write a unit's parts
in the order of their dimensions (``kg/km**2/d``).
"""

import contextlib
import hashlib
import importlib
import importlib.util
import logging
import os
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version
from pathlib import Path
from types import ModuleType

import cf_xarray.units  # must be imported before pint_xarray
import pint
import pint_xarray

# sort_by_dimensionality prints a unit's parts in dimension order (kg/km**2/d,
# where pint's default gives kg/d/km**2). pint >= 0.26 exports it; pint 0.24 and
# 0.25, the newest pint on Python 3.11, have it only in a private module. When
# neither has it (pint older than 0.24, or a pint that moves it again) the import
# fails here, on purpose: without it Inventory.get_units mislabels a flux unit.
# pyrefly checks against the installed pint, so it reports whichever import that
# pint lacks: each suppression below is for one pint version.
try:
    # pyrefly: ignore[missing-module-attribute]
    from pint.delegates.formatter import sort_by_dimensionality
except ImportError:
    from pint.delegates.formatter._compound_unit_helpers import (
        # pyrefly: ignore[missing-module-attribute]
        sort_by_dimensionality,
    )

from . import config
from .records import ftp_download, unzip

#: The pint unit registry lair uses, which is pint-xarray's, so a quantified
#: xarray object and a plain quantity share it. It has the :data:`mass_flux`
#: context.
#: :doc:`/tutorials/units` converts a methane flux with it.
#:
#: See Also
#: --------
#: mass_flux : The context that converts between moles and mass.
#: lair.inventories.convert_units : Converts an array's ``units`` attribute for a pollutant.
#:
#: Examples
#: --------
#: A quantity is a number with a unit, and the registry reads the unit from
#: text, CF spellings such as ``m-2 s-1`` included. ``to`` converts within one
#: dimension; a flux in moles needs the ``mass_flux`` context to become a flux
#: in mass.
#:
#: .. ipython:: python
#:
#:    from lair import units
#:
#:    flux = 10 * units("nmol m-2 s-1")
#:    print(f"{flux:~P}")
#:    print(f"{flux.to('mol km-2 d-1'):~P.3f}")
#:
#: :meta hide-value:
units = pint_xarray.unit_registry

logger = logging.getLogger(__name__)

try:
    __version__ = _version("lair")  # set by setuptools-scm from git tags
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0+unknown"


def _molar_mass(mw):
    """Return ``mw`` if it is a molar mass, else raise a TypeError that names it."""
    if not isinstance(mw, pint.Quantity) or not mw.check("[mass] / [substance]"):
        raise TypeError(
            "The mass_flux context needs mw, the molar mass as a quantity, "
            "e.g. units.context('mass_flux', mw=16.04 * units('g/mol')); "
            f"got mw={mw!r}"
        )
    return mw


#: The pint context that converts between moles and mass, given ``mw``.
#:
#: It converts an amount (mol), a rate (mol s-1), an amount per area (mol m-2)
#: and a flux (mol m-2 s-1) to the same quantity in mass and back, multiplying
#: or dividing by ``mw``, the molar mass as a quantity in g/mol:
#: ``units.context("mass_flux", mw=16.04 * units("g/mol"))``. Without ``mw``,
#: or with a plain number, the conversion raises a ``TypeError`` that
#: names ``mw``. Importing lair adds it to :data:`units`; :doc:`/tutorials/units`
#: shows it on a methane flux.
#:
#: See Also
#: --------
#: units : The registry that has the context.
#: lair.inventories.molecular_weight : The molar mass of a pollutant, for ``mw``.
#: lair.inventories.convert_units : Does this conversion for a pollutant's name.
#:
#: Examples
#: --------
#: 10 nmol m-2 s-1 of methane (16.04 g/mol) is 13.86 kg km-2 d-1, and back:
#:
#: .. ipython:: python
#:
#:    from lair import units
#:
#:    mw = 16.04 * units("g/mol")
#:    flux = 10 * units("nmol m-2 s-1")
#:    with units.context("mass_flux", mw=mw):
#:        kg = flux.to("kg km-2 d-1")
#:        mol = kg.to("nmol m-2 s-1")
#:    print(f"{kg:~P.2f}")
#:    print(f"{mol:~P.2f}")
#:
#: :meta hide-value:
mass_flux = pint.Context("mass_flux")
for _per in ("", " / [time]", " / [area]", " / [area] / [time]"):
    mass_flux.add_transformation(
        "[substance]" + _per,
        "[mass]" + _per,
        # pint types the callback narrowly; (units, value, mw) is what it calls
        # pyrefly: ignore[bad-argument-type]
        lambda units, substance, mw=None: substance * _molar_mass(mw),
    )
    mass_flux.add_transformation(
        "[mass]" + _per,
        "[substance]" + _per,
        # pyrefly: ignore[bad-argument-type]
        lambda units, mass, mw=None: mass / _molar_mass(mw),
    )
units.add_context(mass_flux)

# Set default pint sorting function to sort by dimensionality.
# Not cosmetic: inventories.Inventory.get_units splits a flux unit on "/"
# and reads its parts in this order.
units.formatter.default_sort_func = sort_by_dimensionality


#: SHA-256 of NOAA's ``ccg_filter.py`` (the file inside ``ccg_filter.zip``, dated
#: 2024-07-08 in the zip). The zip itself is not hashed: it holds two other
#: files lair does not use, and a repackaged zip would change its hash without
#: changing the code that runs. When NOAA publishes a new filter, this changes.
_CCG_FILTER_SHA256 = "e651b787e438ae74e0f4d13336311ed07a2a876b19dc7213d4650618b39ea6a6"

# The name the filter is imported under; no file by this name exists, so the
# import system finds it only when a stand-in (the docs build's mock) is there.
_CCG_FILTER_MODULE = "lair._noaa_ccg_filter"


def _ccg_filter_file() -> Path:
    """Return where the CCG filter is kept (the folder may not exist)."""
    return config.get_cache_dir() / "ccg_filter" / "ccg_filter.py"


@contextlib.contextmanager
def _download_lock(lock_file: Path):
    """Hold an exclusive lock on ``lock_file`` so one process downloads at a time."""
    try:
        import fcntl
    except ImportError:  # shortcut: no lock on Windows, where each process downloads
        yield
        return
    with open(lock_file, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file closes
        yield


def _has_ccg_checksum(path: Path) -> bool:
    """Return whether ``path`` is a file with the expected SHA-256."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == _CCG_FILTER_SHA256
    except OSError:
        return False


def setup_ccg_filter() -> Path:
    """
    Fetch the CCG filter from NOAA GML into the cache folder.

    Downloads NOAA's ``ccg_filter.zip`` and saves ``ccg_filter.py`` from it,
    unless a copy with the expected SHA-256 is already there. ``lair.background``
    calls this function the first time it is imported (``import lair`` does
    not): :ref:`ccg-filter-download` says what is downloaded and why, what
    happens without a network, and how to skip the download or place the file
    yourself.

    The download is checked against the SHA-256 of the ``ccg_filter.py`` that
    lair was written against before it is saved; a different file raises a
    ``ValueError`` and nothing is kept. A file already in the folder is checked
    the same way before it is used, and replaced by a fresh download when it
    does not match. ``LAIR_SKIP_CCG_DOWNLOAD`` stops only the automatic download
    when ``lair.background`` is imported; this function downloads even when
    ``LAIR_SKIP_CCG_DOWNLOAD`` is set.

    Called on its own, it raises when the download fails, the zip holds no
    ``ccg_filter.py`` or the checksum does not match, and leaves no partial file
    behind. Concurrent first uses (a Slurm array, ``pytest -n 8``) are safe: the
    processes take a file lock beside the folder, so one downloads while the others
    wait and then use the file it installed. Windows has no lock, so there each
    process downloads and the file is still moved into place atomically.

    The file goes in the ``ccg_filter`` folder of
    :func:`lair.config.get_cache_dir` (set ``LAIR_CACHE_DIR`` to move it), the
    one place ``lair.background`` loads it from.

    Returns
    -------
    pathlib.Path
        The path of ``ccg_filter.py``.

    Raises
    ------
    ValueError
        If the file NOAA serves does not have the expected checksum.
    OSError
        If the cache folder cannot be made; the message names
        ``LAIR_CACHE_DIR``.

    See Also
    --------
    lair.background.thoning : Fits NOAA's curve, which needs the filter.
    lair.config.get_cache_dir : The cache folder.

    Examples
    --------
    >>> import lair
    >>> lair.setup_ccg_filter()  # doctest: +SKIP
    PosixPath('/home/me/.cache/lair/ccg_filter/ccg_filter.py')
    """
    import tempfile
    import zipfile

    ccg_filter_file = _ccg_filter_file()

    if _has_ccg_checksum(ccg_filter_file):
        return ccg_filter_file
    if ccg_filter_file.exists():
        logger.warning("Replacing %s: its checksum does not match.", ccg_filter_file)

    # The temporary directory sits next to the target so os.replace stays on one
    # filesystem (atomic); it is removed on exit, whether or not we succeed.
    # The lock makes concurrent first uses download one at a time: NOAA refuses
    # a second FTP connection from the same address with a 421.
    config._cache_file("ccg_filter", "ccg_filter.py")  # makes the folder
    with (
        _download_lock(ccg_filter_file.parent.with_name(".ccg_filter.lock")),
        tempfile.TemporaryDirectory(
            prefix=".ccg_filter-", dir=ccg_filter_file.parent
        ) as tmp,
    ):
        if _has_ccg_checksum(ccg_filter_file):
            # Another process installed it while we waited for the lock
            return ccg_filter_file
        ftp_download("ftp.gml.noaa.gov", "user/thoning/ccgcrv/ccg_filter.zip", tmp)
        zf = os.path.join(tmp, "ccg_filter.zip")

        with zipfile.ZipFile(zf) as z:
            members = [
                m for m in z.namelist() if os.path.basename(m) == "ccg_filter.py"
            ]
            if not members:
                raise FileNotFoundError(
                    f"No ccg_filter.py in NOAA's {os.path.basename(zf)}"
                )
            source = z.read(members[0])

        digest = hashlib.sha256(source).hexdigest()
        if digest != _CCG_FILTER_SHA256:
            raise ValueError(
                "The ccg_filter.py that NOAA GML serves has SHA-256 "
                f"{digest}, not the {_CCG_FILTER_SHA256} this version of lair "
                "was written against, so lair will not use it. NOAA may have "
                "published a new filter (check "
                "https://gml.noaa.gov/ccgg/mbl/crvfit/crvfit.html and open an "
                "issue at https://github.com/jmineau/lair/issues), or the "
                "download was altered."
            )

        staged = os.path.join(tmp, "ccg_filter.py")
        with open(staged, "wb") as f:
            f.write(source)

        if _has_ccg_checksum(ccg_filter_file):
            # Another process installed it while we were downloading
            return ccg_filter_file
        os.replace(staged, ccg_filter_file)
    return ccg_filter_file


def _load_ccg_filter() -> ModuleType:
    """
    Return the CCG filter module, fetching it into the cache folder if needed.

    What ``lair.background`` imports ``ccgFilter`` from. A failure to get the
    file (skipped, no network, bad checksum) raises an ``ImportError`` that
    names :func:`setup_ccg_filter`; an error inside NOAA's code, such as a missing
    ``scipy``, is raised as it is.
    """
    try:
        return importlib.import_module(_CCG_FILTER_MODULE)
    except ModuleNotFoundError as e:
        if e.name != _CCG_FILTER_MODULE:
            raise

    if os.getenv("LAIR_SKIP_CCG_DOWNLOAD"):
        # Offline/CI/read-only: no download from here (see setup_ccg_filter)
        path = _ccg_filter_file()
        if not _has_ccg_checksum(path):
            if path.exists():
                logger.warning(
                    "Not using %s: its checksum is not NOAA's current filter, and "
                    "LAIR_SKIP_CCG_DOWNLOAD forbids fetching a new copy.",
                    path,
                )
            raise ImportError(
                "lair.background needs NOAA's CCG filter, which isn't installed, "
                "and LAIR_SKIP_CCG_DOWNLOAD is set, so lair did not download it. "
                "Run lair.setup_ccg_filter() once."
            )
    else:
        try:
            path = setup_ccg_filter()
        except Exception as e:
            raise ImportError(
                "lair.background needs NOAA's CCG filter, which could not be set "
                f"up ({type(e).__name__}: {e}). lair.setup_ccg_filter() downloads "
                "it from ftp.gml.noaa.gov into the cache folder: run it once the "
                "cause is fixed."
            ) from e

    spec = importlib.util.spec_from_file_location(_CCG_FILTER_MODULE, path)
    if spec is None or spec.loader is None:  # not a .py file we can load
        raise ImportError(f"Cannot load NOAA's CCG filter from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_CCG_FILTER_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[_CCG_FILTER_MODULE]
        raise
    return module

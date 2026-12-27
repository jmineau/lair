# AGENTS.md

Orientation for contributors and coding agents working on lair. Contribution
mechanics (setup, checks, the pixi environment, writing docs examples,
releasing), the tour of the modules, and where each fact goes in the docs are
in [CONTRIBUTING.md](CONTRIBUTING.md); the test layout is in
[tests/README.md](tests/README.md).

> **Keep this file current.** If you change the module layout, the build/test
> commands, or learn a new invariant or gotcha, update the matching section in
> the same change. A section that no longer matches the code is worse than no
> section: fix it or delete it.
>
> Personal or machine-specific notes (local paths, cluster setup) belong in an
> untracked file, not here. Anything matching `*.local.md` is gitignored for
> this (e.g. `CLAUDE.local.md`); add your tool's local files to `.gitignore` if
> they are not covered. Some agents stop reading `AGENTS.md` once a local
> instruction file exists, so import or reference it from yours.

## What this is

`lair` (Land-Air Interactions Research) is a toolkit of atmospheric-science
utilities: "a standard library for this research", not a framework. It is
marked Alpha: modules and classes still move, so don't treat a symbol as
stable for outside users without asking the maintainer. Distribution and
import name `lair`, installed from GitHub (the `lair` on PyPI is an unrelated
project). Docs: <https://jmineau.github.io/lair/>.

## Layout

Flat (`lair/`, not `src/lair/`), one module per topic, no subpackages; the
tour of the modules is in CONTRIBUTING.md, "Code layout". Instrument and
archive specifics stay out: pollutant column naming is in
`uataq.pollutants`, and readers of one site's archive or one platform (such as
TRAX transects) belong in the downstream packages. `lair` re-exports only
`units` (pint-xarray's registry), `config`, `ftp_download`, `unzip`,
`setup_ccg_filter` and `__version__`; everything else is imported from its
module (`from lair.meteorology import poisson`).

## Import side effects

`lair/__init__.py` does real work at import:

1. Imports `cf_xarray.units` **before** `pint_xarray`. The order is
   load-bearing.
2. Adds the pint context `mass_flux` (`[substance]/[area]/[time]` <->
   `[mass]/[area]/[time]` through a molecular weight `mw`, a quantity in g/mol).
   The registry is process-global, so importing lair changes pint for other
   code too.
3. Sets pint's default sort to `sort_by_dimensionality` (`kg/km**2/d`). Not
   cosmetic: `Inventory.get_units` splits a flux unit on `/` and reads
   quantity, area and time in that order. If pint lacks the function, `import
   lair` raises `ImportError` on purpose. Which pint versions have it, and why
   the floor is `pint>=0.24.4`, are in the comments in `lair/__init__.py` and
   `pyproject.toml`; `tests/test_pkg.py` checks both imports.

`import lair` does no network I/O and writes no file. Consequences:

- **NOAA's CCG filter is fetched when `lair.background` is first imported**
  (or `lair.setup_ccg_filter()` is called), not at `import lair`.
  `background.py` calls `lair._load_ccg_filter()`, which runs
  `setup_ccg_filter()`: it downloads NOAA's `ccg_filter.zip` over FTP, checks
  the SHA-256 of the `ccg_filter.py` inside it against `_CCG_FILTER_SHA256`
  (the `.py`, not the zip: the zip holds two files lair does not use and its
  hash would change when NOAA repackages it), and installs the file atomically
  as `<get_cache_dir()>/ccg_filter/ccg_filter.py`. A file lock
  (`<get_cache_dir()>/.ccg_filter.lock`, POSIX only) makes concurrent first
  uses download one at a time, since NOAA refuses a second FTP connection with
  a 421. A mismatch raises a `ValueError` and keeps nothing. A file already there is checked again before
  each use and replaced when it fails. The module is loaded from that path as
  `lair._noaa_ccg_filter` (no file has that name, so the docs build mocks it).
  A failure raises an `ImportError` from `lair.background` that names
  `lair.setup_ccg_filter()`; an error inside NOAA's code (no `scipy`) is not
  masked. A new NOAA filter means a new constant and a new lair release.
- **`LAIR_SKIP_CCG_DOWNLOAD`** skips the download `lair.background` would start
  (any non-empty value, `0` included; the `ImportError` is raised in
  `_load_ccg_filter`); a copy already in the cache folder with the right
  checksum is still used. `setup_ccg_filter()` called directly ignores it. Where it is set and cleared: CONTRIBUTING.md, "Setup".
- **The cache folder is made on first use, never at import.**
  `config.get_cache_dir()` reads `LAIR_CACHE_DIR` at each call (no
  module-level constant). `lair.config._cache_file` (used by `noaa` and `setup_ccg_filter()`)
  make the folder when they first write; a new cache user does the same.
  `tests/config` and `tests/noaa` check a read-only home.
- **No global xarray options.** Code that needs attributes kept scopes it
  (`@_keep_attrs` in `inventories`, or `with xr.set_options(keep_attrs=True):`).
  The locked xarray keeps attributes by default, so `TestAttributes` passes
  either way; check a change to the scoping on xarray < 2025.11.

## Commands

uv manages the lean environment (`uv sync`, no extras), and every check is a
`just` recipe that CI runs too (`just quality-check`; the table is in
CONTRIBUTING.md, "Checks"). Tests of modules behind a missing extra
`importorskip` and skip. The pixi environment has every extra
(CONTRIBUTING.md, "Setup"): `pixi run pytest ...` or `pixi run pyrefly check`
(the recipes use uv). After editing dependencies, run `uv lock` **and**
`pixi lock` and commit both (the rest is under "Checks").

## Conventions

- Python 3.11+. Ruff rules `E, F, UP, B, SIM, I, D, D213, NPY, RUF100`
  (NumPy-convention docstrings, summary on the line after the opening quotes);
  `lair/` and `tests/` are `ruff format`-ed (the pre-commit hook formats on
  commit). After a reflow, put `# pyrefly: ignore[<kind>]` on its own line
  *above* the flagged line, and `# noqa` on the first line of a multi-line
  statement.
- **Typing:** pyrefly reports 0 errors (CI and a pre-commit hook), checked as
  Python 3.11 in the lean environment; `lair/py.typed` ships. Where a
  library's stubs are wrong (pandas overloads, pint callbacks), suppress inline
  with a reason, not in config and not with a blanket `Any` (`[tool.pyrefly]`
  in `pyproject.toml` says what the config does).
- **Docstrings:** each public attribute and property gets its own API page, so
  give each one a docstring (one without shows an empty row), with its See
  Also and Examples.
- **Logging:** `logger = logging.getLogger(__name__)` per module. Library code
  never adds handlers (not even a `NullHandler`, which hides warnings from
  Python's last-resort handler), sets levels, or prints (`utils.updating_print`
  aside). Progress is `INFO`, per-item detail `DEBUG`, recoverable problems
  `WARNING`; %-style arguments, not f-strings.
- **No built-in data paths.** A reader takes an explicit directory and falls
  back to a `LAIR_*` variable through `config.get_data_dir(env_var, path)`
  (a `ValueError` names the variable), resolved at call time, never at import.
  The docs' "Data locations" lists the variables.
- **Units:** SI is the baseline; prefer pint-aware code where it exists.
  `meteorology` is plain SI in and out (`_si_inputs` converts pint inputs and
  a DataArray with a `units` attribute, and raises for a T or p outside Earth's
  range, which catches a DataArray converted by hand; results are never
  Quantities); callers that want units attach them to the result.
- **pandas 3 only** (`pandas>=3.0`): no branches, `try/except` or tests for
  pandas 2. `'1h'` (`'1H'` raises), `'D'`, `sep=r'\s+'`, no chained assignment.
- **Time:** a naive time is UTC (`tutorials/clock` has the rest), and a time
  with a zone is converted to naive UTC on the way in, never refused or kept
  as it is: naive UTC is the rule at every package boundary. A time formatted
  into a request, an S3 key or a file name is converted to UTC first, since
  `strftime` writes a tz-aware time in its own zone. `clock.to_naive_utc` does
  it.
- **Attribution:** code adapted from Brian Blaylock's Carpenter Workshop
  (credited in the README and docs), NOAA GML's CCG filter, and StackOverflow
  (linked in docstrings) keeps its credit when refactored.
- **Tooling** comes from the template (CONTRIBUTING.md, "Template").

## Module gotchas

- **Grid bounds:** `geo._cell_bounds` needs strictly increasing or decreasing
  cell centers. `wrap_lons` preserves the input order, so sort the whole grid
  with `.sortby("lon")` after assigning the wrapped coordinates.
- **Inventories:** every loader labels a time step by the *start* of its
  period, from CF `time_bnds` when the file has them (`_label_period_starts`).
  NaN "no emission" cells become 0 in each loader's `_process` (EDGAR, Vulcan,
  WetCHARTs; EPA and GFEI keep NaN, Vulcan where every sector is NaN) before any
  conservative regrid, or every coarse cell touching one turns NaN; a coverage field regrids with them and sets the
  coarse cells with no data at all back to NaN. Without `src_units`, each variable is
  quantified with its own `units` attribute. `tests/inventories` checks every
  loader (`INVENTORY_CASES`) on tiny synthetic archives shaped like the real
  files; add new loaders there.
- **`Inventory.data` is the stored dataset**, units in attributes, so an edit to it
  stays; `quantify()` builds the pint view from it at each call.
- **ESMF:** regridding (`geo.regrid`, `geo.resample` and the grids'
  `regrid`/`resample`) needs xesmf, and xesmf needs conda-forge's
  `esmf=*=nompi*` (pip installs xesmf without ESMF; the MPICH build can kill
  the process, pytest included, when MPI fails to start).
- **Opening many files:** call the module's `_open_mfdataset` (`inventories`,
  `noaa`), not `xr.open_mfdataset`: it names today's `compat`, `data_vars`,
  `coords` and `join`, which xarray is changing. In `noaa` it runs through
  `records.Cacher`, keyed on the pickled call arguments and the code of the
  functions (a helper they call is not seen), so changing either orphans
  every existing cache. Never open NetCDF files on threads
  (dask's default for `parallel=True`): the process crashes. `noaa`'s
  `parallel=True` uses worker processes, which need a `__main__` guard in
  scripts (the docstring says why).
- **CarbonTracker times** and **`thoning_filter`'s `sampleinterval`:**
  CONTRIBUTING.md, "Notes on the code".
- **An optional package** is imported with `import_optional_dependency("pkg")`
  and listed in `_optional._EXTRA_OF` under its extra, which the missing-package
  `ImportError` names with the install command; `tests/optional` checks the
  table (the comment in `_optional.py` says how).

## Docs

- They build in the lean environment: `docs/conf.py` mocks every optional
  extra (`autodoc_mock_imports`); add new optional imports there. Mocked types
  can't be combined at import (`Polygon | None` raises), so a module whose
  annotations name optional types needs `from __future__ import annotations`.
- `docs/reference/api.rst` lists modules by hand; add new ones. Each class and member
  gets its own page (`docs/_templates/autosummary/`; `docs/_ext/api_pages.py`
  drops a class docstring's `Methods` section and the `Attributes` entries
  that have a row).
- Each page answers one question, in the order a new reader asks them. A docs
  PR adds an example (one job, titled as the job, opening with the rules that
  come out of it) or docstring text, never a "guide" page. Each fact is on one
  page, the others link to it: CONTRIBUTING.md, "Where a fact goes in the docs".

## Tests

One directory per module (`lair.clock` -> `tests/clock/`), with no imports
between them. Network code is tested against fakes, never live. Warnings are
errors: assert an expected one with `pytest.warns`, and ignore one from another
library by message in `[tool.pytest]` `filterwarnings`, with a comment naming
the library and version. Tests run in parallel, so they must not share state.
Details, the markers and the fakes: `tests/README.md`. Docstring examples
(`>>>` in `lair/`) run as tests: CONTRIBUTING.md, "Docs examples".

## Commits, changelog, releases

Conventional Commits with the module as scope; a pull request leaves
`CHANGELOG.md` alone (CONTRIBUTING.md, "Making a change"). `just changelog`
drafts the release notes from the commit messages, so write each as the line
a user would read. The maintainer releases (CONTRIBUTING.md, "Releasing").

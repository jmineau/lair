# Changelog

All notable changes to lair are documented here. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and versions
are calendar-based (`YYYY.MM.PATCH`, with `MM` = 05, 08 or 12). Releases up to
2026.12.7 are described in their
[GitHub Releases](https://github.com/jmineau/lair/releases). Pull requests leave this
file alone: the entries are written at release (`just changelog` drafts them).

## [Unreleased]

## [2026.12.13] - 2026-12-11

### Added

- Fetch NOAA's CCG filter on first use, into the cache folder, with a checksum. (#236)
- `Winds` downloads its S3 objects on a thread pool (max_workers, default 16). (#270)
- Import optional packages where they are used. (#432)

### Changed

- **Breaking:** `Cacher` keeps one file per result, so processes sharing a cache no longer lose or corrupt results.
- **Breaking:** `config.LAIR_DIR`, `plotter.HandlerDashedLines` and the `Sounding.plot` stub are removed. (#280)
- **Breaking:** `CarbonTracker.sample` reads time, lon and lat, the columns runtraj gives. (#315)
- **Breaking:** Loaders take everything after the pollutant by keyword and check time_step. (#321)
- **Breaking:** `GMLData.apply_qaqc` reads the data type, and a bad driver raises a ValueError. (#322)
- **Breaking:** `clip` takes bbox only. (#331)
- **Breaking:** `profile` bins a time-zone-aware index by its own hour. (#333)
- **Breaking:** A grid's and an inventory's clip read the bbox in degrees unless crs= says otherwise. (#335)
- **Breaking:** CH4 is in ppb, and the plots take their units from the caller. (#336)
- **Breaking:** A bbox clip keeps the cells the same box as a polygon keeps. (#337)
- **Breaking:** `Inventory.data` is the stored dataset, so edits to it stay. (#338)
- **Breaking:** Public to_naive_utc, and synoptic.timeseries returns naive UTC. (#352)
- **Breaking:** `setup_ccg_filter` takes no directory; LAIR_CACHE_DIR chooses the folder. (#353)
- **Breaking:** `convert_timezones` reads the input's type; localize is now naive. (#356)
- **Breaking:** Drop the Mountain-time converters; station and integration_height are required. (#359)
- **Breaking:** Only Winds and PROJECTION are public. (#354)
- **Breaking:** Unused public names go private; meteorology.standard is removed. (#358)
- **Breaking:** Read each grid's own x/y names; grid default lon/lat. (#360)
- **Breaking:** Folder arguments are named `<thing>_dir`; downloads return a Path. (#363)
- **Breaking:** `resample` and reproject take method=, as regrid does; EPAv1 defaults to "annual". (#364)
- **Breaking:** `WindvectorPlot` reads "wd" and "ws"; polar plots take ax=. (#366)
- **Breaking:** Fold BaseGrid into Inventory. (#367)
- **Breaking:** Drop Inventory's standardize_units. (#369)
- **Breaking:** `setup_ccg_filter` always downloads, and its cache-folder error names LAIR_CACHE_DIR. (#419)
- **Breaking:** `add_locator_map` shows the area around the main map by default. (#438)
- **Breaking:** `along_route_distance` returns meters. (#407)
- **Breaking:** `get_soundings(driver="pandas")` returns soundings in time order. (#414)
- **Breaking:** `CarbonTracker.sample` finds its files as molefractions does. (#410)
- **Breaking:** `CarbonTracker.sample` returns a NaN row for a point with no file. (#436)
- **Breaking:** The worker count is called workers, and -1 means every CPU. (#445)
- **Breaking:** A DataArray with a units attribute is converted to SI. (#435)
- **Breaking:** Read EDGAR's empty cells as 0; EPA and GFEI keep NaN outside their country. (#403)
- **Breaking:** Errors that came late or named the wrong cause name the cause at once. (#422)
- **Breaking:** The loaders share the steps they repeated. (#429)
- **Breaking:** Remove Inventory.reproject and Vulcan's clip-first guard. (#442)
- **Breaking:** Drop the src_units attribute, the public base classes and lair's standard_names. (#443)
- **Breaking:** `get_soundings` takes only the "xarray" and "pandas" drivers. (#447)
- **Breaking:** `rotate_winds` moves into hrrr as a private helper. (#451)
- **Breaking:** DiurnalPlot, seasonalPlot and SEASON_COLORS move from plotter to clock. (#454)
- **Breaking:** The polar and wind plots move from plotter to air. (#455)
- **Breaking:** Plotter splits into colors and ticks, and the lat/lon tick helpers move to ticks. (#456)
- **Breaking:** `Winds.data` is indexed in naive UTC. (#497)
- **Breaking:** `regrid` takes an out_grid on 1-D lat and lon only, and resample builds one grid for every source. (#508)
- **Breaking:** CarbonTracker's parallel_parse becomes workers. (#496)
- Stop deep-copying the data that clip, regrid, resample, reproject and convert_units replace. (#278)

### Fixed

- `filter_pcap_events` takes a Series as well as a DataFrame.
- `phase_shift_corrected_baseline` floors times to the second, so a logger's milliseconds no longer leave the baseline NaN.
- `valleyheatdeficit` integrates each sounding from its own ground.
- Regrid, resample and reproject count NaN cells as no emissions, so a polygon clip keeps its total.
- A grid one cell wide keeps its cell size, so gridcell_area, integrate and resample work on a thin clip. (#263)
- `download_soundings` gives up on a throttled sounding after 10 requests, waiting longer each time. (#266)
- `MultiModelInventory` built from a Dataset selects its model and keeps the ensemble in multimodel_data. (#267)
- A run time not on a UTC hour raises a ValueError instead of reading the hour before. (#268)
- `list_files` lists only files when not recursive, as it does when recursive. (#269)
- `ideal_gas_law` uses dry air's R when R is not given. (#272)
- `bin_polar` accepts numpy bin edges and says why equal speeds cannot be binned. (#273)
- `ftp_download` renames a file into place when it is whole and skips files already downloaded. (#271)
- Keep the API token out of HTTP error messages. (#265)
- `EPAv2(scale_by_month=True)` names its data monthly. (#264)
- Take the API token out of a failed request's chained error and URLs. (#275)
- Densify a clip polygon's edges before moving it into the data's CRS. (#276)
- `get_soundings` reads one station's files and takes stop and interval. (#316)
- `sum_sectors` keeps NaN where every sector is NaN. (#317)
- `get_nearest_point` raises for a point outside the HRRR domain. (#318)
- `Cacher` keys a bound method on its instance and a set in sorted order. (#319)
- Bilinear regrid of a global field wraps at the dateline. (#320)
- Missing pyproj or scipy names the extra to install. (#323)
- One CarbonTracker.molefractions lists files sorted and raises FileNotFoundError. (#324)
- `molecular_weight` takes its number from Pollutant.molar_mass. (#325)
- `molecular_weight` raises for a pollutant with no formula. (#330)
- `regrid` and resample update the CRS, and a projected inventory keeps its total. (#334)
- The mass_flux context converts an amount and a rate between moles and mass. (#340)
- `integrate()` says it needs a flux per area and time. (#342)
- `read_kml` reads a KML file as bytes, not in the platform's encoding. (#343)
- Say why bilinear cannot regrid a grid one cell wide. (#362)
- MultiModelInventory(model=0) selects member 0, not the ensemble mean. (#370)
- `valleyheatdeficit` takes the layer depths from the height levels. (#408)
- `DiurnalPlot` labels the hours with the zone of the index. (#412)
- `convert_timezones` reads the target zone the same way for every input. (#423)
- `clip` raises for a bbox whose west edge is east of its east edge. (#404)
- `regrid` raises for a curvilinear out_grid instead of mislabeling it. (#405)
- `clip` takes lair's CRS and a grid whose x/y rioxarray does not know. (#418)
- `transit_times` takes time-zone-aware times. (#420)
- `download_soundings` retries a busy server and skips a missing sounding with siphon 0.11. (#413)
- `CarbonTracker.sample` takes one point and a longitude in 0-360. (#409)
- `CarbonTrackerCO2` shares CarbonTracker's preprocess function. (#426)
- `GMLData` names the lower-case spelling when a file with capitals is missing. (#434)
- `GMLData` lowercases its specie and site. (#440)
- A regrid with inplace=True that fails leaves the inventory unchanged. (#416)
- A pollutant spelled in another case names the folder it found. (#433)
- `EDGAR` finds its pollutant folder in any case. (#437)
- `transit_times` lists the valid choices for a misspelled stat. (#446)
- `diurnal` works on a year of data in a zone with daylight saving time. (#499)
- `convert_timezones` refuses a Series of values or a list of non-datetimes with a TypeError. (#500)
- `clip` raises when the region and the data use different longitude conventions. (#495)
- `plot_grid` refuses a grid in a projected CRS. (#506)
- `CarbonTracker.sample` gives NaN for a point whose time is missing. (#502)
- `Cacher` runs the function again when a cache entry cannot be read. (#504)
- `workers=-1` means every CPU in wget_download and Winds too, counted one way. (#505)
- An Inventory keeps the CRS its dataset carries. (#491)
- `regrid` and resample keep "no data" as NaN. (#492)
- Integrate over a region with no data is NaN, not 0. (#494)
- The data setter refuses a variable with no units attribute. (#509)
- `EDGARv8` leaves out a file whose name is not an EDGAR v8 name, and names it. (#510)
- `Vulcan` keeps NaN in the cells outside the United States. (#515)
- Raise when a temperature or pressure lands outside Earth's range. (#487)
- Convert a DataArray's data only, so its coordinates stay plain. (#488)
- `valleyheatdeficit` reads the units attributes of temperature and pressure. (#490)
- Refuse a unit of the wrong kind instead of converting it. (#498)

## [2026.12.12] - 2026-11-03

### Added

- `add_locator_map` takes `scale` and `fill`. (geo)

### Changed

- **Breaking:** `add_locator_map` takes the main map's axes as its first argument and places the inset by `bounds` in them, through `ax.inset_axes`, so the inset stays put when the main axes move or are resized. (#218)
- **Breaking:** `clip(geom=)` tests the cell centers itself and keeps one that lies on the polygon's edge (or a hole's edge), on every side, so it agrees with `clip(bbox=)` and no longer depends on which way the coordinates run. It used to leave rioxarray's rasterization to decide, which kept the 40.95 row of a 4 by 4 grid only when latitude descended. Cells well inside or outside the polygon are the same. (#222, #233)
- `transects.profile` converts a time-zone-aware `times` to UTC before it adds `tz_offset_hours`. A local time plus the offset to local used to be shifted twice. Naive times, the documented input, give the same bins. Local-aware times with the default `tz_offset_hours=0` now bin by the UTC hour, not the local hour. (#220, #223)
- A `Cacher` keys its results on the compiled code of the functions it was given (the cached function and any passed in the arguments, such as `preprocess=`), not on their names. Editing a function now runs it again. Cache files written before this change are not found once: the function runs again for each set of arguments and the results are added behind the old ones. So does moving to another Python version. A helper the function calls is not seen.
- `CarbonTracker.background` drops an unnecessary `int()`. (#224)

### Fixed

- `Sounding` undoes a height that starts again from 0 at 10 km (9998 m, then 96 m): a fall of more than 9 km from one level to the next adds 10 km to that level and every level after it, and a warning names the file. A smaller fall, such as a balloon pushed down, is real and kept. Heights wrapped this way used to put levels in the wrong order and make the interpolated profile wrong. (#179, #215)
- `CarbonTracker.molefractions` works inside a `parallelize` worker, or any `multiprocessing.Pool` worker, where it used to fail with `daemonic processes are not allowed to have children`: a daemonic process opens the files one at a time and logs one line saying why. The dataset is the same. (#221, #232)
- `EPAv1` and `EPAv2` leave out a variable that has the emissions prefix but is not a sector, with a warning that names it, where it used to be used under a `None` name. (#186, #217)
- `EDGARv7` leaves out files whose name it cannot read, with one warning that names them, where one stray `.nc` file made the whole inventory fail with a `TypeError`. (#185, #216)

## [2026.12.11] - 2026-10-29

### Added

- `UTC2MTN` and the other time-zone shortcuts of `lair.clock` (`UTC2`,
  `UTC2MST`, `MST2UTC`, `MTN2UTC`), and `convert_timezones` without
  `driver="pandas"`, take a single `datetime` or `pd.Timestamp` and give a single
  time back, of the same type; they raised `TypeError` ("object is not
  iterable") before. Lists, DataFrames, Series and indexes work as they did.
- Every API page of `air`, `pcaps`, `hrrr`, `synoptic`, `plotter`, `transects`,
  `meteorology`, `config`, `parallel`, `pollutants`, `records` and `utils` has
  See Also links and, where it reads no data, a runnable example; the
  recorded example pages name the lair version that ran them.
- Minimum versions for the seven dependencies that had none (numpy 1.26,
  xarray 2025.3.0, dask 2024.4.2, matplotlib 3.8, netcdf4 1.7.1, cf_xarray
  0.10.4, pint-xarray 0.3), tested at those minimums. matplotlib 3.8 is enough.

### Fixed

- `geo.regrid` (and `resample`, and the grids' and inventories' `regrid` and
  `resample`) gives NaN, not 0, where the source does not reach: a larger
  grid, or the outer ring of a bilinear resample to a finer resolution (a 280 K
  field came back 0 K in 76 of 400 cells). A conservative regrid keeps the part
  of a cell that overlaps the source, so only cells wholly outside it change,
  and totals do not.
- `plotter.polarFreq` counts the north sector once in its percentages. With 40 %
  of the wind from the north, the 16 sectors added up to 71.4 % and north showed
  28.6 %; they are now correct, and the docstring says what the colorbar shows.
- `clock.UTC2MST` and `MST2UTC` are UTC-7 in every year. They used the zone
  `MST`, which tzdata 2024b made a link to America/Phoenix, so in 1918-19,
  1942-44 and 1967 the conversions were an hour off. They use the fixed zone
  `Etc/GMT+7`, and the zone's name in the results changes from `MST` to
  `Etc/GMT+7`.
- `pcaps.valleyheatdeficit` is annotated to return the `pd.Series` it returns
  (named `VHD_MJ_m2`, indexed by `Time_UTC`), not the `xr.DataArray` its
  docstring said.
- The docstrings of `wget_download` (`num_threads` defaults to 1) and
  `ftp_download` (returns True or raises) say what the functions do.

### Removed

- **Breaking:** `clock.TimeRange` is gone; it was a copy of
  `uataq.timerange.TimeRange`, which is where it belongs. `dt2decimalDate` and
  `decimalDate2dt` give the same results.
- **Breaking:** `clock.time_difference_matrix` and `clock.time_decay_matrix` are
  gone. For a time covariance use `fips.Exponential("time", scale)`; for the
  differences, `np.subtract.outer(times, times)` on a `pd.DatetimeIndex`.

### Changed

- Each time-zone shortcut of `lair.clock` is a function with its own
  `help()` text and API page (parameters, See Also, examples), not a
  `functools.partial` that shows the generic partial text. The names are the
  same; the zones are fixed, so the shortcuts no longer take `fromtz` or `totz`
  (except `UTC2`, which takes `totz`), and everything after `x` is a keyword.
- Each fact in the docs is written on one page and the others link to it: the
  UTC rule, the conda commands, the data variable, the CarbonTracker
  two-files error, EDGAR v8's opening time, the valley box, `kt` and the
  sounding heights. The front page's release example is a tag that stays
  valid, the clock page converts one time, and the inventory page says what
  "the Salt Lake Valley" box is, shows `clip(geom=)`, and says that only
  `resample` and `regrid` need ESMF.
- `help(lair.clock)`, `help(lair.geo)` and `help(lair.inventories)` list only
  lair's own names. Each module has an `__all__` now, so the typing names it
  imports (`Literal`, `ClassVar`, `Self`, `ArrayLike`, ...) no longer print
  their documentation, and `from lair.geo import *` no longer brings them in.
  The API pages are the same.
- The README has the pip command, the line saying lair is not the `lair` on
  PyPI, and one link to the docs' installation section, which holds the rest.

## [2026.12.10] - 2026-10-27

### Added

- The inventory example sets `total_emissions` (a flux in each cell),
  `absolute_emissions` (the mass in each cell, by sector) and `integrate()` (the
  total over the region) side by side, with their units, a check of one cell by
  hand, each sector's total, and that converting the flux to another unit first
  gives the same total. The three docstrings say the same and link to each other.
- `inventories.convert_units` also converts a plain array or dataset, one with a
  `units` attribute and no pint units, and returns it plain: the values and the
  `units` attribute are converted and nothing else changes. Before, it raised
  `PintExceptionGroup: Cannot convert variables` for anything that was not
  already pint-quantified. A variable without a `units` attribute raises a
  `ValueError` that names it. Pint-quantified data converts as before.
- The `noaa` module page says what the module holds, and the API pages of
  `CarbonTracker`, `CarbonTrackerCH4`, `CarbonTrackerCO2` and `GMLData`
  describe every parameter. Each page has See Also links and an example, which
  runs where it reads no data.
- The API reference has a page for the package itself, with `lair.units`, the
  `mass_flux` context and `setup_ccg_filter`, and pages for `clock`'s
  `AFTERNOON`, `SEASONS` and time-zone shortcuts (`UTC2MTN` and the others).
- The API pages of `clock` and `geo` describe every parameter of `TimeRange`,
  `Timer`, `CRS` and `BaseGrid`, and each page has See Also links and, on most,
  a runnable example. `geo.PC` has a page.
- Each module's page opens with what the module holds and which example shows it.
- Every parameter of `transects`' functions, `meteorology.ideal_gas_law`,
  `meteorology.hypsometric`, `synoptic.hourly_mean`, `plotter.NCL_cmap`,
  `Pollutant`, `Cacher`, `ZarrId` and `Winds` is described on its page; See Also
  links and runnable examples join `meteorology`, `air` and `transects`.
- The API pages of `inventories` describe every parameter of the inventory
  classes, and each page has See Also links and an example: runnable for
  `Inventory`, `molecular_weight` and `sum_sectors`, and for the readers of
  `$LAIR_INVENTORY_DIR`, shown without running. The `EPA` page says why lair's
  EPA totals differ a little from EPA's own: lair uses each cell's area on the
  WGS84 ellipsoid, EPA's files a sphere (in the Salt Lake Valley lair's totals
  are about 0.12% higher).
- `EDGARv7` and `EDGARv8` take `start` and `end`, the first and last year to
  read (both included; the names `get_soundings` uses for a time range; #158). lair
  chooses the files of those years by the year in their names and opens only
  them, so a few years of EDGAR v8 methane open in seconds instead of minutes:
  the annual files of 2015 to 2022 open in about 3 s and total over the Salt Lake
  Valley in 10 s, against 20 to 50 s and 30 to 60 s when every year is opened
  first. A year in the range that has no files is logged as a warning and is
  not in the data; no file at all for the years asked raises `FileNotFoundError`,
  and a `start` or `end` that is not an integer raises `TypeError`. Without them
  every year is read, as before. A monthly year has all its twelve months.
- The API pages of `soundings` and `background` have See Also links and
  runnable examples on made-up data: a sounding read by `Sounding` and
  `get_soundings`, and each background method. `Sounding`'s page describes its
  `path`.

### Changed

- The `get_soundings` docstring no longer describes the download itself (what it
  skips, what it asks for again): "When get_soundings downloads" in the soundings
  example does, and the docstring links to it, as the Data locations page does.
- `CarbonTrackerCH4.molefractions` and `CarbonTrackerCO2.molefractions` raise a
  `ValueError` when two files cover one day, naming the day and both files. They
  read every file of the folder, and two files for a day (the same day from two
  releases, such as `CTCH4_2024.molefrac_...` beside `CTCH4_2025.molefrac_...`)
  made them compare and keep every value of the two, so the cache grew to the
  size of the data and the open could run out of memory. The day is the date the
  file name ends with, so no file is opened to find it. A folder where an older
  release's files sit beside the current release's raises until those files are
  moved out; two releases that cover different days read as before. `sample`
  and `background` still take the last file of a day by name, and do not stop.
- The `ImportError` for a missing optional package names the `lair` extra that
  provides it and the command that installs the extra, for example `pip install
  "lair[geo] @ git+https://github.com/jmineau/lair.git"` (`uv pip install` in a
  uv environment), and links to the installation page. It used to say only that
  the dependency was not found. The command installs from GitHub because the
  `lair` on PyPI is an unrelated project.
- `geo.add_extent_map` is renamed `geo.add_locator_map` (breaking; there is no
  alias for the old name). A locator map is the cartographers' name for a small
  map that shows where the main map is. Its arguments `extent_map_rect`,
  `extent_map_extent` and `extent_map_crs` become `locator_rect`,
  `locator_extent` and `locator_crs`; `main_extent`, `main_extent_crs`, `color`,
  `linewidth` and `zorder` are unchanged, so a call that passes the arguments by
  position only needs the new function name.
- `soundings.get_soundings` downloads only when asked (breaking). It used to
  download every sounding from `start` to `end` by itself when the station's
  folder did not exist or held no files, which could write into a shared
  archive. It now reads only what is on disk, and a folder without soundings
  for the period raises the `ValueError` "No soundings found in ...", which now
  says to pass `download=True`. The new `download=True` first
  downloads the soundings from `start` to `end` that the folder lacks (it needs
  both; a file already there is not downloaded again), then reads. That also
  adds a missing period to a folder that has files, which used to raise. If your
  code relied on the automatic download, pass `download=True`. The soundings
  example's "When get_soundings downloads" shows both.
- The inventories open their NetCDF files with xarray's `netcdf4` engine named,
  where xarray asked each backend about each file. The data is the same (checked
  on the real EDGAR, EPA, GFEI, Vulcan and WetCHARTs files); opening EDGAR v8's
  1,247 annual files takes a few seconds less.
- `background.phase_shift_corrected_baseline` returns the baseline at the times
  of its input (#116). It used to return it on the one-second grid it works on,
  so data at a slower rate got back a longer series on other times (60 samples
  ten seconds apart gave 591 values), and `data - baseline` came back on that
  grid, NaN wherever the data had no sample. One-second data get the same
  values at their times as before.

### Fixed

- lair no longer uses what pandas 3.1 deprecates: `inplace=True` on `DataFrame.drop`
  (PDEP-8), `DatetimeIndex.weekday` and `dayofyear`, and adding a column to a
  frame with MultiIndex columns by a name that is not a full tuple. Where
  warnings are errors (lair's and slv's tests), `soundings.Sounding` failed on
  pandas 3.1 and `get_soundings` logged a warning and skipped every file;
  `transects.profile(by="weekday")` and `clock.seasonal` on data with MultiIndex
  columns failed too. Results are unchanged.
- `geo.resample` with `regrid_method="conservative"`, and with it
  `Inventory.resample`, no longer drops the last partial cell (#145). When the
  new resolution did not divide the source's width (0.3 degrees over 4.0 degrees
  of longitude), the last cell was kept only when more than half of it was inside
  the source. Otherwise the new grid stopped short of the source's far edge and
  left out what was in the strip, so a conservative resample of a 0.1 degree
  inventory kept 97.6% of the total. The new grid now covers the whole source: it
  has one more row or column in that case, and the last one reaches past the
  source's edge. It holds the flux of the part inside the source averaged over the whole
  cell, so flux times area adds up to the source's total. A resolution that
  divides the width gives the grid it always did, and so does every other method,
  `conservative_normed` included (the default, bilinear, keeps the cells whose
  center is inside the source).
- `soundings.Sounding.interpolate` starts its heights at the station's own
  ground by default (`start=None`): its `elevation`, or the height of its first
  level (Wyoming lists them from the ground up) when the file has no
  `elevation` (#117). It started at 1289 m, the ground at Salt Lake City, for
  every station, so a station lower down lost its lowest levels and one higher
  up got empty levels below the ground. `get_soundings` gives every sounding the heights of the lowest ground
  among them, so the profiles still share one evenly spaced set of heights.
  Salt Lake City's soundings get the same heights as before (1289 to 4999 m);
  a `start` you pass is used as before.
- `Inventory.integrate()` no longer labels the regional total with
  `absolute_emissions`' `standard_name`, `annual_emissions_per_gridcell` (#135).
  Its attributes are now `long_name` and `units`, as for `total_emissions`.
- `Inventory.convert_units` gives a flux per time step (per year on annual data,
  per month on monthly data) the calendar length of each step: 366 days in a
  leap year, the days of each month. It used pint's year of 365.25 days, so
  converting EDGAR's `kg/m**2/s` to `Gg/km**2/yr` before `integrate()` made the
  2020 total 0.2% low and the 2022 total 0.07% high, and a flux per year (GFEI,
  Vulcan) converted to a flux per second was off the other way. The totals are
  now the same in any unit. `standardize_units=True` converts the same way. The
  plain-array `convert_units` has no time steps and keeps pint's year, as its
  docstring now says.
- `sum_sectors`, and so `Inventory.total_emissions` and `integrate()`, raise a
  `ValueError` when the sectors are in different units (#146). They added the
  numbers as they were and labeled the sum with the first sector's units: a
  sector in kg m-2 s-1 and one in g m-2 s-1 gave 2 kg m-2 s-1, not 1.001.
  `Inventory.get_units()`, and with it `absolute_emissions`, also raise instead of
  using the first sector's area and time units for all of them. The message names
  each sector's units and says to convert them to one first
  (`Inventory.convert_units`, or `standardize_units=True` when building the
  inventory). Two spellings of one unit (`kg/m2/s`, `kg m-2 s-1`) are the same
  unit. lair's own loaders put every sector in one unit, so they are unchanged.
- The docstring examples of `geo.cosine_weights`, `pcaps.determine_pcap_events`
  and the `pollutants` module run as written.
- `soundings.download_sounding`, and so `download_soundings` and
  `get_soundings(download=True)`, saves every sounding in the units
  `Sounding.units` names (#98). Wyoming's service now sends the winds in m/s, and
  a file saved with them was labeled knots, so a folder held both units and
  `get_soundings` interpolated them together. `speed`, `u_wind` and `v_wind` are
  converted to knots from the unit siphon reports for each, and a unit that is
  missing, or is not a speed unit pint knows, raises a `ValueError` that names
  the column and the unit. The station's `elevation`, which Wyoming no longer
  sends, is saved as the height of the first level (the ground), so
  `pcaps.valleyheatdeficit` works on a sounding downloaded now, as it does on
  an older one. A file already saved is not changed: one saved with siphon 0.11
  before this fix has its winds in m/s, and is converted by deleting it and
  downloading it again.

### Removed

- `background.get_well_mixed` (#113). It was two lines of pandas, and the part it
  could not do for you, the time zone, is the part that went wrong: it kept the
  rows whose index hour was 12 to 16 as the index stood, so data in UTC (all
  UATAQ data) was averaged over 12 to 16 UTC, which in Utah is 5 to 9 in the
  morning, with nothing to say so. Nothing in lair, slv, fips or uataq called
  it. Put the data in local time, then select the hours with pandas, as the
  clock example shows: `local = data.tz_convert("MST")` (an index with no zone
  is UTC: `data.tz_localize("UTC").tz_convert("MST")`), then
  `local[local.index.hour.isin(AFTERNOON)].resample("D").mean()`, with
  `AFTERNOON` from `lair.clock`. `"MST"` is standard time all year;
  `"America/Denver"` follows daylight saving, which moves the hours an hour
  earlier in summer. Each day is labeled at midnight in that zone.
- `clock.periodindex_to_binedges` (#115). Nothing used it, and its edges were
  wrong: the last edge was the last period's end time (one instant before the
  next period starts), and a period missing from the index was not an edge, so
  a time in it was counted in the period before. To put times in periods, use
  pandas: `times.to_period("M")`. For bin edges of consecutive periods,
  `periods.start_time.append(pd.DatetimeIndex([(periods[-1] + 1).start_time]))`.

## [2026.12.9] - 2026-10-20

### Added

- A quickstart page, and a worked example that totals an inventory over a
  region with `integrate()`, regrids it conservatively and checks that the
  total is kept. It explains why a flux goes through `Inventory.regrid` or
  `resample` (conservative) rather than `lair.geo.resample` (bilinear).
- Worked examples for soundings (download, read, potential temperature, and
  when `get_soundings` downloads), `clock` (local time, daily cycle, afternoon
  and seasonal means, decimal dates), HRRR `Winds` (UTC times, wind direction
  convention) and CarbonTracker (data folder, `download`, `sample`,
  `background`).
- The API pages of `diurnalPlot`, `seasonalPlot`, `polarPlot`, `polarFreq`,
  `log10formatter`, `truncate_colormap` and `terrain_cmap` show a figure, drawn
  from synthetic data. The examples run whenever the docs build, so a change
  that breaks one fails the build.
- A worked example that converts a methane flux from moles to mass with the
  `mass_flux` pint context and a molecular weight, and warns that pint's `kt` is
  a knot. The clock example gains a section on the errors `convert_timezones`
  raises: a time without `fromtz`, and a local time that daylight saving time
  repeats or skips (`ambiguous=`, `nonexistent=`).
- A worked example, "Estimate a background", that runs `rolling_baseline`,
  `get_well_mixed` with `thoning`, and `phase_shift_corrected_baseline` side by
  side on one series with a known background, and links to CarbonTracker's
  background for air from upwind.
- A worked example, "Draw a map of an inventory": EDGAR's methane over Utah with
  state lines, tick labels, the grid and a small map of where it is, and the same
  for a made-up footprint. It says that `Inventory.plot()` averages every time
  step by default (about a minute for EDGAR v8's 53 years), as the docstring now
  does too.

### Changed

- lair requires pandas 3 or newer (`pandas>=3.0`; breaking). Every environment
  lair is tested in already ran pandas 3, and nothing tested pandas 2. If yours
  has pandas 2, upgrade it (`pip install -U "pandas>=3"`, or the conda
  equivalent). The one piece of code that only pandas 2 needed is gone:
  `clock.convert_timezones` no longer translates pytz's `AmbiguousTimeError` and
  `NonExistentTimeError` into a `ValueError`, because pandas 3 raises a
  `ValueError` itself.
- lair requires pint 0.24.4 or newer (`pint>=0.24.4`; breaking), and `import lair`
  raises `ImportError` when pint has no `sort_by_dimensionality`, which sets the
  order a unit prints in (`kg/km**2/d`). It used to go on with pint's own order
  (`kg/d/km**2`), and `Inventory.get_units`, which reads a flux unit's quantity,
  area and time in the dimension order, then mislabeled the parts. pint 0.24.0
  is the first release with the function, but 0.24.0 to 0.24.3 do not import
  with flexparser 0.4, so the floor is 0.24.4. If you have an older pint,
  upgrade it (`pip install -U "pint>=0.24.4"`).
- The install instructions (README and front page) are rewritten. They install
  from GitHub with the extras (`pip install lair` is an unrelated project on
  PyPI), with a conda route that has ESMF (needed for grid-cell areas, inventory
  totals and regridding) and a pip route without it, and they say which
  `LAIR_*` variables each module needs, that the first `import lair` downloads
  NOAA's CCG filter (and how to skip it or place it by hand), and how to install
  on CHPC. The extras table lists `synoptic` under `requests` and `pollutants`
  under `science`.
- The environment with every extra is built by [pixi](https://pixi.sh) from
  `pyproject.toml` and `pixi.lock` (`pixi install`), with ESMF and `xesmf` from
  conda-forge. `env-dev.yml` is gone, so lair's dependencies are listed in one
  place, and CI runs the whole test suite in that environment.
- The Examples page describes each example, and the quickstart links to it
  instead of listing them. The front page links to the soundings example for
  when `get_soundings` downloads, and its Disclaimer has the README's text on
  AI coding agents.
- "Data locations" and "What needs which data" are on a page of their own, second
  in the top bar, instead of on the front page (a link to
  `index.html#data-locations` no longer lands on them). The page also links each
  variable to the example that shows its folder layout, says which pollutant
  spellings are case-sensitive, and says what lair caches and how large that
  gets. The layouts of EDGAR v7 and v8 monthly, EPA, GFEI, Vulcan, WetCHARTs and
  `GMLData` are in the Notes of their classes.

### Removed

- The `**kwargs` of `soundings.get_soundings`. It never used them, so a
  misspelled argument was ignored without a message (`month=[1]` returned every
  month); it now raises `TypeError`. The arguments are `station`, `start`, `end`,
  `sounding_dir`, `months` and `driver`.
- `lair.config.CACHE_DIR`, a string fixed when lair was imported (#105). Code
  that read it calls `lair.config.get_cache_dir()`, which returns a `Path`
  (`str(get_cache_dir())` for the old string). Code that set it, such as a test,
  sets the `LAIR_CACHE_DIR` environment variable instead
  (`os.environ["LAIR_CACHE_DIR"] = ...`, or pytest's `monkeypatch.setenv`).

### Fixed

- `geo.gridcell_area` gives each cell of a lat-lon grid its exact area on the
  WGS84 ellipsoid (#144). It used the ellipsoid's radius at the cell's latitude
  as the radius of a sphere, which made a 1-degree cell 0.67% too large at the
  equator, 0.18% too small at 40.5 N and 1.3% too small at 80.5 N, and
  `Inventory.gridcell_area`, `absolute_emissions` and `integrate()` carried the
  same error (a total over the Salt Lake Valley 0.18% low). The area is now
  computed in closed form from the cell's edges, with the authalic latitude,
  and agrees with pyproj's geodesic areas to 1e-9; a 0.1-degree cell at 40.75 N
  is 93.783 km2 (it was 93.611; EPA's own `grid_cell_area`, a sphere of 6371
  km, gives 93.667). `R=` still gives the area on a sphere of that radius.
- Grid-cell areas, and so `Inventory.absolute_emissions` and `integrate()`, no
  longer need ESMF: they are computed without xesmf, so a pip install can total
  an inventory. Regridding still needs ESMF. A lat-lon grid whose `lat` and
  `lon` are 2-D raises a `ValueError` (it failed with a `KeyError` before).

- `geo.gridcell_area` returns an array whose only attribute is `units` (`km2`).
  On a lat-lon grid it also carried the latitude's `axis: 'Y'`, which marks a
  coordinate, and `Inventory.absolute_emissions` passed it on to the variable of
  every sector (#136). On a projected grid `units` now reads `km2`, not pint's
  `kilometer ** 2`.
- `geo.earth_radius` of a `DataArray` returns the radius under its own
  attributes (`long_name: Earth radius`, `units: km`) and the name
  `earth_radius` (#139). It kept the latitude's, `units: degrees_north`,
  `long_name: latitude` and, for a grid set up with `write_rio_crs`, `axis: 'Y'`
  and `standard_name: latitude`, which labeled a radius in kilometers as a
  latitude in degrees. A number or a NumPy array is unchanged.
- `pcaps.determine_pcap_events` counts an event's length in time, on the
  12-hourly grid of the soundings, not in rows (#112). A missing sounding was
  skipped over, so soundings above the threshold on either side of a gap of any
  length (a few days, or a summer without soundings) ran together into one
  event; and a NaN value split an event in two, so five soundings above the
  threshold with a NaN in the middle gave no event. Now one missing or NaN
  sounding between two above the threshold is taken as above (and counts toward
  `min_periods`), and a longer gap, or one next to a sounding at or below the
  threshold, ends the event. A series whose times are not 12 hours apart, or
  that repeats a time, raises `ValueError`. On the Salt Lake City soundings of
  1998 to 2025 (threshold 4.04, `min_periods=3`), 175 events become 174: five
  change, two of them since 2014 (December 2021, where two events become one
  across a NaN sounding, and January 2025, which ends 36 hours earlier at two
  missing soundings).
- CarbonTracker-CH4 2025 mole fractions are labeled by the center of each
  3-hour mean (01:30, 04:30, ... UTC), as CT-CH4-2023 and CarbonTracker CO2
  already were (#143). lair took the file's `time`, which in CT-CH4-2025 is the
  end of each period (03:00, 06:00, ...), so `molefractions`, `sample` and
  `background` gave every CT-CH4-2025 value a time 1.5 hours late, and
  `sample`, which takes the nearest time, gave a point in the first half of a
  period the period before. Every release now takes its times from the file's
  `time_components`, which hold the centers, and `time_bounds` (only in
  CT-CH4-2025) move with them (00:00-03:00, ...). The times are
  `datetime64[ns]` for every release (CT-CH4-2023's were `datetime64[us]`).
  CT-CH4-2023 and CT2019B values and times are unchanged. A `molefractions`
  cache of CarbonTracker-CH4 made before this change is not used again (its key
  names the old function), so the next read opens the files.

- A conversion in the `mass_flux` pint context without `mw` (the molar mass),
  or with one that is not a molar mass (a plain number such as `16.04`), raises
  a `TypeError` that names `mw` and shows what to pass,
  `mw=16.04 * units("g/mol")`. It used to raise
  `TypeError: <lambda>() missing 1 required positional argument: 'mw'`, or, for
  a plain number, a `DimensionalityError` that did not mention `mw`. A
  conversion given a molar mass is unchanged.
- `CarbonTrackerCH4.molefractions` and `CarbonTrackerCO2.molefractions` no
  longer crash or fail with `NetCDF: HDF error` when they open the files in
  parallel, the default (#121). The files were opened on threads, and netCDF-C
  and HDF5 are not thread-safe; xarray holds its lock only while it opens a
  file, so reading the files' variables and attributes at once fails with
  netCDF4 1.6.1 and later, which release Python's GIL around each netCDF-C
  call (most often with 1.7). They are now opened in worker processes, one for each CPU the
  job may use, which also makes the first open of a year of daily files about
  three times faster than opening them one at a time (9 s against 25 s with 8
  CPUs). A script that reads `molefractions` needs the
  `if __name__ == "__main__":` guard (the workers import it again); without
  it, a `RuntimeError` says so. `parallel_parse=False` opens the files one at a
  time, as before.
- `hrrr.Winds` reads the right hour for times with a time zone (#99). The S3
  key was formatted in the time's own zone, so 05:00 in `America/Denver` (12:00
  UTC) read the 05 UTC analysis while the index still showed 05:00-07:00. Times
  with a time zone are now converted to UTC to choose the analysis, in
  `create_s3_group_url` and so in every key built on it; times without one are
  taken as UTC, as before, and `Winds.data` keeps the times as given.
- `soundings.download_sounding` asks Wyoming for the right hour, and names the
  file for it, when `date` has a time zone (#104). It formatted the time in its
  own zone, though Wyoming reads UTC, so 05:00 in `America/Denver` (12:00 UTC)
  asked for the 05 UTC sounding and saved it as `SLC_2024011505.csv`. Times with
  a time zone are now converted to UTC first, and times without one are taken
  as UTC, as before. `download_soundings` and `get_soundings` already converted,
  so only a direct call was affected.
- `background.thoning` and `thoning_filter` no longer raise `ZeroDivisionError`
  on data more often than daily (hourly, 30-minute) with no gap of a day, or on
  daily data within one leap year (#94). NOAA's filter estimates
  `sampleinterval` only from steps of about a day or more; when there are none,
  lair now passes the median step between samples (in days, 1/24 for hourly
  data). Every call that worked before gives the same result, and the
  docstrings document `sampleinterval`.
- `import lair.soundings` without `requests` raises the same "Optional `lair`
  dependency 'requests' not found" error as the other optional imports, not a
  bare `ModuleNotFoundError`.
- `import lair` works when the home directory is read-only (a container or a
  sandbox). It used to make the cache folder (`LAIR_CACHE_DIR`, default
  `.cache/lair` in the home directory) and fail with a `PermissionError`,
  though only `lair.noaa.CarbonTracker` uses the cache. The folder is now made the first
  time `lair.noaa` saves a cache file there. When it cannot be made, the error
  names the folder and `LAIR_CACHE_DIR` (`cache=False` caches nothing).
  The folder may not exist until something is cached.
- `LAIR_CACHE_DIR` takes effect when it is set after `import lair` (#105). lair
  read it once, when `lair.config` was imported, so a script or notebook that
  set it below its imports got the default folder (`.cache/lair` in the home
  directory) and no message. It is now read when the cache is used, as the other
  `LAIR_*` variables are, through the new `lair.config.get_cache_dir()`. An
  empty `LAIR_CACHE_DIR` is now read as unset (the default folder), as the data
  variables already are; it used to mean the current folder.
- Docstrings that said something false are corrected:
  `background.phase_shift_corrected_baseline` no longer lists a `timezone`
  parameter it does not have, `rolling_baseline` no longer prints `{q}` and
  `{window}` literally, `Sounding.interpolate` documents `interval` (not
  `step`), `thoning` documents `smooth_time`, and `hrrr`'s `chunk_id` is
  documented as the string it is (`"4.5"`), not an `int` or a `float`.
  `geo.add_extent_map` and `Sounding.units`, which were unfinished or cut off,
  are documented in full.
- The constants of `lair.meteorology` (`Rstar`, `Rd`, `kb`, `cp`, `g`,
  `epsilon`) and `lair.pcaps` (`Rd`, `cp`) are plain floats, as their comments
  said, not 0-d numpy arrays, so `help()` no longer prints numpy's
  documentation under each. The values are the same; a scalar call such as
  `ideal_gas_law` now returns a `float` where it returned a `numpy.float64`.
- The `requests` extra requires s3fs 2023.10.0 or newer. Without a floor, a new
  install could pair the newest boto3 with s3fs 0.4.2, from 2020, because the
  newest boto3 is often ahead of what s3fs's aiobotocore allows.
- `inventories` and `noaa` no longer raise xarray's `FutureWarning` about the
  changing defaults of `compat`, `data_vars`, `coords` and `join` when they
  open several files (Vulcan, WetCHARTs, EDGAR v8 annual, the CarbonTracker
  mole fractions). lair names today's values, so what the loaders return does
  not change when xarray's defaults do.
- `parallel.parallelize` counts the CPUs the process may use, not every CPU of
  the machine (#114). `num_processes="max"` started one process per CPU of the
  node (104 on the node where it was found) in a Slurm job, or under `taskset`,
  that was limited to a few, and an integer request was capped at that same
  count. Both now use the CPUs the process is allowed (`os.sched_getaffinity`),
  so a job with 16 CPUs gets at most 16 processes. On macOS and Windows, which
  do not report them, the machine's CPU count is used, as before.

## [2026.12.8] - 2026-10-09

### Added

- lair ships `py.typed`, so type checkers read its annotations.
- The documentation has a version dropdown. The site opens at the latest
  release, `dev/` follows `main`, and each release keeps its own pages.
- The API reference has a page for each class, with tables of its attributes and
  methods, and a page for each member, as in pandas. A subclass links to the
  members it inherits.
- `inventories.sum_sectors(exclude=[...])` leaves the named sectors out of a
  total, and raises `ValueError` for a name the inventory does not have. The
  EPA v1 and v2 docstrings say what each product's total covers: v1 annual
  includes `Forest_Fires`, v1 monthly and daily files hold only some sectors,
  and v2 express includes the supplemental `PostMeter`.

### Changed

- Python 3.11 or newer is required, and `typing-extensions` is no longer a
  dependency (breaking).
- lair no longer turns on pandas' copy-on-write option under pandas 2. Setting
  it changed pandas for the caller's whole session. `config.pandas_CoW` is gone.

### Fixed

- `plotter.HandlerDashedLines` draws legend dashes that match a thick dashed
  segment. They were scaled by the line width twice, so a segment 3 points wide
  got dashes 3 times too long.
- `records.list_files(ignore_case=False)` is case-sensitive on every operating
  system. It ignored case on Windows.
- `clock.convert_timezones(driver="pandas")` raises the `ValueError` it
  documents for input that is not a DataFrame or Series. It raised `TypeError`.
- `records.ftp_download` closes its FTP connection however the download ends.
  It left the control socket open when a transfer failed or the server did not
  answer QUIT (Python then warned of an unclosed socket, which fails strict test
  runs downstream; seen on the first `import lair`, which downloads the CCG filter).

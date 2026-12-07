"""
Gridded emission inventories.

An emission inventory is an accounting of the amount of a pollutant released
into the atmosphere, by source sector, over an area and a period, usually a
year. :class:`Inventory` holds one on a grid, one variable per sector, as a
flux with pint units, and gives its totals (:attr:`~Inventory.total_emissions`,
:attr:`~Inventory.absolute_emissions`, :meth:`~Inventory.integrate`), units
(:meth:`~Inventory.convert_units`) and grid (``clip``, ``regrid``,
``resample``). Its subclasses read the archives of EDGAR, the EPA, GFEI, Vulcan
and WetCHARTs from ``$LAIR_INVENTORY_DIR``. :doc:`/examples/inventory` totals
EDGAR over a region. The module needs the ``geo`` and ``science`` extras, and
regridding needs ESMF as well (see :ref:`optional-dependencies`).
"""

from __future__ import (
    annotations,
)  # keep optional-dep annotations (e.g. shapely Polygon) lazy

import copy
import datetime as dt
import functools
import itertools
import logging
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, ParamSpec, Self, TypeVar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pint
import pyproj
import xarray as xr
from xarray import DataArray, Dataset

from lair import geo, units
from lair._optional import import_optional_dependency
from lair.config import get_data_dir
from lair.geo import (
    CRS,
    PC,
    _lonlat_names,
    round_latlon,
    wrap_lons,
    write_rio_crs,
)
from lair.pollutants import get_pollutant

# Optional dependency for chemistry calculations
molmass = import_optional_dependency("molmass")
shapely = import_optional_dependency("shapely")
from molmass import Formula  # noqa: E402
from shapely import Polygon  # noqa: E402

__all__ = [
    "INVENTORY_DIR_ENV",
    "molecular_weight",
    "convert_units",
    "sum_sectors",
    "Inventory",
    "MultiModelInventory",
    "EDGAR",
    "EDGARv7",
    "EDGARv8",
    "EPA",
    "EPAv1",
    "EPAv2",
    "GFEI",
    "GFEIv1",
    "GFEIv2",
    "Vulcan",
    "WetCHARTs",
]

logger = logging.getLogger(__name__)

#: Environment variable holding the inventory archive root
#: (with EDGAR/, EPA/, GFEI/, vulcan/ and WetCHARTs/ subdirectories)
#:
#: .. seealso:: :ref:`data-locations`, which lists every variable; each
#:    inventory's Notes show its folder.
INVENTORY_DIR_ENV = "LAIR_INVENTORY_DIR"

#: The pint format of the ``units`` attribute an :class:`Inventory` writes:
#: abbreviated and compact, as in ``kg/km**2/d``.
#:
#: .. seealso:: :attr:`Inventory.data`, whose variables carry it.
_DEFAULT_PINT_FMT = "~C"

_Regrid_Methods = Literal["conservative", "conservative_normed"]

_XarrayT = TypeVar("_XarrayT", bound=DataArray | Dataset)
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _keep_attrs(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """
    Run ``func`` with xarray keeping attributes through its operations.

    Inventory variables carry ``units``, ``long_name`` etc. that must survive
    arithmetic and reductions (older xarray drops them by default). The option
    is set only while ``func`` runs, never globally: user code keeps xarray's
    own default (GitHub issue #38).
    """

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with xr.set_options(keep_attrs=True):
            return func(*args, **kwargs)

    return wrapper


#: The pint unit of one time step. A flux per this unit integrates over exactly
#: one step (quarterly has no pint unit and always goes through seconds).
#: The time steps lair knows how to measure (``_seconds_per_step``).
_TIME_STEPS = ("annual", "monthly", "quarterly", "biweekly", "daily", "hourly")

_STEP_UNITS = {
    "annual": "year",
    "monthly": "month",
    "biweekly": "fortnight",
    "daily": "day",
    "hourly": "hour",
}


def molecular_weight(pollutant: str) -> pint.Quantity:
    """
    Calculate the molecular weight of a pollutant.

    A name in :data:`lair.pollutants.POLLUTANTS` gives that pollutant's
    :attr:`~lair.pollutants.Pollutant.molar_mass`, whatever its case, so NOx is
    taken as NO2, the usual reporting basis for NOx emissions. Any other
    string is read as a chemical formula, with its capitals (``'C'`` for
    Vulcan's carbon). An aerosol (``'BC'``, ``'PM2.5'``) has no formula and no
    molar mass, so it raises.

    Parameters
    ----------
    pollutant : str
        A known pollutant (``'ch4'``, ``'NOx'``) or a chemical formula
        (``'C'``).

    Returns
    -------
    pint.Quantity
        The molecular weight.

    Raises
    ------
    ValueError
        If the pollutant is an aerosol, which has no chemical formula, or the
        string is not a chemical formula.

    See Also
    --------
    convert_units : Converts between an amount (mol) and a mass with it.

    Examples
    --------
    >>> from lair.inventories import molecular_weight
    >>> mw = molecular_weight("CH4")
    >>> f"{mw:.3f~P}"
    '16.043 g/mol'
    >>> f"{molecular_weight('NOx'):.3f~P}"  # as NO2
    '46.006 g/mol'
    """
    try:
        return get_pollutant(pollutant).molar_mass
    except KeyError:  # not a known pollutant: read it as a formula
        return Formula(pollutant).mass * units("g/mol")


def convert_units(data: _XarrayT, pollutant: str, dst_units: Any) -> _XarrayT:
    """
    Convert the units of a data array or dataset.

    The data either has pint units (``.pint.quantify()``, what an
    :class:`Inventory` holds) or is plain, with a ``units`` attribute. It comes
    back the same way: pint units in, pint units out; plain in, plain out, with
    the ``units`` attribute and the values converted and everything else (name,
    coordinates and their attributes, other attributes) as it was. A conversion
    between an amount (mol) and a mass (kg) uses the molecular weight of
    ``pollutant``, through the ``mass_flux`` pint context; a conversion between
    two masses, or two amounts, needs no molecular weight, so an aerosol such
    as ``'BC'`` converts between masses.

    The data has no time steps here, so a flux per year is per pint's year of
    365.25 days, and a flux per month per a twelfth of it.
    :meth:`Inventory.convert_units` gives a flux per year on annual data the
    length of each year instead (366 days in a leap year), and a flux per month
    on monthly data the length of each month.

    Parameters
    ----------
    data : xr.DataArray | xr.Dataset
        The data to convert. A dataset converts every variable, so each needs
        units.
    pollutant : str
        The pollutant, as a chemical formula (see :func:`molecular_weight`).
    dst_units : Any
        The destination units.

    Returns
    -------
    xr.DataArray | xr.Dataset
        The data with converted units. ``data`` itself is not changed.

    Raises
    ------
    TypeError
        If ``data`` is not an xarray DataArray or Dataset.
    ValueError
        If plain data has no ``units`` attribute, or the conversion is of an
        aerosol, which has no molecular weight, and is not between two masses
        or two amounts (the message gives the units' mismatch and the missing
        formula).

    See Also
    --------
    Inventory.convert_units : The same for an inventory's data, with the
        calendar length of each time step.
    molecular_weight : The molecular weight the conversion uses.

    Examples
    --------
    A grid of methane fluxes read from a file, in nmol m-2 s-1, to kg km-2 d-1:

    >>> import xarray as xr
    >>> from lair.inventories import convert_units
    >>> flux = xr.DataArray(
    ...     [[10.0, 20.0], [30.0, 40.0]],
    ...     dims=("y", "x"),
    ...     attrs={"units": "nmol m-2 s-1"},
    ... )
    >>> kg = convert_units(flux, "CH4", "kg km-2 d-1")
    >>> kg.attrs["units"]
    'kg km-2 d-1'
    >>> round(float(kg[0, 0]), 2)
    13.86

    A flux per year is per pint's year of 365.25 days:

    >>> per_second = xr.DataArray([1.0], dims="x", attrs={"units": "kg m-2 s-1"})
    >>> per_year = convert_units(per_second, "CH4", "kg m-2 yr-1")
    >>> float(per_year[0]) / 86400  # days
    365.25
    """
    if not isinstance(data, xr.Dataset | xr.DataArray):
        raise TypeError("data must be an xarray Dataset or DataArray")

    data = data.copy()
    arrays = [data] if isinstance(data, xr.DataArray) else list(data.data_vars.values())
    plain = all(array.pint.units is None for array in arrays)
    if plain:
        _quantify_from_attrs(arrays)

    # The molecular weight is needed only to convert mass <--> substance (through
    # a custom pint context), so an aerosol converts between masses.
    try:
        data = data.pint.to(dst_units)
    except (pint.errors.PintError, ValueError) as first:
        try:
            mw = molecular_weight(pollutant)
        except ValueError as no_mw:
            # Say why the first conversion failed: the units may differ in more
            # than mass and amount, whatever the pollutant is
            why = first.exceptions[0] if isinstance(first, ExceptionGroup) else first
            raise ValueError(
                f"Cannot convert to {dst_units!r}: {why}. {no_mw} Only a "
                "conversion between two masses or two amounts works for it."
            ) from first
        with units.context("mass_flux", mw=mw):
            data = data.pint.to(dst_units)
    if plain:
        data = data.pint.dequantify()

    if isinstance(data, xr.Dataset):
        for var in data.data_vars:
            data[var].attrs["units"] = dst_units
    else:
        data.attrs["units"] = dst_units
    return data


def _quantify_from_attrs(arrays: Sequence[DataArray]) -> None:
    """
    Give each array the pint units of its ``units`` attribute, in place.

    Only the values are wrapped. ``.pint.quantify()`` also reads the units of
    the coordinates (``degrees_north``) and drops that attribute from them, which
    a caller who passed plain data does not expect to lose.
    """
    missing = [
        "data" if array.name is None else array.name
        for array in arrays
        if "units" not in array.attrs
    ]
    if missing:
        raise ValueError(
            "Data without pint units needs a 'units' attribute "
            f"(no units attribute on {missing})"
        )
    for array in arrays:
        array.data = units.Quantity(array.data, array.attrs.pop("units"))


def _open_mfdataset(
    files: list[Path], preprocess: Callable[[Dataset], Dataset] | None = None
) -> Dataset:
    """
    Open ``files`` as one dataset, combined the way xarray does it today.

    xarray is changing the defaults of the four arguments named here (it warns
    since 2025.08), and it warns that the new ones change what Vulcan and
    WetCHARTs load and raise on EDGAR v8's annual files. Naming today's values
    keeps the result the same on any xarray, and keeps the warning quiet.

    The files are NetCDF, so ``engine="netcdf4"`` is named too: xarray does not
    then ask each backend whether it can open each file. That saves a few seconds
    when opening the 1,247 files of EDGAR v8's annual methane.
    """
    return xr.open_mfdataset(
        files,
        preprocess=preprocess,
        engine="netcdf4",
        compat="no_conflicts",
        data_vars="all",
        coords="different",
        join="outer",
    )


def _quantify_data_only(
    data: Dataset, units_map: dict[Any, Any] | None = None
) -> Dataset:
    """
    Attach pint units to a dataset's variables while leaving its coordinates alone.

    Real inventory files carry ``units: degrees_north`` on lat/lon, and
    pint-xarray quantifies any variable with a ``units`` attribute unless it is
    told otherwise. A coordinate *index* wrapped in a pint Quantity cannot be
    aligned against a plain one, which silently breaks every operation that
    combines the data with something derived from it -- notably
    :attr:`Inventory.gridcell_area`, and so ``absolute_emissions`` and
    ``integrate``. Mapping each coordinate to ``None`` keeps them plain.
    """
    mapping: dict[Any, Any] = dict(units_map or {})
    mapping.update({coord: None for coord in data.coords})
    return data.pint.quantify(mapping)


def _require_same_units(unit_of: Mapping[str, Any]) -> None:
    """
    Raise a ``ValueError`` unless every sector is in the same units.

    ``unit_of`` maps each sector to its units: a string (the ``units`` attribute,
    or ``None`` when it has none) or a pint unit. Two spellings of one unit
    (``kg/m2/s``, ``kg m-2 s-1``) are the same.
    """
    values = list(unit_of.values())
    if all(u == values[0] for u in values):
        return
    if all(u is not None for u in values) and len({units.Unit(u) for u in values}) == 1:
        return
    listed = ", ".join(
        f"{sector}: {u:~C}" if isinstance(u, pint.Unit) else f"{sector}: {u}"
        for sector, u in unit_of.items()
    )
    raise ValueError(
        f"The sectors are in different units ({listed}). Convert them to one unit "
        "first with Inventory.convert_units."
    )


def sum_sectors(data: Dataset, exclude: list[str] | None = None) -> DataArray:
    """
    Sum emissions from all sectors in the dataset.

    What "all sectors" covers depends on the product: see each inventory's docstring
    (e.g. EPA v1 annual includes ``Forest_Fires``, EPA v2 express includes the
    supplemental ``PostMeter``).

    Parameters
    ----------
    data : xr.Dataset
        The inventory data with emissions from multiple sectors as different
        variables, each with a ``units`` attribute, all in the same units.
    exclude : list of str, optional
        Sectors to leave out of the sum, e.g. ``["Forest_Fires"]``.

    Returns
    -------
    xr.DataArray
        The sum of emissions from the sectors, in their units. A cell where
        every sector is NaN, as outside a ``clip(geom=)``, stays NaN; a cell
        where only some sectors are NaN sums the others.

    Raises
    ------
    ValueError
        If ``exclude`` names a sector that is not in ``data``, if a sector has
        no ``units`` attribute (data with pint units, from
        :meth:`Inventory.quantify`, has none), or if the sectors that are summed
        are in different units (the numbers cannot be added as they are;
        convert them to one unit first).

    See Also
    --------
    Inventory.total_emissions : This sum of an inventory's data.
    Inventory.integrate : The total over a region, as a mass.

    Examples
    --------
    A sector with no emission in a cell (NaN) adds nothing there, and a cell
    where every sector is NaN stays NaN:

    >>> import xarray as xr
    >>> from lair.inventories import sum_sectors
    >>> units = {"units": "kg m-2 s-1"}
    >>> data = xr.Dataset(
    ...     {
    ...         "energy": ("x", [1.0, float("nan"), float("nan")], units),
    ...         "waste": ("x", [2.0, 3.0, float("nan")], units),
    ...     }
    ... )
    >>> sum_sectors(data).values
    array([ 3.,  3., nan])
    >>> sum_sectors(data, exclude=["energy"]).values
    array([ 2.,  3., nan])
    """
    if exclude:
        unknown = sorted(set(exclude) - set(data.data_vars))
        if unknown:
            raise ValueError(
                f"Not sectors in this inventory: {unknown}. "
                f"Sectors: {sorted(map(str, data.data_vars))}"
            )
        data = data.drop_vars(exclude)
    no_units = [str(var) for var in data.data_vars if "units" not in data[var].attrs]
    if no_units:
        raise ValueError(
            f"No units attribute on {no_units}. Pass plain data, such as "
            "Inventory.data, not data with pint units (Inventory.quantify())."
        )
    _require_same_units(
        {str(var): data[var].attrs.get("units") for var in data.data_vars}
    )
    total = data.to_array(dim="sector", name="emissions").sum("sector", min_count=1)
    total.attrs["long_name"] = "Total Emissions"
    total.attrs["units"] = data[list(data.data_vars)[0]].attrs["units"]

    return total


def _label_period_starts(data: Dataset, bounds: str = "time_bnds") -> Dataset:
    """
    Label each time step by the start of its period, read from CF time bounds.

    Some providers label a step by its middle (Vulcan, WetCHARTs); lair labels
    every step by its start (see :class:`Inventory`).

    Parameters
    ----------
    data : xr.Dataset
        Data with a ``time`` coordinate and a decoded ``(time, 2)`` bounds variable.
    bounds : str, optional
        The name of the bounds variable, by default 'time_bnds'.

    Returns
    -------
    xr.Dataset
        The data with ``time`` set to the lower bound of each step.
    """
    start = data[bounds][:, 0]
    if not np.issubdtype(start.dtype, np.datetime64):
        raise ValueError(f"{bounds!r} was not decoded to datetimes ({start.dtype})")
    return data.assign_coords(time=start.values)


def _seconds_per_step(data: Dataset, time_step: str) -> DataArray:
    """
    Return the true calendar length of each time step of ``data``, in seconds.

    Leap years have 366 days and months their actual number of days. lair
    follows the calendar rather than any product's own convention; EDGAR
    (v7 ``cell_method``, v8 ``global_total``) uses the calendar too.
    """
    if "time" not in data.dims:
        raise ValueError(
            "The data has no time dimension, so a flux per second cannot be "
            "multiplied by the length of a time step. Give it one, or use units "
            f"per {time_step} step."
        )
    time = data.time
    if time_step == "annual":
        seconds_per_step = (
            (time.dt.is_leap_year * 366 + (~time.dt.is_leap_year) * 365) * 24 * 3600
        )
    elif time_step == "monthly":
        seconds_per_step = time.dt.days_in_month * 24 * 3600
    elif time_step == "quarterly":
        t = time.to_index()  # days in each 3-month quarter starting at `time`
        seconds_per_step = (
            ((t + pd.DateOffset(months=3)) - t).days.to_numpy() * 24 * 3600
        )
    elif time_step == "biweekly":
        seconds_per_step = np.full(time.size, 14 * 24 * 3600)
    elif time_step == "daily":
        seconds_per_step = np.full(time.size, 24 * 3600)
    elif time_step == "hourly":
        seconds_per_step = np.full(time.size, 3600)
    else:
        raise ValueError(f"Time step {time_step} not supported")
    if isinstance(seconds_per_step, xr.DataArray):
        seconds_per_step = seconds_per_step.data
    return data.assign(sec_per_step=("time", seconds_per_step)).sec_per_step


def _check_time_step(time_step: str, allowed: Iterable[str]) -> None:
    """Raise a ``ValueError`` naming the allowed values unless ``time_step`` is one."""
    allowed = list(allowed)
    if time_step not in allowed:
        raise ValueError(f"time_step must be one of {allowed}, not {time_step!r}")


def _is_per_step(unit: Any, time_step: str) -> bool:
    """
    Whether ``unit`` is a rate per one time step of ``time_step``.

    A flux per year with annual data, per month with monthly data, and so on
    (``_STEP_UNITS``). The unit is read as quantity, area and time, as
    :meth:`Inventory.get_units` reads it.
    """
    step_unit = _STEP_UNITS.get(time_step)
    if step_unit is None or unit is None:
        return False
    parts = f"{units.Unit(unit):~C}".split("/")
    return len(parts) == 3 and units.Unit(parts[2]) == units.Unit(step_unit)


@_keep_attrs
def _convert_units_by_step(
    data: Dataset, pollutant: str, dst_units: Any, time_step: str
) -> Dataset:
    """
    Convert pint-quantified inventory data, with the calendar for a per-step unit.

    A flux per time step (per year with annual data, per month with monthly data)
    covers the calendar length of that step: 366 days in a leap year, the days of
    each month. pint alone would use its year of 365.25 days and a month of 1/12
    of that. So a variable in a per-step unit is first made a flux per second
    with each step's own length, and a per-step ``dst_units`` is reached from a
    flux per second the same way. Any other conversion is :func:`convert_units`.
    """
    dst_per_step = _is_per_step(dst_units, time_step)
    src_per_step = [
        var for var in data.data_vars if _is_per_step(data[var].pint.units, time_step)
    ]
    if "time" not in data.coords or not (dst_per_step or src_per_step):
        return convert_units(data, pollutant, dst_units)

    step = units(_STEP_UNITS[time_step])
    seconds = _seconds_per_step(data, time_step) * units("s")
    data = data.copy()
    for var in src_per_step:
        data[var] = data[var] * step / seconds
    if dst_per_step:
        per_second = units.Unit(dst_units) * step.units / units.Unit("s")
        data = convert_units(data, pollutant, per_second)
        data = data * seconds / step
    return convert_units(data, pollutant, dst_units)


class Inventory:
    """
    Base class for inventories.

    An inventory holds a flux on a grid, one variable per sector, with pint
    units. The subclasses (:class:`EDGARv8` and the others) read a product's
    files; this class also takes a dataset of your own.

    Time labels mark the **start** of each time step, whatever the provider
    uses: Jan 1 for annual data, the 1st of the month for monthly, 00:00 for
    daily and the top of the hour for hourly. So ``sel(time="2020-01-01")``
    selects January 2020 in every monthly inventory.

    Each parameter but ``data`` is also an attribute of the same name.

    Parameters
    ----------
    data : str | Path | xr.Dataset
        The inventory data. If a string or Path, the path to the data. If an xr.Dataset, the data itself.
        Each variable should be a different emissions sector, on a time dimension
        and the grid's two axes: ``lat`` and ``lon``, or the grid's own x and y
        names (``x``/``y``, ``longitude``/``latitude``), with 2-D ``lon`` and
        ``lat`` coordinates when the grid is projected (``crs``). A Dataset is
        used as given; the subclasses read and process a product's files.
        EDGAR's NaN, a cell with no emission, is read as 0, so in EDGAR NaN marks
        only the cells outside a :meth:`clip`; EPA and GFEI keep NaN outside
        their country, where there is no data.
    pollutant : str
        The pollutant, as a chemical formula (``'CH4'``). An all-lowercase name
        is upper-cased (``'ch4'``); a mixed-case one is kept (``'NOx'``).
    src_units : str, optional
        The source units of the data, by default None. If given, every variable
        is taken to be in these units. If None, each variable's own ``units``
        attribute is used (and every variable must have one). Variables in
        different units are kept as they are, but the totals
        (:attr:`total_emissions`, :meth:`integrate`) raise a ``ValueError``
        until they are converted to one unit with :meth:`convert_units`.
    time_step : str, optional
        The time step of the data, by default 'annual': ``'annual'``,
        ``'monthly'``, ``'quarterly'``, ``'biweekly'``, ``'daily'`` or
        ``'hourly'``. :attr:`absolute_emissions` multiplies by its length.
    crs : str, optional
        The CRS of the data, by default 'EPSG:4326'.
    version : str, optional
        The version of the inventory, by default None.

    Raises
    ------
    FileNotFoundError
        If ``data`` is a path with no files.
    ValueError
        If ``data`` is neither a path nor a Dataset, a variable has no units, or
        ``time_step`` is not one of the six.

    See Also
    --------
    EDGARv8 : An inventory read from EDGAR's files.
    sum_sectors : The sum of the sectors.

    Examples
    --------
    An inventory of your own: one sector, a flux of 1e-9 kg m-2 s-1 on four
    cells of 0.1 degree, in 2019 and 2020:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import xarray as xr
    >>> from lair.inventories import Inventory
    >>> ds = xr.Dataset(
    ...     {"energy": (("time", "lat", "lon"), np.full((2, 2, 2), 1e-9))},
    ...     coords={
    ...         "time": pd.date_range("2019-01-01", periods=2, freq="YS"),
    ...         "lat": [40.05, 40.15],
    ...         "lon": [-111.95, -111.85],
    ...     },
    ... )
    >>> inv = Inventory(ds, pollutant="CH4", src_units="kg m-2 s-1")
    >>> inv.get_units()
    ('kg', 'm**2', 's')
    >>> (inv.integrate() / 1e3).values.round()  # tonnes; 2020 has a day more
    array([11943., 11976.])
    """

    #: Read a file's NaN as 0 (EDGAR: no sector emits there); EPA and GFEI keep
    #: NaN outside their country, where there is no data
    _nan_is_zero = False

    def __init__(
        self,
        data: str | Path | Dataset,
        pollutant: str,
        src_units: str | None = None,
        time_step: str = "annual",
        crs: str = "EPSG:4326",
        version: str | None = None,
    ) -> None:
        """Initialize the inventory; the class docstring describes the parameters."""
        # Upper-case all-lowercase names ('ch4' -> 'CH4') but keep mixed-case
        # formulas as given: 'NOx'.upper() would no longer be a formula
        self.pollutant: str = (
            pollutant if any(c.isupper() for c in pollutant) else pollutant.upper()
        )
        _check_time_step(time_step, _TIME_STEPS)
        self.time_step: str = time_step
        self.crs = CRS(crs)
        self.version: str | None = version

        self.path: str | None
        if isinstance(data, str | Path):
            self.path = str(data)

            # Open dataset
            files = self.get_files()
            if not files:
                raise FileNotFoundError(
                    f"No {type(self).__name__} files found under {self.path}"
                )
            # Loaders' arithmetic (ensemble means, scale factors, unit
            # factors) must keep the variables' attributes
            with xr.set_options(keep_attrs=True):
                ds = self._open(files)

                # Apply inventory-specific processing
                ds = self._process(ds)
                if self._nan_is_zero:
                    ds = ds.fillna(0)
        elif isinstance(data, Dataset):
            self.path = None
            ds = data
        else:
            raise ValueError("Data must be a path to a file or an xarray Dataset")
        if src_units is None:
            # Each variable keeps the units in its own attributes
            var_units = {var: ds[var].attrs.get("units") for var in ds.data_vars}
            missing = [var for var, u in var_units.items() if u is None]
            if missing:
                raise ValueError(
                    "Units must be provided in the data attributes or as an "
                    f"argument (no units attribute on {missing})"
                )
            if len(set(var_units.values())) == 1:
                src_units = next(iter(var_units.values()))

        # src_units is None only when the variables carry different units
        self.src_units: str | pint.registry.Unit | None = src_units
        ds = self._quantify(ds)

        # Set the rioxarray CRS on the grid's own x/y dimensions. Projected
        # inventories (e.g. Vulcan) are on x/y with 2D lat/lon coords.
        ds = write_rio_crs(ds, self.crs)

        # Store the data with its units in attributes: `data` hands out this very
        # object, so an edit to it stays. `quantify` makes the pint view.
        self._data: Dataset = ds.pint.dequantify(_DEFAULT_PINT_FMT)

    def get_standard_name(self) -> str:
        """
        Get the standard name of the inventory.

        Returns
        -------
        str
            The standard name: ``<time_step>_<pollutant>_emissions``, such as
            ``annual_CH4_emissions``. The loaders give it to each variable as
            its ``standard_name`` attribute.

        See Also
        --------
        Inventory.data : The variables that carry it.
        """
        return f"{self.time_step.lower()}_{self.pollutant}_emissions"

    def get_files(self) -> None | list[Path]:
        """
        Get the inventory files.

        Returns
        -------
        None | list[Path]
            The inventory files: the file ``data`` named, or the ``.nc`` files
            in its folder. None for an inventory made from a Dataset. The
            subclasses choose their own files (see each one's Notes).

        See Also
        --------
        EDGAR.get_files : EDGAR's files, chosen by year.
        """
        if self.path is None:
            return None
        p = Path(self.path)
        if p.is_file():
            return [p]
        else:
            return list(p.glob("*.nc"))

    def _file_root(self) -> Path:
        """Return the inventory path, for subclasses that find their own files."""
        if self.path is None:
            raise ValueError(
                f"This {type(self).__name__} was built from a Dataset and has no files."
            )
        return Path(self.path)

    def get_units(self, pint: bool = False) -> tuple[Any, Any, Any]:
        """
        Get the quantity, area, and time units of the inventory data.

        Parameters
        ----------
        pint : bool, optional
            Whether to return `pint` units, by default False.

        Returns
        -------
        tuple[Any, Any, Any]
            The quantity, area, and time units.

        Raises
        ------
        ValueError
            If the sectors are in different units, which have no single quantity,
            area and time unit, or the units are not a flux per area and time
            (``Mg/yr``, ``kg/m**2``).

        See Also
        --------
        Inventory.convert_units : Converts the data to other units.

        Examples
        --------
        For EDGAR (``kg m-2 s-1``)::

            inv.get_units()  # ('kg', 'm**2', 's')
            inv.get_units(pint=True)  # quantities of 1 kg, 1 m**2 and 1 s
        """
        # The area and time units of the first variable are used for all of them
        data = self.quantify()
        _require_same_units({str(var): data[var].pint.units for var in data.data_vars})
        var = list(data.data_vars)[0]
        data_units = (
            f"{data[var].pint.units: ~C}"  # compact symbols like "kg/km**2/day"
        )

        parts = data_units.split("/")
        if len(parts) != 3:
            raise ValueError(
                "The inventory's units must be a flux per area and time "
                "(such as 'kg m-2 s-1'), which integrate() needs; "
                f"got {data_units.strip()!r}."
            )
        quantity_unit, area_unit, time_unit = parts

        if pint:
            return units(quantity_unit), units(area_unit), units(time_unit)
        else:
            return quantity_unit, area_unit, time_unit

    @property
    @_keep_attrs
    def absolute_emissions(self) -> Dataset:
        """
        The mass emitted in each grid cell in each time step, sector by sector.

        Each sector's flux is multiplied by the area of its grid cell and by the
        length of the time step. The area and time units cancel, so the values
        are in the inventory's own mass (or amount) unit: ``kg`` for a flux in
        ``kg/m**2/s``, ``Mg`` for one in ``Mg/km**2/yr``. With annual data, each
        value is the mass the cell emitted in that year; with monthly data, in
        that month.

        Use it for the mass in one cell, or a sector's total over a region
        (``absolute_emissions.sum(["lat", "lon"])``). For the total of every
        sector over the region, use :meth:`Inventory.integrate`, which is that sum
        added over the sectors. :ref:`The inventory example <inventory-totals>`
        shows the three sums side by side.

        The length of a time step:

        - When the flux is a rate per time step (``a-1`` with annual data,
          ``month-1`` with monthly, ``d-1`` with daily, ``hr-1`` with hourly
          ...), each value is multiplied by exactly one step. This avoids
          pint's Julian year (365.25 d) and month (1/12 of that), so
          1 Mg km-2 a-1 over 1 km2 is exactly 1 Mg in every year.
        - Any other rate (e.g. ``s-1``) is multiplied by the true calendar
          length of each step: 366 days in leap years, the actual days in each
          month. This matches EDGAR, whose leap-year files state
          ``interval: 1 year, 366 days``.

        So the unit of the flux does not matter. :meth:`Inventory.convert_units`
        gives a rate per time step the same calendar length, so converting
        ``kg/m**2/s`` to ``Gg/km**2/yr`` first gives the same masses.

        Returns
        -------
        xr.Dataset
            One variable per sector, on the inventory's grid and time steps, each
            with its mass unit in its ``units`` attribute.

        See Also
        --------
        Inventory.integrate : The total over the grid, every sector added.
        Inventory.total_emissions : The flux in each cell, every sector added.
        """
        # Extract current unit information
        _, area_unit, time_unit = self.get_units(pint=False)

        # Multiply by the gridcell area to get mass|substance per time per time step
        data = self.quantify()
        absolute = data * (self.gridcell_area * units("km**2")).pint.to(area_unit)

        # A rate per time step covers exactly one step: cancel the time unit
        step_unit = _STEP_UNITS.get(self.time_step)
        if step_unit is not None and units.Unit(time_unit) == units.Unit(step_unit):
            absolute = absolute * units(time_unit)
        else:
            seconds_per_step = _seconds_per_step(data, self.time_step)
            # Multiply by the time in the time step to get mass|substance per gridcell
            absolute = absolute * (seconds_per_step * units("s")).pint.to(time_unit)

        absolute.attrs = {
            "long_name": "Absolute Emissions",
            "standard_name": f"{self.time_step.lower()}_emissions_per_gridcell",
        }
        return absolute.pint.dequantify(_DEFAULT_PINT_FMT)

    @property
    def total_emissions(self) -> DataArray:
        """
        The flux in each grid cell, summed over the sectors.

        This is not a total over a region. It is still a flux per area and time,
        in the inventory's units (``kg/m**2/s`` for EDGAR), one value per cell
        and time step. Use it for a map or for the flux at a place. Adding it up
        over the cells gives no mass, since the cells differ in area: the mass
        emitted over the region is :meth:`Inventory.integrate`.

        Every sector in the product is summed, so what the total covers depends on the
        product (see the inventory's docstring). To leave sectors out, use
        ``sum_sectors(inventory.data, exclude=[...])``. A cell where every sector
        is NaN, as outside a ``clip(geom=)``, is NaN, not 0.

        Returns
        -------
        xr.DataArray
            The summed flux, on the inventory's grid and time steps, with its
            flux unit in its ``units`` attribute.

        See Also
        --------
        Inventory.integrate : The total over the grid, as a mass per time step.
        Inventory.absolute_emissions : The mass in each cell, by sector.
        """
        return sum_sectors(self.data)

    @property
    def collapsed(self) -> DataArray:
        """
        Collapse the inventory data to a single variable.

        Returns
        -------
        xr.DataArray
            The collapsed data: the sectors stacked along a new ``sector``
            dimension, named ``emissions``, in the data's units (not summed).

        See Also
        --------
        Inventory.total_emissions : The sectors summed.
        """
        return (
            self.quantify()
            .to_dataarray(dim="sector", name="emissions")
            .pint.dequantify(_DEFAULT_PINT_FMT)
        )

    @property
    def data(self) -> Dataset:
        """
        The inventory data.

        The inventory's own dataset, not a copy: an edit to it
        (``inv.data["energy"] = inv.data["energy"] * 2``, or to an attribute)
        stays, and :meth:`quantify`, :attr:`absolute_emissions`,
        :meth:`integrate` and the others read it. A variable keeps its units in
        its ``units`` attribute, which they read: change a variable's values and
        its ``units`` together.

        Setting it replaces the dataset: it takes one whose variables have a
        ``units`` attribute.

        Returns
        -------
        xr.Dataset
            The inventory data, one variable per sector, each with its units in
            its ``units`` attribute (``kg/m**2/s``).

        See Also
        --------
        Inventory.quantify : The same data with pint units.
        Inventory.total_emissions : The sectors summed.
        """
        return self._data

    @data.setter
    def data(self, data: Dataset) -> None:
        # Check the units attributes and write them in one form
        self._data = _quantify_data_only(data).pint.dequantify(_DEFAULT_PINT_FMT)

    def quantify(self) -> Dataset:
        """
        Quantify the data using `pint` units for each variable.

        Returns
        -------
        xr.Dataset
            The data with pint units on the variables and plain coordinates,
            made from :attr:`data` at each call: an edit to it does not reach
            the inventory, edit :attr:`data`.

        See Also
        --------
        Inventory.data : The same data, with the units in attributes.
        """
        return _quantify_data_only(self._data)

    def convert_units(self, dst_units: str, inplace: bool = False) -> Self:
        """
        Convert the units of the data to the desired output units.

        A flux per time step, per year on annual data or per month on monthly
        data (``time_step``), is a flux over the calendar length of that step:
        366 days in a leap year, 365 in any other, and the days of each month.
        pint alone, as in the plain-array :func:`convert_units`, would use its
        year of 365.25 days and a twelfth of it for a month. So the totals,
        :attr:`absolute_emissions` and :meth:`integrate`, are the same in any
        unit. Any other unit (per second, per day on annual data) converts as
        pint converts it. An amount (mol) and a mass (kg) convert through the
        molecular weight of the inventory's pollutant.

        Parameters
        ----------
        dst_units : Any
            The destination units.
        inplace : bool, optional
            Whether to modify the data in place, by default False.

        Returns
        -------
        Inventory
            The inventory with converted units. If `inplace=True` returns `self`,
            otherwise returns a new Inventory copy.

        See Also
        --------
        convert_units : The same for a plain array or dataset, with pint's year.

        Examples
        --------
        A flux of 1 kg m-2 s-1 in 2019 and 2020, per year:

        >>> import numpy as np
        >>> import pandas as pd
        >>> import xarray as xr
        >>> from lair.inventories import Inventory
        >>> ds = xr.Dataset(
        ...     {"energy": (("time", "lat", "lon"), np.ones((2, 1, 1)))},
        ...     coords={
        ...         "time": pd.date_range("2019-01-01", periods=2, freq="YS"),
        ...         "lat": [40.05],
        ...         "lon": [-111.95],
        ...     },
        ... )
        >>> inv = Inventory(ds, pollutant="CH4", src_units="kg m-2 s-1")
        >>> per_year = inv.convert_units("kg m-2 yr-1")
        >>> per_year.data["energy"].values.ravel() / 86400  # days in each year
        array([365., 366.])
        """
        data = _convert_units_by_step(
            self.quantify(), self.pollutant, dst_units, self.time_step
        ).pint.dequantify(_DEFAULT_PINT_FMT)
        if inplace:
            self._data = data
            self.src_units = dst_units
            return self
        else:
            new = copy.copy(self)
            new._data = data
            new.src_units = dst_units
            return new

    @_keep_attrs
    def integrate(self) -> DataArray:
        """
        Return the total mass emitted over the whole grid in each time step.

        This is the regional total: :attr:`Inventory.absolute_emissions` (each
        cell's flux times its area and the length of the time step) summed over
        the cells and over the sectors, so ``clip()`` the inventory to the region
        first. The result is in the inventory's own mass (or amount) unit,
        ``kg`` for a flux in ``kg/m**2/s``, and each value is the mass emitted
        in one time step: kilograms per year with annual data, per month with
        monthly data.

        Unlike :attr:`Inventory.total_emissions`, which sums only the sectors
        and is still a flux per area, this is a mass. :ref:`The inventory example
        <inventory-totals>` shows both, with a check by hand.

        Returns
        -------
        xr.DataArray
            The total, along ``time`` only, with the mass unit in its ``units``
            attribute. It is lazy for an inventory read from files:
            ``compute()`` reads them.

        See Also
        --------
        Inventory.absolute_emissions : The mass in each cell, by sector.
        Inventory.total_emissions : The flux in each cell, every sector added.

        Raises
        ------
        ValueError
            If the units are not a flux per area and time (``Mg/yr``, a mass
            per cell, has no area to multiply by the cell's area).
        """
        x_dim, y_dim = self.data.rio.x_dim, self.data.rio.y_dim
        cells = self.absolute_emissions.sum([x_dim, y_dim])
        # Summed over the cells, the per-gridcell names no longer describe it
        cells.attrs = {}
        return sum_sectors(cells)

    def copy(self) -> Self:
        """
        Create a copy of the inventory.

        Returns
        -------
        Inventory
            The copied inventory: a deep copy, data included.

        See Also
        --------
        Inventory.clip : Returns a changed copy unless ``inplace=True``.

        Notes
        -----
        ``clip``, ``regrid``, ``resample`` and ``reproject`` do not call this:
        they make a shallow copy and give it new data, so the data is not copied
        twice.
        """
        return copy.deepcopy(self)

    @property
    def gridcell_area(self) -> DataArray:
        """
        Calculate the grid cell area in km^2.

        Returns
        -------
        xr.DataArray
            The grid cell area, on the WGS84 ellipsoid for a lat-lon grid.

        See Also
        --------
        lair.geo.gridcell_area : How each cell's area is computed.

        Examples
        --------
        Two rows of 0.1 degree cells near Salt Lake City:

        >>> import numpy as np
        >>> import xarray as xr
        >>> from lair.inventories import Inventory
        >>> ds = xr.Dataset(
        ...     {"energy": (("lat", "lon"), np.ones((2, 2)))},
        ...     coords={"lat": [40.65, 40.75], "lon": [-111.95, -111.85]},
        ... )
        >>> inv = Inventory(ds, pollutant="CH4", src_units="kg m-2 s-1")
        >>> inv.gridcell_area.values.round(3)
        array([[93.922, 93.922],
               [93.783, 93.783]])
        """
        return geo.gridcell_area(self.data)

    def clip(
        self,
        bbox: tuple[float, float, float, float] | None = None,
        geom: Polygon | None = None,
        crs: Any = "EPSG:4326",
        inplace: bool = False,
        **kwargs: Any,
    ) -> Self:
        """
        Clip the data to the given bounds.

        .. note::
            A cell is kept when its center is inside the bounds or on them; a
            ``bbox`` keeps the same cells as ``geom=shapely.box(*bbox)``. Cells
            in the window kept but outside the bounds are NaN; see
            :func:`lair.geo.clip`.

        Parameters
        ----------
        bbox : tuple[minx, miny, maxx, maxy]
            The bounding box to clip the data to.
        geom : shapely.Polygon
            The geometry to clip the data to.
        crs : Any, optional
            The CRS of the bounds. Default is 'EPSG:4326' (longitude and
            latitude), whatever the data's CRS; pass ``self.crs`` for bounds in
            the data's own units.
        inplace : bool, optional
            Whether to modify the data in place. Default is False (returns a
            new copy with the clipped data).
        kwargs : Any
            None are taken; ``extent=`` raises a ``TypeError`` that names
            :func:`lair.geo.extent2bbox` (see :func:`lair.geo.clip`).

        Returns
        -------
        Inventory
            The clipped inventory.

        See Also
        --------
        lair.geo.clip : The same for xarray data.
        """
        data = geo.clip(
            self.data, bbox=bbox, geom=geom, crs=CRS(crs).to_rasterio(), **kwargs
        )
        if inplace:
            self.data = data
            return self
        else:
            new = copy.copy(self)
            new.data = data
            return new

    def regrid(
        self,
        out_grid: Dataset,
        method: _Regrid_Methods = "conservative",
        inplace: bool = False,
    ) -> Self:
        """
        Regrid the data to a new grid. Uses `xesmf` for regridding.

        A cell with NaN counts as no emissions (0), so an inventory clipped to
        a polygon (``clip(geom=)``) keeps its total.

        .. note::
            ``out_grid`` must be a lat-lon grid. The data may be on a lat-lon
            grid or on a projected one with 2-D ``lon`` and ``lat`` coordinates
            (Vulcan's).
            Possibly could use `xesmf.frontend.BaseRegridder` to regrid to a generic grid.

        .. warning::
            `xarray.Dataset.cf.add_bounds` is known to have issues, including near the 180th meridian.
            Care should be taken when using this method, especially with global datasets.

        Parameters
        ----------
        out_grid : xr.Dataset
            The grid to regrid to, with lat-lon coordinates (see
            :func:`lair.geo.generate_regular_grid`).
        method : {'conservative', 'conservative_normed'}, optional
            The regridding method, by default 'conservative'. An interpolating
            method (:func:`lair.geo.regrid` takes them) does not keep the total
            of a flux.
        inplace : bool, optional
            Whether to modify the data in place, by default False.

        Returns
        -------
        Inventory
            The regridded inventory, on EPSG:4326 lat/lon. If `inplace=True`
            returns `self`, otherwise returns a new Inventory copy.

        See Also
        --------
        Inventory.resample : To a new resolution over the same area.
        lair.geo.regrid : The same for any field, bilinear by default.

        Notes
        -----
        :doc:`The inventory example </examples/inventory>` checks that a
        conservative regrid keeps the total.

        On a projected grid (Vulcan's) the total is the flux times each cell's
        projected area, ``dx * dy``, which is smaller or larger than the ground
        under the cell. The flux is multiplied by the projection's areal scale
        first, so the lat/lon grid holds the same total; its flux per square
        kilometer of ground is that much different from the native one (about
        1% near Salt Lake City, 5% at 25 N).
        """
        data = geo.regrid(self._prepared_data(), out_grid=out_grid, method=method)
        return self._with_latlon_data(data, inplace)

    def resample(
        self,
        resolution: float | tuple[float, float],
        method: _Regrid_Methods = "conservative",
        inplace: bool = False,
    ) -> Self:
        """
        Resample the data to a new resolution.

        A cell with NaN counts as no emissions (0), so an inventory clipped to
        a polygon (``clip(geom=)``) keeps its total.

        The new grid covers the whole inventory. When the resolution does not
        divide its width, the last row or column reaches past the edge and holds
        only what was inside, so the total is kept (see :func:`lair.geo.resample`).
        This holds for ``"conservative"``, the default.

        Parameters
        ----------
        resolution : float | tuple[x_res, y_res]
            The new resolution in degrees. If a single value is provided, the resolution
            is assumed to be the same in both dimensions.
        method : str, optional
            The regridding method, by default 'conservative'.
        inplace : bool, optional
            Whether to modify the data in place, by default False.

        Returns
        -------
        Inventory
            The resampled inventory, on EPSG:4326 lat/lon. If `inplace=True`
            returns `self`, otherwise returns a new Inventory copy.

        See Also
        --------
        Inventory.regrid : To a grid you give; its Notes say what happens to the
            total on a projected grid, as in ``reproject``.
        lair.geo.resample : The same for any field, bilinear by default.

        Examples
        --------
        From EDGAR's 0.1 degree to 0.01 degree, as :doc:`the inventory example
        </examples/inventory>` does, keeping the total::

            fine = inv.resample(0.01)
        """
        data = geo.resample(self._prepared_data(), resolution=resolution, method=method)
        return self._with_latlon_data(data, inplace)

    def reproject(
        self,
        resolution: float | tuple[float, float],
        method: _Regrid_Methods = "conservative",
        inplace: bool = False,
    ) -> Self:
        """
        Reproject the data to a lat lon rectilinear grid.

        A cell with NaN counts as no emissions (0), so an inventory clipped to
        a polygon (``clip(geom=)``) keeps its total.

        Parameters
        ----------
        resolution : float | tuple[x_res, y_res]
            The new resolution in degrees. If a single value is provided, the resolution
            is assumed to be the same in both dimensions.
        method : str, optional
            The regridding method, by default 'conservative'.
        inplace : bool, optional
            Whether to modify the data in place, by default False.

        Returns
        -------
        Inventory
            The reprojected inventory, on EPSG:4326 lat/lon. If `inplace=True`
            returns `self`, otherwise returns a new Inventory copy.

        Raises
        ------
        ValueError
            If the data is already on a geographic (lat/lon) CRS.

        See Also
        --------
        Inventory.regrid : Its Notes say what happens to the total on a projected
            grid.
        Vulcan.reproject : The one inventory not on lat/lon (it is on a Lambert
            conformal grid).
        """
        # Any geographic CRS (EPSG:4326, OGC:CRS84, NAD83, ...) is already lat/lon
        if self.crs.to_pyproj().is_geographic:
            raise ValueError("Data is already in lat lon")

        data = geo.resample(self._prepared_data(), resolution=resolution, method=method)
        return self._with_latlon_data(data, inplace)

    def _prepared_data(self) -> Dataset:
        """
        Return the data ready for a regrid to lat/lon, leaving ``self`` as it is.

        A NaN cell has no emissions here, as after ``clip(geom=)``; xesmf's
        conservative regrid would turn every target cell touching one into NaN
        and lose its emissions (#243).

        On a projected grid a cell is ``dx * dy`` (:func:`lair.geo.gridcell_area`),
        but xesmf weighs the flux by true area. Multiplying the flux by the
        projection's areal scale (map area over true area) makes it per true
        area, so ``integrate()`` gives the same mass before and after.
        """
        with xr.set_options(keep_attrs=True):
            data = self.data.fillna(0)
            if not self.crs.to_pyproj().is_geographic:
                geo._lonlat_names(data)  # a clear error if lon/lat are not 2-D
                factors = pyproj.Proj(self.crs.to_pyproj()).get_factors(
                    data.lon.values, data.lat.values
                )
                data = data * xr.DataArray(factors.areal_scale, dims=data.lat.dims)
        return data

    def _with_latlon_data(self, data: Dataset, inplace: bool) -> Self:
        """Give this inventory (or a copy) the regridded data, on EPSG:4326."""
        grid = self if inplace else copy.copy(self)
        grid.crs = CRS("EPSG:4326")
        grid.data = write_rio_crs(data, grid.crs)
        return grid

    @_keep_attrs
    def plot(
        self,
        ax: plt.Axes | None = None,
        time: str | int = "mean",
        sector: str | None = None,
        **kwargs,
    ) -> plt.Axes:
        """
        Plot the inventory data.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to plot on.
        time : str | int, optional
            The time step to plot, by default 'mean'. If 'mean', the mean of every
            time step is plotted, which reads all of them: for the 53 years of EDGAR
            v8 CH4 that takes about a minute. Otherwise pass a string selector or
            integer index, such as ``"2022-01-01"`` or ``-1`` (the last), to read one
            step.
        sector : str, optional
            The sector to plot, by default None. If None, the total emissions are plotted.
        kwargs : dict
            Additional keyword arguments to pass to `xarray`'s plot method.

        Returns
        -------
        matplotlib.axes.Axes
            The axes with the plot.

        Notes
        -----
        Without ``ax`` the plot gets a new cartopy ``GeoAxes`` in PlateCarree. Only
        the field is drawn, with no state lines, coastlines or tick labels.
        :ref:`The maps example <maps-plot>` times the default time step and adds
        them.

        See Also
        --------
        lair.geo.plot_grid : Draws a grid's cell edges on a map.

        Examples
        --------
        The last year, one sector::

            ax = inv.plot(time=-1, sector="Solid_waste_landfills")
        """
        if ax is None:
            fig, ax = plt.subplots(subplot_kw={"projection": PC})

        data = self.data[sector] if sector is not None else self.total_emissions

        if time == "mean":
            data = data.mean("time")
        elif isinstance(time, int):
            data = data.isel(time=time)
        else:
            data = data.sel(time=time)

        x, y = _lonlat_names(data)  # its names for longitude and latitude
        data.plot(ax=ax, x=x, y=y, transform=PC, **kwargs)

        return ax

    def _open(self, files: list[Path]) -> Dataset:
        # Open the dataset, preprocessing if necessary
        return _open_mfdataset(files, preprocess=getattr(self, "_preprocess", None))

    def _process(self, data) -> Dataset:
        # In the base case, we just return the data
        # This method can be overridden in the subclasses to process the data
        # Resulting ds hould have coords of time, lat, lon and all variables should be emissions
        return data

    def _quantify(self, data: Dataset) -> Dataset:
        # Quantify the entire dataset at once to keep coord indexes consistent.
        # Without src_units, pint-xarray reads each variable's units attribute.
        units_map = None
        if self.src_units is not None:
            units_map = {var: self.src_units for var in data.data_vars}
        return _quantify_data_only(data, units_map)


class MultiModelInventory(Inventory):
    """
    Base class for inventories that are multi-model.

    The files hold an ensemble along a ``model`` dimension. The inventory keeps
    one member, or the mean or median of them, and the whole ensemble in
    ``multimodel_data``.

    Parameters
    ----------
    data : str | Path | xr.Dataset
        As for :class:`Inventory`, with a ``model`` dimension.
    pollutant : str
        As for :class:`Inventory`.
    src_units : str, optional
        As for :class:`Inventory`.
    time_step : str, optional
        As for :class:`Inventory`.
    crs : str, optional
        As for :class:`Inventory`.
    version : str, optional
        As for :class:`Inventory`.
    model : int | str, optional
        The model to select from the multimodel data, by default None.
        Either a value of the ``model`` coordinate (a numeric string is cast
        to match an integer coordinate), ``'mean'`` or ``'median'`` for the
        ensemble mean or median. If None, the mean of all models is used.

    Attributes
    ----------
    multimodel_data : xr.Dataset
        The whole ensemble, along ``model``, as it was read: on the file's grid
        and in its units. :meth:`clip`, :meth:`convert_units` and the regrids
        change :attr:`data` and leave it alone, so a spread taken from it covers
        the whole grid. To take it over a region, write the CRS to it and clip it:
        ``geo.clip(geo.write_rio_crs(inv.multimodel_data, inv.crs), bbox=bbox)``
        (:func:`lair.geo.clip`, :func:`lair.geo.write_rio_crs`).

    See Also
    --------
    WetCHARTs : The multi-model inventory lair reads.
    """

    multimodel_data: Dataset

    def __init__(
        self,
        data: str | Path | Dataset,
        pollutant: str,
        src_units: str | None = None,
        time_step: str = "annual",
        crs: str = "EPSG:4326",
        version: str | None = None,
        model: int | str | None = None,
    ) -> None:
        """Initialize the inventory; the class docstring describes the parameters."""
        self.model = "mean" if model is None else model
        if isinstance(data, Dataset):
            # A Dataset skips _process (it is taken as already processed), but
            # the model is still selected here
            if "model" not in data.dims:
                raise ValueError(
                    "A Dataset for a multi-model inventory needs a 'model' "
                    f"dimension (it has {list(data.dims)})"
                )
            with xr.set_options(keep_attrs=True):
                data = self._select_model(data)
        super().__init__(
            data,
            pollutant,
            src_units=src_units,
            time_step=time_step,
            crs=crs,
            version=version,
        )

    def _process(self, data: Dataset) -> Dataset:
        return self._select_model(data)

    def _select_model(self, data: Dataset) -> Dataset:
        # Keep the whole ensemble, and return the model, mean or median asked for
        self.multimodel_data = data

        if self.model == "mean":
            return data.mean(dim="model")
        elif self.model == "median":
            return data.median(dim="model")
        model = self.model
        if np.issubdtype(data["model"].dtype, np.integer):
            model = int(model)  # e.g. WetCHARTs codes: '1913' -> 1913
        return data.sel(model=model)


#: The year an EDGAR file covers: four digits between underscores in its name
#: (``v8.0_FT2022_GHG_CH4_2020_AGS_flx.nc``). The release tag (``FT2022``) has
#: letters before its digits, so it does not match.
_EDGAR_YEAR = re.compile(r"_(\d{4})_")


#: The end of an EDGAR v7 file's name: ``_<year>_<sector>.0.1x0.1.nc``
#: (``v7.0_FT2021_CH4_2020_ENF.0.1x0.1.nc``).
_EDGARV7_FILE = re.compile(r"_(\d{4})_([\w_]+)\.0\.1x0\.1\.nc$")


def _year_spans(years: Sequence[int]) -> str:
    """
    Write sorted ``years`` as spans: ``[1970, 1971, 1972, 2020]`` is ``'1970 to 1972, 2020'``.
    """
    spans = []
    # Years in a row share the difference between their value and their position
    for _, group in itertools.groupby(
        enumerate(years), key=lambda pair: pair[1] - pair[0]
    ):
        run = [year for _, year in group]
        first, last = run[0], run[-1]
        spans.append(str(first) if first == last else f"{first} to {last}")
    return ", ".join(spans)


class EDGAR(Inventory):
    """
    EDGAR - Emissions Database for Global Atmospheric Research

    https://edgar.jrc.ec.europa.eu/

    EDGAR is a multipurpose, independent, global database of anthropogenic
    emissions of greenhouse gases and air pollution on Earth. EDGAR provides
    independent emission estimates compared to what reported by European Member
    States or by Parties under the United Nations Framework Convention on Climate
    Change (UNFCCC), using international statistics and a consistent IPCC methodology.

    EDGAR provides both emissions as national totals and gridmaps at 0.1 x 0.1 degree
    resolution at global level, with yearly, monthly and up to hourly data.

    Fluxes are annual or monthly means in kg m-2 s-1, so totals depend on the
    year length. lair uses the true calendar (366 days in leap years), which is
    also EDGAR's: v7 files state ``cell_method = "time: mean (interval: 1 year,
    366 days)"`` in leap years (365 otherwise) and v8's ``global_total``
    attributes match a 366-day integration (CH4 2020: 375.98 Mt).

    Notes
    -----
    Every file holds one year (a monthly file: the twelve months of one year), and
    the year is in the file's name. ``start`` and ``end``, the first and last year
    to read (both included), make lair choose the files of those years by name and
    open only them. The data then holds whole years, a monthly year with all its
    twelve months. A year in the range that has no files is logged as a warning
    and is not in the data; if no file is for the years asked, the class raises
    ``FileNotFoundError``, naming the years the archive has. With neither, every
    year is read.

    Parameters
    ----------
    data : str | Path
        The folder of one version and pollutant, which :class:`EDGARv7` and
        :class:`EDGARv8` build from their own arguments.
    pollutant : str
        As for :class:`Inventory`.
    src_units : str
        ``'kg m-2 s-1'``, EDGAR's units.
    time_step : str
        ``'annual'``, or ``'monthly'`` for EDGAR v8's monthly files.
    crs : str
        ``'EPSG:4326'``.
    version : str
        ``'v7'`` or ``'v8'``.

    See Also
    --------
    EDGARv8 : The version to use.
    EDGARv7 : The version before it.
    """

    src_units: str = "kg m-2 s-1"
    _nan_is_zero = True

    #: The first and last year to read, set by the subclasses: None reads from
    #: the first year, or to the last, that the archive has
    _start: int | None = None
    _end: int | None = None

    sectors = {
        "AGS": {
            "description": "Agricultural soils",
            "IPCC_1996_code": "4C+4D1+4D2+4D4",
            "IPCC_2006_code": "3C2+3C3+3C4+3C7",
        },
        "AWB": {
            "description": "Agricultural waste burning",
            "IPCC_1996_code": "4F",
            "IPCC_2006_code": "3C1b",
        },
        "CHE": {
            "description": "Chemical processes",
            "IPCC_1996_code": "2B",
            "IPCC_2006_code": "2B",
        },
        "ENE": {
            "description": "Power industry",
            "IPCC_1996_code": "1A1a",
            "IPCC_2006_code": "1A1a",
        },
        "ENF": {
            "description": "Enteric fermentation",
            "IPCC_1996_code": "4A",
            "IPCC_2006_code": "3A1",
        },
        "FFF": {
            "description": "Fossil Fuel Fires",
            "IPCC_1996_code": "7A",
            "IPCC_2006_code": "5B",
        },
        "IDE": {
            "description": "Indirect emissions from NOx and NH3",
            "IPCC_1996_code": "7B+7C",
            "IPCC_2006_code": "5A",
        },
        "IND": {
            "description": "Combustion for manufacturing",
            "IPCC_1996_code": "1A2",
            "IPCC_2006_code": "1A2",
        },
        "IRO": {
            "description": "Iron and steel production",
            "IPCC_1996_code": "2C1a+2C1c+2C1d+2C1e+2C1f+2C2",
            "IPCC_2006_code": "2C1+2C2",
        },
        "MNM": {
            "description": "Manure management",
            "IPCC_1996_code": "4B",
            "IPCC_2006_code": "3A2",
        },
        "N2O": {
            "description": "Indirect N2O emissions from agriculture",
            "IPCC_1996_code": "4D3",
            "IPCC_2006_code": "3C5+3C6",
        },
        "PRO": {
            "description": "Fuel exploitation",
            "IPCC_1996_code": "1B1a+1B2a1+1B2a2+1B2a3+1B2a4+1B2c",
            "IPCC_2006_code": "1B1a+1B2aiii2+1B2aiii3+1B2bi+1B2bii",
        },
        "PRO_COAL": {
            "description": "Fuel exploitation COAL",
            "IPCC_1996_code": "1B1a",
            "IPCC_2006_code": "1B1a",
        },
        "PRO_FFF": {
            "description": "Fuel exploitation (including fossil fuel fires)",
            "IPCC_1996_code": "1B1a+1B2a1+1B2a2+1B2a3+1B2a4+1B2c+7A",
            "IPCC_2006_code": "1B1a+1B2aiii2+1B2aiii3+1B2bi+1B2bii+5B",
        },
        "PRO_GAS": {
            "description": "Fuel exploitation GAS",
            "IPCC_1996_code": "1B2c",
            "IPCC_2006_code": "1B2bi+1B2bii",
        },
        "PRO_OIL": {
            "description": "Fuel exploitation OIL",
            "IPCC_1996_code": "1B2a1+1B2a2+1B2a3+1B2a4",
            "IPCC_2006_code": "1B2aiii2+1B2aiii3",
        },
        "PRU_SOL": {
            "description": "Solvents and products use",
            "IPCC_1996_code": "3",
            "IPCC_2006_code": "2D3+2E+2F+2G",
        },
        "RCO": {
            "description": "Energy for buildings",
            "IPCC_1996_code": "1A4",
            "IPCC_2006_code": "1A4+1A5",
        },
        "REF_TRF": {
            "description": "Oil refineries and Transformation industry",
            "IPCC_1996_code": "1A1b+1A1c+1A5b1+1B1b+1B2a5+1B2a6+1B2b5+2C1b",
            "IPCC_2006_code": "1A1b+1A1ci+1A1cii+1A5biii+1B1b+1B2aiii6+1B2biii3+1B1c",
        },
        "SWD_INC": {
            "description": "Solid waste incineration",
            "IPCC_1996_code": "6C+6Dhaz",
            "IPCC_2006_code": "4C",
        },
        "SWD_LDF": {
            "description": "Solid waste landfills",
            "IPCC_1996_code": "6A+6Dcom",
            "IPCC_2006_code": "4A+4B",
        },
        "TNR_Aviation_CDS": {
            "description": "Aviation climbing&descent",
            "IPCC_1996_code": "1A3a_CDS",
            "IPCC_2006_code": "1A3a_CDS",
        },
        "TNR_Aviation_CRS": {
            "description": "Aviation cruise",
            "IPCC_1996_code": "1A3a_CRS",
            "IPCC_2006_code": "1A3a_CRS",
        },
        "TNR_Aviation_LTO": {
            "description": "Aviation landing&takeoff",
            "IPCC_1996_code": "1A3a_LTO",
            "IPCC_2006_code": "1A3a_LTO",
        },
        "TNR_Aviation_SPS": {
            "description": "Aviation supersonic",
            "IPCC_1996_code": "1A3a_SPS",
            "IPCC_2006_code": "1A3a_SPS",
        },
        "TNR_Other": {
            "description": "Railways, pipelines, off-road transport",
            "IPCC_1996_code": "1A3c+1A3e",
            "IPCC_2006_code": "1A3c+1A3e",
        },
        "TNR_Ship": {
            "description": "Shipping",
            "IPCC_1996_code": "1A3d+1C2",
            "IPCC_2006_code": "1A3d",
        },
        "TRO": {
            "description": "Road transportation",
            "IPCC_1996_code": "1A3b",
            "IPCC_2006_code": "1A3b",
        },
        "TRO_noRES": {
            "description": "Road transportation no resuspension",
            "IPCC_1996_code": "1A3b_noRES",
            "IPCC_2006_code": "1A3b_noRES",
        },
        "WWT": {
            "description": "Waste water handling",
            "IPCC_1996_code": "6B",
            "IPCC_2006_code": "4D",
        },
    }

    # The pattern a data file's name must match; None accepts every name. A file
    # that does not match is left out (get_files) rather than opened.
    _file_name: re.Pattern[str] | None = None

    def _set_years(self, start: int | None, end: int | None) -> None:
        # Called by the subclasses before Inventory.__init__ reads the files
        for name, year in (("start", start), ("end", end)):
            if year is not None and not isinstance(year, int | np.integer):
                raise TypeError(
                    f"{name} is a year, an integer such as 2015, not {year!r}"
                )
        self._start, self._end = start, end

    def get_files(self) -> list[Path]:
        """
        Recursively get the inventory files for each sector.

        If the inventory was made with ``start`` or ``end``, only the files of
        those years are returned, chosen by the year in each file's name: no
        file is opened. A file whose name is not one the version writes
        (:class:`EDGARv7` checks this) is left out with a warning that names it.

        Returns
        -------
        list[Path]
            The inventory files.

        Raises
        ------
        FileNotFoundError
            If there are files, but none for the years asked.

        See Also
        --------
        Inventory.get_files : The files of an inventory that is not EDGAR.
        """
        root = self._file_root()
        files = [f for f in root.rglob("*.nc") if "TOTALS" not in f.stem]
        if self._file_name is not None:
            stray = [f for f in files if not self._file_name.search(f.name)]
            if stray:
                logger.warning(
                    "%s leaves out %d file(s) under %s whose name does not match "
                    "%r: %s",
                    type(self).__name__,
                    len(stray),
                    self.path,
                    self._file_name.pattern,
                    ", ".join(sorted(str(f.relative_to(root)) for f in stray)),
                )
                files = [f for f in files if f not in stray]
        if not files or (self._start is None and self._end is None):
            return files  # nothing to choose from (Inventory.__init__ raises) or all

        year_of = {
            f: int(m.group(1)) for f in files if (m := _EDGAR_YEAR.search(f.name))
        }
        chosen = [
            f
            for f, year in year_of.items()
            if (self._start is None or year >= self._start)
            and (self._end is None or year <= self._end)
        ]
        name = type(self).__name__
        if not chosen:
            has = _year_spans(sorted(set(year_of.values()))) or "none"
            raise FileNotFoundError(
                f"No {name} files for start={self._start}, end={self._end} under "
                f"{self.path} (years with files: {has})"
            )
        found = {year_of[f] for f in chosen}
        wanted = range(
            self._start if self._start is not None else min(found),
            (self._end if self._end is not None else max(found)) + 1,
        )
        missing = [year for year in wanted if year not in found]
        if missing:
            logger.warning(
                "%s has no files for %s under %s",
                name,
                _year_spans(missing),
                self.path,
            )
        return chosen

    def get_sector_name(self, sector: str) -> str:
        """
        Generate a formatted name from the sector description.

        Parameters
        ----------
        sector : str
            The key of the sector in the sectors dictionary.

        Returns
        -------
        str
            The formatted name. Sectors missing from ``sectors`` keep their code.

        See Also
        --------
        EDGARv7 : Names its variables with it.

        Examples
        --------
        The variable that EDGAR v7's ``ENF`` files become, for an ``EDGARv7``
        ``inv``::

            inv.get_sector_name("ENF")  # 'Enteric_fermentation'
        """
        if sector not in self.sectors:
            return sector
        # Retrieve the description from the sectors dictionary
        description = self.sectors[sector]["description"]
        # Substitute unwanted characters in the 'description' key to create 'name'
        name = re.sub(r"[\s\(\&\-]", "_", description).replace(")", "").replace(",", "")
        return name


class EDGARv7(EDGAR):
    """
    EDGAR v7 - Global Greenhouse Gas Emissions

    https://edgar.jrc.ec.europa.eu/dataset_ghg70

    EDGAR (Emissions Database for Global Atmospheric Research) Community
    GHG Database (a collaboration between the European Commission, Joint
    Research Centre (JRC), the International Energy Agency (IEA), and
    comprising IEA-EDGAR CO2, EDGAR CH4, EDGAR N2O, EDGAR F-GASES version 7.0,
    (2022) European Commission, JRC (Datasets).

    Parameters
    ----------
    pollutant : str
        The pollutant, as the name of its folder (``'CH4'``).
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.
    start : int, optional
        The first year to read, by default the first year the archive has.
    end : int, optional
        The last year to read (included), by default the last year the archive
        has. Only the files of the years from ``start`` to ``end`` are opened,
        as :class:`EDGAR` says.

    Raises
    ------
    FileNotFoundError
        If there are no files for the years from ``start`` to ``end``.
    TypeError
        If ``start`` or ``end`` is not an integer year.

    Notes
    -----
    The folder is the pollutant's name as typed (``'CH4'``), below the
    inventory root (``inventory_dir``, default ``$LAIR_INVENTORY_DIR``), with
    one folder per sector. lair takes the year from each file name and does not
    read the ``TOTALS`` folder::

        EDGAR/v7/CH4/
          AGS/v7.0_FT2021_CH4_2021_AGS.0.1x0.1.nc
          AWB/v7.0_FT2021_CH4_2021_AWB.0.1x0.1.nc
          ...

    A ``.nc`` file in the folder whose name does not end with
    ``_<year>_<sector>.0.1x0.1.nc`` (a copy, a partial download) is left out,
    and a warning names it; if no file is left, the class raises
    ``FileNotFoundError``.

    See Also
    --------
    EDGARv8 : The next version, with monthly files too.

    Examples
    --------
    It reads ``$LAIR_INVENTORY_DIR``, so these lines are not run when the docs
    build:

    >>> from lair.inventories import EDGARv7
    >>> inv = EDGARv7("CH4", start=2021)  # doctest: +SKIP
    >>> "Enteric_fermentation" in inv.data  # doctest: +SKIP
    True
    """

    version: str = "v7"
    _file_name = _EDGARV7_FILE

    def __init__(
        self,
        pollutant: str,
        *,
        inventory_dir: str | os.PathLike | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> None:
        """Initialize the EDGAR inventory; the class docstring describes the parameters."""
        self._set_years(start, end)
        self.edgar_dir = os.path.join(
            get_data_dir(INVENTORY_DIR_ENV, inventory_dir), "EDGAR"
        )
        path = os.path.join(self.edgar_dir, self.version, pollutant)
        super().__init__(
            path, pollutant, src_units=self.src_units, version=self.version
        )

    def _preprocess(self, ds: Dataset) -> Dataset:
        # Need to strip year and sector name from filename (get_files leaves
        # out the names that do not match)
        filename = ds.encoding["source"]
        match = _EDGARV7_FILE.search(filename)
        if match is None:
            raise ValueError(f"Not an EDGAR v7 file name: {filename}")
        # The year, and the text between the year and .0.1x0.1.nc
        year = match.group(1)
        sector_code = match.group(2)

        var = self.get_sector_name(sector_code)

        ds = ds.rename({f"emi_{self.pollutant.lower()}": var})
        ds[var].attrs["long_name"] = f"{var}_Emissions"
        ds[var].attrs["standard_name"] = self.get_standard_name()

        # Add time coordinate
        ds = ds.expand_dims(time=[dt.datetime(int(year), 1, 1)])
        return ds

    def _process(self, data: Dataset) -> Dataset:
        data = data.assign_coords(lon=wrap_lons(data.lon)).sortby("lon")

        # Round grid to nearest 0.1 degrees
        # - cell coordinates are center-of-cell, so we actually need to round to nearest 0.05
        data = round_latlon(data, 2, 2)
        return data


class EDGARv8(EDGAR):
    """
    EDGAR v8 - Global Greenhouse Gas Emissions

    https://edgar.jrc.ec.europa.eu/dataset_ghg80

    EDGAR (Emissions Database for Global Atmospheric Research) Community
    GHG Database, a collaboration between the European Commission, Joint
    Research Centre (JRC), the International Energy Agency (IEA), and
    comprising IEA-EDGAR CO2, EDGAR CH4, EDGAR N2O, EDGAR F-GASES
    version 8.0, (2023) European Commission, JRC (Datasets).

    Annual data drop EDGAR's combined fuel-exploitation file ``PRO_FFF``
    (CH4 2020: 109.42 Mt) in favor of its COAL/GAS/OIL parts (109.27 Mt). The
    0.15 Mt gap is an inconsistency within EDGAR's own files, not data lair
    fails to read; EDGAR's ``TOTALS`` follow ``PRO_FFF``, so the sum of the
    sectors is 0.15 Mt below them (see GitHub issue #37).

    Parameters
    ----------
    pollutant : str
        The pollutant, as the name of its folder (``'CH4'``).
    time_step : Literal['annual', 'monthly'], optional
        The time step of the data, by default 'annual'.
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.
    start : int, optional
        The first year to read, by default the first year the archive has.
    end : int, optional
        The last year to read (included), by default the last year the archive
        has. Only the files of the years from ``start`` to ``end`` are opened,
        as :class:`EDGAR` says.

    Raises
    ------
    ValueError
        If ``time_step`` is not ``'annual'`` or ``'monthly'``.
    FileNotFoundError
        If there are no files for the years from ``start`` to ``end``.
    TypeError
        If ``start`` or ``end`` is not an integer year.

    Notes
    -----
    The annual files are in ``EDGAR/v8/CH4/``, as :ref:`the inventory example
    <inventory-data>` shows. The monthly files (``time_step="monthly"``) are in
    ``EDGAR/v8/monthly/CH4/``: one file per sector group and year, with the
    groups ``AGRICULTURE``, ``BUILDINGS``, ``FUEL_EXPLOITATION``,
    ``IND_COMBUSTION``, ``IND_PROCESSES``, ``POWER_INDUSTRY``, ``TRANSPORT`` and
    ``WASTE`` each in a folder of its own::

        EDGAR/v8/monthly/CH4/
          AGRICULTURE/v8.0_FT2022_GHG_CH4_2000_AGRICULTURE_flx.nc
          AGRICULTURE/v8.0_FT2022_GHG_CH4_2001_AGRICULTURE_flx.nc
          ...
          WASTE/v8.0_FT2022_GHG_CH4_2022_WASTE_flx.nc

    Without arguments every year is read. ``start`` and ``end`` open only the
    files of those years (both included); :ref:`the inventory example
    <inventory-load>` says how long every year takes.

    See Also
    --------
    EDGARv7 : The version before.
    Inventory.integrate : The total over a region.

    Examples
    --------
    The methane EDGAR v8 puts in the Salt Lake Valley each year, in kg, as
    :doc:`/examples/inventory` computes it. It reads ``$LAIR_INVENTORY_DIR``, so
    these lines are not run when the docs build:

    >>> from lair.inventories import EDGARv8
    >>> inv = EDGARv8("CH4", start=2020, end=2022)  # doctest: +SKIP
    >>> slv = inv.clip(bbox=(-112.3, 40.4, -111.7, 41.0))  # doctest: +SKIP
    >>> slv.integrate().compute()  # doctest: +SKIP
    """

    version: str = "v8"

    def __init__(
        self,
        pollutant: str,
        *,
        time_step: Literal["annual", "monthly"] = "annual",
        inventory_dir: str | os.PathLike | None = None,
        start: int | None = None,
        end: int | None = None,
    ):
        """Initialize the EDGAR inventory; the class docstring describes the parameters."""
        _check_time_step(time_step, ["annual", "monthly"])
        self._set_years(start, end)
        self.edgar_dir = os.path.join(
            get_data_dir(INVENTORY_DIR_ENV, inventory_dir), "EDGAR"
        )
        path = os.path.join(
            self.edgar_dir,
            self.version,
            "" if time_step == "annual" else time_step,
            pollutant,
        )
        super().__init__(
            path,
            pollutant,
            src_units=self.src_units,
            time_step=time_step,
            version=self.version,
        )

    def _preprocess(self, ds: Dataset) -> Dataset:
        # Rename var and add attributes
        old_var = "fluxes"
        var = (
            ds[old_var]
            .attrs["long_name"]
            .replace(" ", "_")
            .replace(",", "")
            .replace("-", "_")
        )
        ds = ds.rename({old_var: var})
        attrs = ds[var].attrs
        attrs["long_name"] = f"{var}_Emissions"
        attrs["standard_name"] = self.get_standard_name()

        if self.time_step == "annual":
            # Add time coordinate to annual data
            ds = ds.expand_dims(time=[dt.datetime(int(attrs["year"]), 1, 1)])
        else:
            # Monthly files label each month by its 15th and have no time
            # bounds: label by the 1st instead
            time = pd.DatetimeIndex(ds.indexes["time"])
            ds = ds.assign_coords(time=time.to_period("M").to_timestamp())
        return ds

    def _process(self, data: Dataset) -> Dataset:
        # Annual files have Fuel_exploitation (PRO_FFF) alongside its COAL, GAS
        # and OIL components; drop it so the sectors don't double count. The
        # components fall slightly short of it (CH4 2020: 109.27 vs 109.42 Mt),
        # an inconsistency in EDGAR's files (see the class docstring). Monthly
        # files only have Fuel_exploitation: keep it there.
        components = [f"Fuel_exploitation_{f}" for f in ("COAL", "GAS", "OIL")]
        if all(var in data.data_vars for var in components):
            data = data.drop_vars(["Fuel_exploitation"], errors="ignore")
        return data


class EPA(Inventory):
    """
    United States Environmental Protection Agency (EPA) Gridded Methane Emissions

    https://www.epa.gov/ghgemissions/us-gridded-methane-emissions

    The gridded EPA U.S. methane greenhouse gas inventory (gridded methane GHGI)
    includes time series of annual methane emission maps with 0.1° x 0.1°
    (~ 10 x 10 km) spatial and monthly temporal resolution for the contiguous
    United State (CONUS). This gridded methane inventory is designed to be
    consistent with methane emissions from the U.S. EPA Inventory of U.S.
    Greenhouse Gas Emissions and Sinks (U.S. GHGI).

    A variable of the files whose name starts with the emissions prefix
    (``emissions`` in v1, ``emi_ch4`` in v2) is a sector, named by the text
    after its IPCC code (``emissions_1A_Combustion_Mobile`` is
    ``Combustion_Mobile``). One that does not follow that form, such as a total,
    is left out with a warning that names it, so it cannot enter
    ``total_emissions`` twice.

    lair's totals differ a little from EPA's own. EPA's files give each cell's
    area on a sphere of 6371 km (their ``grid_cell_area``, which lair drops);
    lair uses the area on the WGS84 ellipsoid, as for every inventory
    (:func:`lair.geo.gridcell_area`). A 0.1 degree cell in the Salt Lake Valley
    (40.75 N) is 93.783 km2 on the ellipsoid and 93.668 km2 on the sphere, so
    lair's totals there are about 0.12% above EPA's. The difference changes
    with latitude: about 0.2% below at 25 N and 0.3% above at 49 N.

    Parameters
    ----------
    data : str | Path
        The file or folder, which :class:`EPAv1` and :class:`EPAv2` build from
        their own arguments.
    pollutant : str
        ``'CH4'``.
    src_units : str
        ``'molec cm-2 s-1'``, EPA's units.
    time_step : str
        As :class:`EPAv1` and :class:`EPAv2` read it.
    crs : str
        ``'EPSG:4326'``.
    version : str
        ``'v1'`` or ``'v2'``.

    See Also
    --------
    EPAv2 : The gridded GHGI, 2012 to 2020.
    EPAv1 : The 2012 inventory.
    """

    pollutant: str = "CH4"
    src_units: str = "molec cm-2 s-1"

    _emissions_prefix: str
    _variable_pattern: str = r"{}(?:_Supp)?_([1-9][A-Z]?[1-9]?[a-z]*)_([A-Za-z_]*)"
    _lat_deci = 2
    _lon_deci = 2

    def _extract_ipcc_code_and_short_name(self, var_name, prefix):
        pattern = self._variable_pattern.format(prefix)
        match = re.search(pattern, var_name)
        if match:
            ipcc_code = match.group(1)
            short_name = match.group(2)
            return ipcc_code, short_name
        else:
            return None, None

    def _process(self, data: Dataset) -> Dataset:
        # Drop grid_cell_area variable, use gridcell_area instead
        data = data.drop_vars("grid_cell_area", errors="ignore")

        # Rename variables and add attributes
        name_dict = {}
        unmatched = []
        for var in data.data_vars:
            attrs = data[var].attrs
            if str(var).startswith(self._emissions_prefix):
                ipcc_code, short_name = self._extract_ipcc_code_and_short_name(
                    var, self._emissions_prefix
                )
                if short_name is None:
                    unmatched.append(var)
                    continue
                attrs["IPCC_Code"] = ipcc_code
                attrs["long_name"] = f"{short_name}_Emissions"
                attrs["standard_name"] = self.get_standard_name()
                attrs.pop(
                    "source_category", None
                )  # remove source_category attribute for v2 (same as IPCC code)
                name_dict[var] = short_name
        if unmatched:
            # Not a sector (a total, a note): summing it would double count
            logger.warning(
                "%s leaves out %s: the name starts with %r but is not "
                "<prefix>_<IPCC code>_<sector name>",
                type(self).__name__,
                unmatched,
                self._emissions_prefix,
            )
            data = data.drop_vars(unmatched)
        data = data.rename(name_dict)

        # Round grid to nearest 0.1 degrees
        # - cell coordinates are center-of-cell, so we actually need to round to nearest 0.05
        data = round_latlon(data, self._lat_deci, self._lon_deci)
        return data


class EPAv1(EPA):
    """
    EPA Gridded 2012 Methane Emissions

    https://www.epa.gov/ghgemissions/gridded-2012-methane-emissions

    Maasakkers JD, Jacob DJ, Sulprizio MP, Turner AJ, Weitz M, Wirth T,
    Hight C, DeFigueiredo M, Desai M, Schmeltz R, Hockstad L, Bloom AA,
    Bowman KW, Jeong S, Fischer ML. Gridded National Inventory of U.S.
    Methane Emissions. Environ Sci Technol. 2016 Dec 6;50(23):13123-13133.
    doi: 10.1021/acs.est.6b02878. Epub 2016 Nov 16. PMID: 27934278.

    What ``total_emissions`` covers:

    - ``time_step="annual"``: 22 sectors, including ``Forest_Fires`` (not from human
      activity). Use ``sum_sectors(data, exclude=["Forest_Fires"])`` for an
      anthropogenic total.
    - ``"monthly"``: only the 6 sectors with monthly variation (``Combustion_Stationary``,
      ``Field_Burning``, ``Manure_Management``, ``Natural_Gas_Production``,
      ``Petroleum``, ``Rice_Cultivation``).
    - ``"daily"``: ``Forest_Fires`` only.

    So the monthly and daily totals are not U.S. totals.

    Parameters
    ----------
    time_step : str, optional
        The time step of the data, by default 'annual': ``'annual'``,
        ``'monthly'`` or ``'daily'``.
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.

    Raises
    ------
    ValueError
        If ``time_step`` is not one of those.

    See Also
    --------
    EPAv2 : The gridded GHGI of the years after.

    Notes
    -----
    One file per time step, in ``EPA/v1/`` below the inventory root
    (``inventory_dir``, default ``$LAIR_INVENTORY_DIR``). Each holds the year
    2012, and the time step in the name starts with a capital letter (the
    ``time_step`` argument is in lower case)::

        EPA/v1/
          GEPA_Annual.nc
          GEPA_Monthly.nc
          GEPA_Daily.nc

    Examples
    --------
    The 2012 total of the human sectors. It reads ``$LAIR_INVENTORY_DIR``, so
    these lines are not run when the docs build:

    >>> from lair.inventories import EPAv1, sum_sectors
    >>> epa = EPAv1()  # doctest: +SKIP
    >>> flux = sum_sectors(epa.data, exclude=["Forest_Fires"])  # doctest: +SKIP
    """

    version: str = "v1"
    year = 2012

    _emissions_prefix: str = "emissions"

    def __init__(
        self,
        *,
        time_step: str = "annual",
        inventory_dir: str | os.PathLike | None = None,
    ) -> None:
        """Initialize the inventory; the class docstring describes the parameters."""
        self.time_step = time_step
        _check_time_step(self.time_step, ["annual", "monthly", "daily"])
        self.epa_dir = os.path.join(
            get_data_dir(INVENTORY_DIR_ENV, inventory_dir), "EPA"
        )
        path = os.path.join(
            self.epa_dir, self.version, f"GEPA_{self.time_step.capitalize()}.nc"
        )
        super().__init__(
            path,
            self.pollutant,
            src_units=self.src_units,
            time_step=self.time_step,
            version=self.version,
        )

    def _process(self, data: Dataset) -> Dataset:
        data = super()._process(data)

        # Format time coordinates
        if self.time_step == "annual":
            data = data.expand_dims(time=[dt.datetime(self.year, 1, 1)])
        elif self.time_step == "monthly":
            data = data.assign_coords(
                time=[dt.datetime(self.year, month, 1) for month in range(1, 13)]
            )
        elif self.time_step == "daily":
            data = data.assign_coords(
                time=[
                    dt.datetime(self.year, 1, 1) + dt.timedelta(days=i)
                    for i in range(366)
                ]
            )
        return data


class EPAv2(EPA):
    """
    EPA U.S. Anthropogenic Methane Greenhouse Gas Inventory

    https://zenodo.org/records/8367082

    McDuffie, Erin, E., Maasakkers, Joannes, D., Sulprizio,
    Melissa, P., Chen, C., Schultz, M., Brunelle, L., Thrush, R.,
    Steller, J., Sherry, C., Jacob, Daniel, J., Jeong, S., Irving,
    B., & Weitz, M. (2023). Gridded EPA U.S. Anthropogenic Methane
    Greenhouse Gas Inventory (gridded GHGI) (v1.0) [Data set]. Zenodo.
    https://doi.org/10.5281/zenodo.8367082

    What ``total_emissions`` covers:

    - Base product (``express=False``): the 26 GHGI sectors, 2012-2018.
    - Express extension (``express=True``): 2012-2020, revised, plus the supplemental
      ``PostMeter`` sector (leaks downstream of customer meters: buildings and
      appliances), which is outside the GHGI national total. In the Salt Lake Valley
      it is ~7.5% of the express total. Use ``sum_sectors(data, exclude=["PostMeter"])``
      for the GHGI sectors alone.

    ``scale_by_month=True`` keeps every sector, holding those without monthly scale
    factors at their annual rate, so its total covers the same sectors.

    Parameters
    ----------
    express : bool, optional
        Whether to use the express extension, by default False.
    scale_by_month : bool, optional
        Whether to scale emissions by month, by default False. The data is then
        monthly: each year's flux times EPA's monthly scale factors
        (:meth:`get_monthly_scale_factors`).
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.

    See Also
    --------
    EPA : Why lair's totals differ a little from EPA's own.

    Notes
    -----
    One file per year, in ``EPA/v2/`` below the inventory root
    (``inventory_dir``, default ``$LAIR_INVENTORY_DIR``). lair reads every
    ``.nc`` file of the one folder it needs: ``EPA/v2/`` for the base product
    (2012 to 2018), ``express/`` when ``express=True`` (2012 to 2020), and
    ``monthly_scale_factors/`` as well when ``scale_by_month=True`` (2012 to
    2018)::

        EPA/v2/
          Gridded_GHGI_Methane_v2_2012.nc
          ...
          Gridded_GHGI_Methane_v2_2018.nc
          express/
            Express_Extension_Gridded_GHGI_Methane_v2_2012.nc
            ...
          monthly_scale_factors/
            Gridded_GHGI_Methane_v2_Monthly_Scale_Factors_2012.nc
            ...

    Examples
    --------
    The express extension by month, without the supplemental ``PostMeter``
    sector. It reads ``$LAIR_INVENTORY_DIR``, so these lines are not run when
    the docs build:

    >>> from lair.inventories import EPAv2, sum_sectors
    >>> epa = EPAv2(express=True, scale_by_month=True)  # doctest: +SKIP
    >>> flux = sum_sectors(epa.data, exclude=["PostMeter"])  # doctest: +SKIP
    """

    version: str = "v2"

    _emissions_prefix: str = "emi_ch4"
    _express_vars_scalable_past_2018 = [
        "Manure_Management",
        "Rice_Cultivation",
        "Field_Burning",
    ]

    def __init__(
        self,
        *,
        express: bool = False,
        scale_by_month: bool = False,
        inventory_dir: str | os.PathLike | None = None,
    ) -> None:
        """Initialize the inventory; the class docstring describes the parameters."""
        self.epa_dir = os.path.join(
            get_data_dir(INVENTORY_DIR_ENV, inventory_dir), "EPA"
        )
        self.express = express
        self.scale_by_month = scale_by_month

        path = os.path.join(self.epa_dir, self.version, "express" if express else "")
        # _process names the variables after time_step (get_standard_name), and
        # it runs inside super().__init__, so the time step is set here
        super().__init__(
            path,
            self.pollutant,
            src_units=self.src_units,
            time_step="monthly" if scale_by_month else "annual",
            version=self.version,
        )

    def get_monthly_scale_factors(self) -> Dataset:
        """
        Get the monthly scale factors.

        Returns
        -------
        xr.Dataset
            The monthly scale factors, one variable per sector that has them,
            from the files in ``EPA/v2/monthly_scale_factors/`` (2012 to 2018).

        See Also
        --------
        EPAv2 : ``scale_by_month=True`` applies them.
        """
        files = list(
            Path(self.epa_dir, self.version, "monthly_scale_factors").glob("*.nc")
        )
        ds = _open_mfdataset(files)
        ds = ds.rename_vars(
            {var: "_".join(str(var).split("_")[4:]) for var in list(ds.data_vars)}
        )
        return ds

    @staticmethod
    def _apply_monthly_scale_factors(data: Dataset, sf: Dataset) -> Dataset:
        # Expand every sector to the months of `sf` at its annual rate (repeat
        # each year's Jan value), then scale the sectors that have monthly scale
        # factors. Only some sectors have them (petroleum/gas systems, stationary
        # combustion, manure, rice, field burning); the rest (enteric
        # fermentation, landfills, coal, ...) keep their annual rate.
        monthly = data.reindex(time=sf["time"], method="ffill")
        scaled = monthly[list(sf.data_vars)]
        scaled *= sf
        return monthly.assign(scaled.data_vars)

    def _scale_by_month(self, data: Dataset) -> Dataset:
        sf = self.get_monthly_scale_factors()

        # Round grid coordinates due to floating point errors
        sf = round_latlon(sf, self._lat_deci, self._lon_deci)

        monthly = self._apply_monthly_scale_factors(data, sf)

        if self.express:
            # Only scale _express_vars_scalable_past_2018 past 2018:
            # "For other sources, monthly variability is too year-specific
            # and should not be extrapolated to the express extension dataset
            # for years after 2018"
            sf_2018 = sf[self._express_vars_scalable_past_2018].sel(time="2018")
            express_sf = xr.concat(
                [
                    sf_2018.assign_coords(
                        time=np.array(
                            [dt.datetime(year, month, 1) for month in range(1, 13)]
                        )
                    )
                    for year in range(2019, int(data.time.dt.year.max()) + 1)
                ],
                dim="time",
            )

            # Every other sector keeps its annual rate in every month after 2018
            express_monthly = self._apply_monthly_scale_factors(data, express_sf)
            monthly = xr.concat([monthly, express_monthly], dim="time")

        return monthly

    def _process(self, data: Dataset) -> Dataset:
        data = super()._process(data)

        if self.scale_by_month:
            data = self._scale_by_month(data)

        return data


class GFEI(Inventory):
    """
    Global Fuel Exploitation Inventory (GFEI)

    https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/HH4EUM

    This is the Global Fuel Exploitation Inventory (GFEI)
    which provides a 0.1 x 0.1 degree grid of methane emissions
    of fugitive emissions related to oil, gas, and coal activities
    (IPCC Sector 1B1 and 1B2).

    Parameters
    ----------
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.

    See Also
    --------
    GFEIv2 : The 2019 inventory.
    GFEIv1 : The 2016 inventory.
    """

    pollutant: str = "CH4"
    src_units: str = "Mg km-2 a-1"

    _file_prefix: str

    def __init__(self, *, inventory_dir: str | os.PathLike | None = None) -> None:
        """Initialize the inventory; the class docstring describes the parameters."""
        path = os.path.join(
            get_data_dir(INVENTORY_DIR_ENV, inventory_dir), "GFEI", str(self.version)
        )
        super().__init__(
            path, self.pollutant, src_units=self.src_units, version=self.version
        )

    def get_files(self) -> list[Path]:
        """
        Return the sector files, without the ``All``, ``gsd`` and ``rsd`` ones.

        See Also
        --------
        GFEIv1.get_standard_deviations : Reads the ``gsd`` and ``rsd`` files.
        """
        p = self._file_root()
        return [
            f
            for f in p.glob("*.nc")
            if f.stem.split("_")[-1] not in ["All", "gsd", "rsd"]
        ]

    def _strip_var_names(self, ds: Dataset, suffix: str = ""):
        filename = ds.encoding["source"]
        var = filename.split(self._file_prefix + "_")[1].split(f"{suffix}.nc")[0]
        return var

    def _preprocess(self, ds: Dataset) -> Dataset:
        # Each file has a single variable named 'emis_ch4'
        # Rename the variable to the filename suffix
        var = self._strip_var_names(ds)
        ds = ds.rename_vars({"emis_ch4": var})
        ds[var].attrs = {
            "long_name": f"{var}_Emissions",
            "standard_name": self.get_standard_name(),
        }

        # Add time coordinate
        ds = ds.expand_dims(time=[dt.datetime(int(ds.year), 1, 1)])
        return ds

    def _process(self, data: Dataset) -> Dataset:
        # Drop the 'Total_Fuel_Exploitation' variable (can be calculated)
        data = data.drop_vars(["Total_Fuel_Exploitation"])

        # Even though we aren't quantifying the dims, pint gets mad that
        # the units for lat and lon have spaces in them
        # I feel like this is probably a bug in pint-xarray
        data.lon.attrs["units"] = "degrees_east"
        data.lat.attrs["units"] = "degrees_north"

        # Round grid to nearest 0.1 degrees
        # - cell coordinates are center-of-cell, so we actually need to round to nearest 0.05
        data = round_latlon(data, 2, 2)
        return data


class GFEIv1(GFEI):
    """
    Global Fuel Exploitation Inventory v1

    https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/HH4EUM&version=1.0

    Scarpelli, T. R., Jacob, D. J., Maasakkers, J. D., Sulprizio, M. P.,
    Sheng, J.-X., Rose, K., Romeo, L., Worden, J. R., and Janssens-Maenhout, G.:
    A global gridded (0.1° × 0.1°) inventory of methane emissions from oil, gas,
    and coal exploitation based on national reports to the United Nations Framework
    Convention on Climate Change, Earth Syst. Sci. Data, 12, 563–575,
    https://doi.org/10.5194/essd-12-563-2020, 2020a.

    Notes
    -----
    One file per sector, in ``GFEI/v1/`` below the inventory root
    (``inventory_dir``, default ``$LAIR_INVENTORY_DIR``), for the year 2016.
    A sector's ``_gsd`` and ``_rsd`` files (the geometric and the relative
    standard deviation) are read only by ``get_standard_deviations``, and
    the ``_All`` files (``Gas_All``, ``Oil_All``) are not read. Keep the
    ``Total_Fuel_Exploitation`` file in the folder: lair drops its variable
    after reading, and raises a ``ValueError`` when the file is missing::

        GFEI/v1/
          Global_Fuel_Exploitation_Inventory_Coal.nc
          Global_Fuel_Exploitation_Inventory_Coal_gsd.nc
          Global_Fuel_Exploitation_Inventory_Coal_rsd.nc
          Global_Fuel_Exploitation_Inventory_Gas_Distribution.nc
          ...
          Global_Fuel_Exploitation_Inventory_Total_Fuel_Exploitation.nc

    Parameters
    ----------
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.

    See Also
    --------
    GFEIv2 : The update, for 2019.

    Examples
    --------
    It reads ``$LAIR_INVENTORY_DIR``, so these lines are not run when the docs
    build:

    >>> from lair.inventories import GFEIv1
    >>> gfei = GFEIv1()  # doctest: +SKIP
    >>> rsd = gfei.get_standard_deviations("relative")  # doctest: +SKIP
    """

    version: str = "v1"
    _file_prefix: str = "Global_Fuel_Exploitation_Inventory"

    def get_standard_deviations(
        self, kind: Literal["relative", "geometric"]
    ) -> Dataset:
        """
        Get the standard deviations.

        Parameters
        ----------
        kind : Literal['relative', 'geometric']
            The kind of standard deviation to get ('relative', 'geometric').

        Returns
        -------
        xr.Dataset
            The standard deviations, one variable per sector, from the sector's
            ``_rsd`` or ``_gsd`` file. They are not pint-quantified.

        See Also
        --------
        GFEIv1 : The emissions they belong to.
        """
        kind_short = {
            "relative": "rsd",
            "geometric": "gsd",
        }
        short = kind_short[kind]

        def preprocess(ds: Dataset) -> Dataset:
            # All variables have the same name
            # Rename based on filename
            var = self._strip_var_names(ds, suffix=f"_{short}")
            ds = ds.rename_vars({short: var})
            ds[var].attrs["standard_name"] = f"{kind}_standard_deviation"

            # Add time coordinate
            ds = ds.expand_dims(time=[dt.datetime(int(ds.year), 1, 1)])
            return ds

        p = self._file_root()
        files = [f for f in p.glob(f"*{short}.nc") if "All" not in f.stem]
        sd = _open_mfdataset(files, preprocess=preprocess)
        return sd


class GFEIv2(GFEI):
    """
    Global Fuel Exploitation Inventory v2

    https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/HH4EUM&version=2.0

    Scarpelli, T. R., Jacob, D. J., Grossman, S., Lu, X., Qu, Z.,
    Sulprizio, M. P., Zhang, Y., Reuland, F., Gordon, D., and Worden, J. R.:
    Updated Global Fuel Exploitation Inventory (GFEI) for methane emissions
    from the oil, gas, and coal sectors: evaluation with inversions of
    atmospheric methane observations, Atmos. Chem. Phys., 22, 3235–3249,
    https://doi.org/10.5194/acp-22-3235-2022, 2022.

    Notes
    -----
    One file per sector, in ``GFEI/v2/`` below the inventory root
    (``inventory_dir``, default ``$LAIR_INVENTORY_DIR``), for the year 2019.
    lair does not read the ``_All`` files (``Gas_All``, ``Oil_All``). Keep the
    ``Total_Fuel_Exploitation`` file in the folder: lair drops its variable
    after reading, and raises a ``ValueError`` when the file is missing::

        GFEI/v2/
          Global_Fuel_Exploitation_Inventory_v2_2019_Coal.nc
          Global_Fuel_Exploitation_Inventory_v2_2019_Gas_Distribution.nc
          ...
          Global_Fuel_Exploitation_Inventory_v2_2019_Total_Fuel_Exploitation.nc

    Parameters
    ----------
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.

    See Also
    --------
    GFEIv1 : The 2016 inventory, with standard deviations.

    Examples
    --------
    It reads ``$LAIR_INVENTORY_DIR``, so these lines are not run when the docs
    build:

    >>> from lair.inventories import GFEIv2
    >>> gfei = GFEIv2()  # doctest: +SKIP
    >>> gfei.get_units()  # doctest: +SKIP
    ('Mg', 'km**2', 'yr')
    """

    version: str = "v2"
    _file_prefix: str = "Global_Fuel_Exploitation_Inventory_v2_2019"


class Vulcan(Inventory):
    """
    The Vulcan Project

    https://vulcan.rc.nau.edu/
    v3: https://daac.ornl.gov/NACP/guides/Vulcan_V3_Annual_Emissions.html

    The Vulcan Project quantifies all fossil fuel CO2 emissions for the entire
    United States at high space- and time-resolution with details on economic
    sector, fuel, and combustion process. It was created by the research team
    of Dr. Kevin Robert Gurney at Northern Arizona University.

    Gurney, K.R., J. Liang, R. Patarasuk, Y. Song, J. Huang, and G. Roest. 2019.
    Vulcan: High-Resolution Annual Fossil Fuel CO2 Emissions in USA, 2010-2015,
    Version 3. ORNL DAAC, Oak Ridge, Tennessee, USA.
    https://doi.org/10.3334/ORNLDAAC/1741

    .. note::
        Vulcan distributes emissions as mass of **carbon** (tC, i.e.
        ``Mg C km-2 yr-1``). lair converts them to mass of **CO2** on load
        (multiplying by M(CO2)/M(C) ~= 3.664) so the values are consistent
        with ``pollutant='CO2'`` and with unit conversions to moles. Divide by
        that factor to recover the published tC values. Cells without
        emissions (NaN in the files) are set to 0.

    Notes
    -----
    One file per sector, in ``vulcan/v3/data/native/`` below the inventory root
    (``inventory_dir``, default ``$LAIR_INVENTORY_DIR``). lair reads the
    ``US`` files of the central estimate (``mn``), and not the ``total`` file;
    the ``lo`` and ``hi`` files (the 95% bounds) are read only by
    ``get_uncertainties``, and files of other regions (``AK``) are ignored.
    An annual file holds every year, 2010 to 2015. The hourly folder holds one
    file per sector and day of 2015::

        vulcan/v3/data/native/
          annual/
            Vulcan_v3_US_annual_1km_airport_mn.nc4
            Vulcan_v3_US_annual_1km_airport_lo.nc4
            Vulcan_v3_US_annual_1km_airport_hi.nc4
            ...
          hourly/
            Vulcan.v3.US.hourly.1km.airport.mn.2015.d001.nc4
            Vulcan.v3.US.hourly.1km.airport.mn.2015.d002.nc4
            ...

    Parameters
    ----------
    time_step : Literal['annual', 'hourly'], optional
        The time step of the data, by default 'annual'.
    region : Literal['US', 'AK'], optional
        The region of the data, by default 'US'. ``'AK'`` raises a
        ``ValueError``: Alaska crosses the 180th meridian.
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.

    Raises
    ------
    ValueError
        If ``time_step`` is not ``'annual'`` or ``'hourly'``, or ``region`` is
        ``'AK'``.

    See Also
    --------
    Vulcan.clip : Clip in the native Lambert conformal coordinates first.
    Vulcan.reproject : Then put it on a lat/lon grid.

    Examples
    --------
    The data is on Vulcan's 1 km Lambert conformal grid: clip it, then reproject
    it to lat/lon. It reads ``$LAIR_INVENTORY_DIR``, so these lines are not run
    when the docs build:

    >>> from lair.inventories import Vulcan
    >>> vulcan = Vulcan()  # doctest: +SKIP
    >>> box = vulcan.clip(bbox=(-112.3, 40.4, -111.7, 41.0))  # doctest: +SKIP
    >>> latlon = box.reproject(0.01)  # doctest: +SKIP
    """

    # hourly data is 1.6 Tb !!!

    version: str = "v3"
    pollutant: str = "CO2"
    native_crs = "+proj=lcc +lat_1=33 +lat_2=45 +lat_0=40 +lon_0=-97 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"

    _time_step_dict = {
        "annual": {"src_units": "Mg km-2 a-1", "glob_pattern": "*{}.nc4", "sep": "_"},
        "hourly": {
            "src_units": "Mg km-2 hr-1",
            "glob_pattern": "*{}.*.*.nc4",
            "sep": ".",
        },
    }
    _uncertainties = {
        "central": "mn",  # central estimate
        "lower": "lo",  # lower 95% confidence interval
        "upper": "hi",  # upper 95% confidence interval
    }

    def __init__(
        self,
        *,
        time_step: Literal["annual", "hourly"] = "annual",
        region: Literal["US", "AK"] = "US",
        inventory_dir: str | os.PathLike | None = None,
    ) -> None:
        """Initialize the inventory; the class docstring describes the parameters."""
        _check_time_step(time_step, self._time_step_dict)
        self.vulcan_dir = os.path.join(
            get_data_dir(INVENTORY_DIR_ENV, inventory_dir), "vulcan"
        )
        src_units = self._time_step_dict[time_step]["src_units"]
        self._glob_pattern = self._time_step_dict[time_step]["glob_pattern"]
        self._sep = self._time_step_dict[time_step]["sep"]
        self.region = region
        if region == "AK":
            raise ValueError("Alaska region not supported - issues with 180th meridian")
        path = os.path.join(self.vulcan_dir, self.version, "data/native", time_step)
        super().__init__(
            path,
            self.pollutant,
            src_units=src_units,
            time_step=time_step,
            crs=self.native_crs,
            version=self.version,
        )
        self._is_clipped = False

    def get_files(self, uncertainty="central") -> list[Path]:
        """
        Return this region's sector files for one uncertainty (``central`` by default).

        Parameters
        ----------
        uncertainty : str, optional
            ``"central"`` (the default), ``"lower"`` or ``"upper"``: which of the
            three sets of files to list.

        Returns
        -------
        list[Path]
            The sector files, without the ``total`` file.

        See Also
        --------
        Vulcan.get_uncertainties : Reads the ``lower`` and ``upper`` files.
        """
        p = self._file_root()
        uncertainty = self._uncertainties[uncertainty]
        return [
            f
            for f in p.glob(self._glob_pattern.format(uncertainty))
            if "total" not in f.stem and self.region in f.stem
        ]

    def get_uncertainties(self, uncertainty: Literal["lower", "upper"]) -> Dataset:
        """
        Get the lower or upper 95% confidence bound of the emissions.

        Parameters
        ----------
        uncertainty : Literal['lower', 'upper']
            Which bound to load.

        Returns
        -------
        xr.Dataset
            The bound for each sector over the full (unclipped) domain, in
            tonnes of CO2 per km2 per time step (converted from tonnes of carbon
            like the central estimate; not pint-quantified).

        See Also
        --------
        Vulcan.data : The central estimate.
        """
        if self.time_step != "annual":
            raise ValueError("Uncertainties are only available for annual data")
        with xr.set_options(keep_attrs=True):
            return self._process(self._open(self.get_files(uncertainty)))

    def clip(
        self,
        bbox: tuple[float, float, float, float] | None = None,
        geom: Polygon | None = None,
        crs: Any = "EPSG:4326",
        inplace: bool = False,
        **kwargs: Any,
    ) -> Self:
        """
        Clip the data to the given bounds.

        .. note::
            A cell is kept when its center is inside the bounds or on them, with
            a ``bbox`` or a ``geom``. A lon/lat box is curved on Vulcan's grid,
            so the cells outside it are NaN; see :func:`lair.geo.clip`.

        Parameters
        ----------
        bbox : tuple[minx, miny, maxx, maxy]
            The bounding box to clip the data to.
        geom : shapely.Polygon
            The geometry to clip the data to.
        crs : Any, optional
            The CRS of the bounds. Default is 'EPSG:4326' (longitude and
            latitude); pass ``self.crs`` for bounds in Vulcan's Lambert
            conformal meters.
        inplace : bool, optional
            Whether to modify the data in place. Default is False (returns a
            new, clipped inventory).
        kwargs : Any
            None are taken; ``extent=`` raises a ``TypeError`` that names
            :func:`lair.geo.extent2bbox` (see :func:`lair.geo.clip`).

        Returns
        -------
        Vulcan
            The clipped inventory.

        See Also
        --------
        Vulcan.reproject : Needs the data clipped first.
        """
        clipped = super().clip(bbox, geom, crs, inplace=inplace, **kwargs)
        clipped._is_clipped = True
        return clipped

    def reproject(
        self,
        resolution: float | tuple[float, float] = 0.01,
        method: _Regrid_Methods = "conservative",
        inplace: bool = False,
        force: bool = False,
    ) -> Self:
        """
        Reproject the data to a lat lon rectilinear grid.

        .. tip::
            This method is memory intensive and may require a lot of RAM.
            It is highly recommended to clip the data first.

        Parameters
        ----------
        resolution : float | tuple[x_res, y_res]
            The new resolution in degrees. If a single value is provided, the resolution
            is assumed to be the same in both dimensions.
        method : str, optional
            The regridding method, by default 'conservative'.
        inplace : bool, optional
            Whether to modify the object in place. Default is False.
        force : bool
            Whether to override the clipping requirement

        Returns
        -------
        Vulcan
            The reprojected inventory (on EPSG:4326 lat/lon).

        Raises
        ------
        ValueError
            If the data was not clipped first and ``force`` is False.

        See Also
        --------
        Vulcan.clip : Clip first.
        """
        if not self._is_clipped and not force:
            raise ValueError(
                "Data must be clipped before reprojecting! Set force=True to override"
            )
        return super().reproject(resolution, method, inplace=inplace)

    def _preprocess(self, ds: Dataset) -> Dataset:
        # Rename variables
        # Annual: Vulcan_v3_US_annual_1km_elec_prod_mn.nc4
        # Hourly: Vulcan.v3.US.hourly.1km.elec_prod.mn.2015.d001.nc4
        # The sector sits between the resolution and the uncertainty code. It
        # can contain underscores, so rejoin the annual parts (which are
        # separated by underscores too)
        filename = os.path.basename(ds.encoding["source"])
        parts = filename.split(self._sep)
        sector = "_".join(parts[5:-1]) if self._sep == "_" else parts[5]
        ds = ds.rename({"carbon_emissions": sector})
        # Times are mid-year / mid-hour: label by the start of each step
        ds = _label_period_starts(ds)
        # Drop unnecessary variables and dims
        ds = ds.drop_vars(["time_bnds", "crs"])
        return ds

    def _process(self, data: Dataset) -> Dataset:
        # Vulcan marks cells without emissions as NaN (most cells of the point
        # source sectors). Treat them as zero: otherwise every regridded cell
        # touching a NaN becomes NaN and conservative regridding drops most of
        # the airport/cement/cmv/elec_prod emissions.
        data = data.fillna(0)

        # The files are mass of carbon (tC); express them as mass of CO2 to
        # match pollutant='CO2' (see the class note)
        c_to_co2 = float((molecular_weight("CO2") / molecular_weight("C")).magnitude)
        data = data * c_to_co2
        for var in data.data_vars:
            data[var].attrs["comment"] = (
                f"Converted by lair from tonnes of carbon to "
                f"tonnes of CO2 (x {c_to_co2:.4f})."
            )
        return data


class WetCHARTs(MultiModelInventory):
    """
    WetCHARTs - Wetland Methane Emissions and Uncertainty

    https://daac.ornl.gov/CMS/guides/MonthlyWetland_CH4_WetCHARTs.html

    This dataset provides global monthly wetland methane (CH4) emissions
    estimates at 0.5 by 0.5-degree resolution for the period 2001-2019
    that were derived from an ensemble of multiple terrestrial biosphere
    models, wetland extent scenarios, and CH4:C temperature dependencies
    that encompass the main sources of uncertainty in wetland CH4 emissions.
    There are 18 model configurations. WetCHARTs v1.3.1 is an updated product
    of WetCHARTs v1.0 Extended Ensemble.

    Bloom, A.A., K.W. Bowman, M. Lee, A.J. Turner, R. Schroeder, J.R. Worden,
    R.J. Weidner, K.C. McDonald, and D.J. Jacob. 2021. CMS: Global 0.5-deg
    Wetland Methane Emissions and Uncertainty (WetCHARTs v1.3.1). ORNL DAAC,
    Oak Ridge, Tennessee, USA. https://doi.org/10.3334/ORNLDAAC/1915

    Notes
    -----
    One file per year, in ``WetCHARTs/v1.3.1/`` below the inventory root
    (``inventory_dir``, default ``$LAIR_INVENTORY_DIR``). lair reads every
    ``.nc`` file of the folder::

        WetCHARTs/v1.3.1/
          WetCHARTs_v1_3_1_2001.nc
          ...
          WetCHARTs_v1_3_1_2019.nc

    Parameters
    ----------
    model : int | str | None, optional
        The model to select, by default None: a four-digit ensemble member
        code (e.g. ``1913`` or ``'1913'``), ``'mean'`` or ``'median'``.
        If None, the ensemble mean is used.
    inventory_dir : str or os.PathLike, optional
        Root of the inventory archive, by default ``$LAIR_INVENTORY_DIR``.

    See Also
    --------
    MultiModelInventory : How the ensemble member is chosen.

    Examples
    --------
    The ensemble median, and every member in ``multimodel_data``. It reads
    ``$LAIR_INVENTORY_DIR``, so these lines are not run when the docs build:

    >>> from lair.inventories import WetCHARTs
    >>> wet = WetCHARTs(model="median")  # doctest: +SKIP
    >>> members = wet.multimodel_data.model.values  # doctest: +SKIP
    """

    version: str = "v1.3.1"
    pollutant = "CH4"
    src_units: str = "mg m-2 d-1"
    time_step = "monthly"

    def __init__(
        self,
        *,
        model: int | str | None = None,
        inventory_dir: str | os.PathLike | None = None,
    ):
        """Initialize the inventory; the class docstring describes the parameters."""
        self.wetcharts_dir = os.path.join(
            get_data_dir(INVENTORY_DIR_ENV, inventory_dir), "WetCHARTs"
        )
        path = os.path.join(self.wetcharts_dir, self.version)
        super().__init__(
            path,
            self.pollutant,
            src_units=self.src_units,
            time_step=self.time_step,
            version=self.version,
            model=model,
        )

    def _process(self, data: Dataset) -> Dataset:
        # Times are mid-month: label by the first of the month
        data = _label_period_starts(data)

        # Drop unnecessary variables and dims
        data = data.drop_vars(["time_bnds", "crs"])

        # Rename variables
        data = data.rename({"wetland_CH4_emissions": "wetlands"})
        data.wetlands.attrs["long_name"] = "Wetland_CH4_Emissions"
        data.wetlands.attrs["standard_name"] = self.get_standard_name()

        # Cells outside wetlands are NaN (most of the grid). Treat them as zero,
        # as for Vulcan: otherwise conservative regridding turns every coarse
        # cell touching one into NaN and drops its emissions. Filling before the
        # ensemble statistic also counts a model's non-wetland cell as zero.
        data = data.fillna(0)

        return super()._process(data)  # select a single model

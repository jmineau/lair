"""
Plotting helpers.

Diurnal and seasonal cycles (:func:`diurnalPlot`, :func:`seasonalPlot`, with
:data:`SEASON_COLORS`), polar plots of a value by wind direction and speed
(:func:`polarPlot`, :func:`polarFreq`, :func:`windvectorPlot`), and colormaps
and tick formats. On a cartopy map, :func:`add_latlon_ticks` (or
:func:`add_lat_ticks`, :func:`add_lon_ticks`) labels the ticks in degrees and
:func:`add_locator_map` adds a small map of where it is; they need the ``geo``
extra (:doc:`/examples/maps`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.projections.polar import PolarAxes

from lair._optional import import_optional_dependency

if TYPE_CHECKING:
    import cartopy.crs as ccrs
    from cartopy.mpl.geoaxes import GeoAxes

#: Season colors (ColorBrewer Dark2) used for all season-keyed plots, such as
#: :func:`seasonalPlot`: a color for each of ``"DJF"``, ``"MAM"``, ``"JJA"``
#: and ``"SON"``.
SEASON_COLORS = {"DJF": "#e7298a", "MAM": "#1b9e77", "JJA": "#d95f02", "SON": "#7570b3"}


def log10formatter(x, pos, deci=0) -> str:
    """
    Format ticks to log 10 format with deci number of decimals.

    Parameters
    ----------
    x : float
        Tick value.
    pos : int
        Tick position. Matplotlib passes it to a formatter; it is not used.
    deci : int, optional
        Number of decimals to display. Defaults to 0.

    Returns
    -------
    str
        Formatted tick label.

    See Also
    --------
    matplotlib.ticker.FuncFormatter : Wraps a function as a tick formatter.

    Examples
    --------
    .. plot::

       >>> from functools import partial
       >>> import numpy as np
       >>> import xarray as xr
       >>> from lair.plotter import log10formatter
       >>> x = np.linspace(-3, 3, 40)
       >>> data = xr.DataArray(
       ...     10 ** (np.add.outer(x, x) / 2),
       ...     coords={"lat": x, "lon": x},
       ...     dims=("lat", "lon"),
       ... )
       >>> mesh = np.log10(data).plot(
       ...     cbar_kwargs={"format": partial(log10formatter, deci=1)}
       ... )
    """
    return f"$10^{{{x:.{deci}f}}}$"


def truncate_colormap(
    cmap: str | mcolors.Colormap, minval: float = 0.0, maxval: float = 1.0, n: int = 100
) -> mcolors.LinearSegmentedColormap:
    """
    Truncate a matplotlib colormap to a range of its values.

    The min and max values (from 0 to 1) bound the range, and a new colormap
    is built linearly from it.

    Parameters
    ----------
    cmap : str | matplotlib.colors.Colormap
        Colormap to be truncated.
    minval : float, optional
        Minimum value to truncate the colormap. Defaults to 0.0.
    maxval : float, optional
        Maximum value to truncate the colormap. Defaults to 1.0.
    n : int, optional
        Number of colors in the new colormap. Defaults to 100.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        Truncated colormap.

    See Also
    --------
    terrain_cmap : The terrain colormap, truncated.
    NCL_cmap : A colormap from NCL's tables.

    Examples
    --------
    .. plot::

       >>> import matplotlib.pyplot as plt
       >>> import numpy as np
       >>> from lair.plotter import truncate_colormap
       >>> gradient = np.linspace(0, 1, 256).reshape(1, -1)
       >>> fig, axes = plt.subplots(2, 1, figsize=(6, 1.2))
       >>> for ax, cmap in zip(
       ...     axes, ["viridis", truncate_colormap("viridis", 0.3, 0.9)]
       ... ):
       ...     mesh = ax.imshow(gradient, aspect="auto", cmap=cmap)
       ...     ax.set_axis_off()
    """
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)

    new_cmap = mcolors.LinearSegmentedColormap.from_list(
        f"trunc({cmap.name},{minval:.2f},{maxval:.2f})",
        cmap(np.linspace(minval, maxval, n)),
    )

    return new_cmap


def NCL_cmap(table_name: str) -> mcolors.LinearSegmentedColormap:
    """
    Generate matplotlib colormap from NCL color table.

    Parameters
    ----------
    table_name : str
        Name of the table on NCL's color table page, e.g. ``"WhiteBlueGreenYellowRed"``.
        The table is downloaded from NCL's site.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        matplotlib colormap from NCL color table.

    See Also
    --------
    truncate_colormap : Keeps part of a colormap.
    terrain_cmap : A colormap that needs no download.

    Examples
    --------
    Needs the internet:

    >>> from lair.plotter import NCL_cmap
    >>> cmap = NCL_cmap("WhiteBlueGreenYellowRed")  # doctest: +SKIP
    """
    import pandas as pd

    # Get NCL table link
    tables = "https://www.ncl.ucar.edu/Document/Graphics/ColorTables/Files"
    table_link = f"{tables}/{table_name}.rgb"

    # Convert table rgb file to pandas dataframe
    # TODO might be a better way to do this
    colortab = pd.read_csv(table_link, sep=r"\s+", skiprows=1)
    colortab = colortab.drop("b", axis=1)  # Fix columns
    colortab = colortab.rename({"#": "r", "r": "g", "g": "b"}, axis=1)

    # Create linear matplotlib cmap from pandas dataframe
    cmap = mcolors.LinearSegmentedColormap.from_list(
        table_name, colortab.values / 255, N=100
    )
    return cmap


def terrain_cmap(
    minval: float = 0.42, maxval: float = 1.0, n: int = 256
) -> mcolors.LinearSegmentedColormap:
    """
    Matplotlib terrain cmap.

    Parameters
    ----------
    minval : float, optional
        Minimum value to truncate the colormap. Defaults to 0.42.
    maxval : float, optional
        Maximum value to truncate the colormap. Defaults to 1.0.
    n : int, optional
        Number of colors in the new colormap. Defaults to 256.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        Matplotlib terrain colormap.

    See Also
    --------
    truncate_colormap : What it calls, for any colormap.

    Examples
    --------
    .. plot::

       >>> import matplotlib.pyplot as plt
       >>> import numpy as np
       >>> from lair.plotter import terrain_cmap
       >>> gradient = np.linspace(0, 1, 256).reshape(1, -1)
       >>> fig, ax = plt.subplots(figsize=(6, 0.6))
       >>> mesh = ax.imshow(gradient, aspect="auto", cmap=terrain_cmap())
       >>> ax.set_axis_off()
    """
    return truncate_colormap("terrain", minval=minval, maxval=maxval, n=n)


def _with_units(name: str, units: str | None) -> str:
    """Return ``name [units]``, or ``name`` when ``units`` is None."""
    return name if units is None else f"{name} [{units}]"


def diurnalPlot(
    data: pd.DataFrame,
    param: str,
    stats: str | list[str] | None = None,
    units: str | None = None,
    tz: str | None = None,
    freq: str = "1h",
    ax: plt.Axes | None = None,
    colors: str | dict[str, str] | None = None,
    min_count: int = 0,
) -> plt.Axes:
    """
    Plot the diurnal cycle of data.

    Parameters
    ----------
    data : pd.DataFrame
        Data to plot.
    param : str
        Parameter to plot.
    stats : str | list[str], optional
        Statistics to plot. Defaults to ['std', 'median', 'mean'].
    units : str | None, optional
        Units of the parameter for the ylabel. Defaults to None.
    tz : str, optional
        The zone named in the x-axis label, a label only: the hours are those
        of the index (:func:`~lair.clock.diurnal`), which this does not convert.
        By default None: the index's own zone (a naive index is UTC).

    freq : str, optional
        Frequency of the data. Defaults to '1h'.
    ax : plt.Axes | None, optional
        Axis to plot on. Defaults to None.
    colors : str | dict[str, str], optional
        Colors of the statistics, or a single color for all of them.
        Defaults to {'mean': 'black', 'median': 'blue', 'std': 'gray'}.
    min_count : int, optional
        Minimum count to plot. Defaults to 0.

    Returns
    -------
    plt.Axes
        Axis with the plot

    See Also
    --------
    seasonalPlot : The cycle over the year.
    lair.clock.diurnal : The cycle it plots, as numbers.

    Examples
    --------
    .. plot::

       >>> import numpy as np
       >>> import pandas as pd
       >>> from lair.plotter import diurnalPlot
       >>> rng = np.random.default_rng(0)
       >>> time = pd.date_range("2024-01-01", periods=24 * 90, freq="1h")
       >>> cycle = 0.15 * np.cos(2 * np.pi * (time.hour.to_numpy() - 15) / 24)
       >>> data = pd.DataFrame(
       ...     {"CH4": 2.0 + cycle + rng.normal(0, 0.05, len(time))}, index=time
       ... )
       >>> ax = diurnalPlot(data, "CH4", units="ppm")
    """
    import datetime as dt

    import matplotlib.dates as mdates

    from lair.clock import diurnal

    # Copy so appending 'count' below never touches the caller's list
    if stats is None:
        stats = ["std", "median", "mean"]
    elif isinstance(stats, str):
        stats = [stats]
    else:
        stats = list(stats)

    if colors is None:
        colors = {"mean": "black", "median": "blue", "std": "gray"}
    elif isinstance(colors, str):
        colors = {stat: colors for stat in stats}

    # Check for count in stats
    if "count" in stats:
        plot_count = True
    else:
        plot_count = False
        stats.append("count")

    # Calculate diurnal cycle
    agg = diurnal(data, freq, stats)[param]

    # Assign dummy date so locator isn't confused
    agg.index = agg.index.map(lambda t: dt.datetime.combine(dt.date.today(), t))

    # Filter by count
    if min_count > 0:
        agg.loc[agg["count"] < min_count] = np.nan

    # Plot data
    if ax is None:
        fig, ax = plt.subplots()

    legend_elements: dict[str, Any] = {}

    for stat in stats:
        if stat == "std" and "mean" in stats:
            # Plot standard deviation as fill_between only if 'mean' is also plotted
            handle = ax.fill_between(
                agg.index,
                agg["mean"] - agg["std"],
                agg["mean"] + agg["std"],
                color=colors.get(stat, "gray"),
                alpha=0.2,
                edgecolor="none",
            )
        else:
            if stat == "count" and not plot_count:
                continue
            # Plot other statistics as lines
            (handle,) = ax.plot(agg.index, agg[stat], c=colors.get(stat, "black"), lw=3)
        legend_elements[stat] = handle

    # Format x axis
    locator = mdates.HourLocator(byhour=range(3, 24, 3))
    formatter = mdates.DateFormatter("%H:%M")
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)

    ax.set_xlim(
        float(mdates.date2num(agg.index[0])) - 0.03,
        float(mdates.date2num(agg.index[-1])) + 0.03,
    )

    # Build legend
    if "std" in stats and "mean" in stats:
        std = legend_elements.pop("std")
        mean = legend_elements.pop("mean")
        legend_elements[r"mean $\pm$1$\sigma$"] = (std, mean)
    handles = [value for value in legend_elements.values()]
    labels = [key for key in legend_elements]
    ax.legend(handles, labels)

    if tz is None:
        tz = str(getattr(data.index, "tz", None) or "UTC")
    ax.set(xlabel=f"Time [{tz}]", ylabel=_with_units(param, units))

    return ax


def seasonalPlot(
    data: pd.DataFrame,
    param: str,
    units: str | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Plot the seasonal cycle of data by year.

    Each season is one line, with a +/- 1 std band, plotted against its
    season-year from :func:`lair.clock.seasonal`. DJF is labeled (and placed
    on the x axis) by its January/February year, so DJF 2024 (Dec 2023 -
    Feb 2024) sits at x = 2024. Partial seasons at the edges of the data are
    plotted.

    Parameters
    ----------
    data : pd.DataFrame
        Data to plot.
    param : str
        Parameter to plot.
    units : str | None, optional
        Units of the parameter for the ylabel. Defaults to None (no units in
        the label).
    ax : plt.Axes | None, optional
        Axis to plot on. Defaults to None.

    Returns
    -------
    plt.Axes
        Axis with the plot

    See Also
    --------
    diurnalPlot : The cycle over the day.
    lair.clock.seasonal : The seasons it plots, as numbers.

    Examples
    --------
    .. plot::

       >>> import numpy as np
       >>> import pandas as pd
       >>> from lair.plotter import seasonalPlot
       >>> rng = np.random.default_rng(0)
       >>> time = pd.date_range("2021-01-01", "2023-12-31", freq="1D")
       >>> trend = 1900 + 0.04 * np.arange(len(time))
       >>> annual = 60 * np.cos(2 * np.pi * (time.day_of_year.to_numpy() - 20) / 365.25)
       >>> data = pd.DataFrame(
       ...     {"CH4": trend + annual + rng.normal(0, 20, len(time))}, index=time
       ... )
       >>> ax = seasonalPlot(data, "CH4", units="ppb")
    """
    # TODO need to add a year or int x formatter
    colors = SEASON_COLORS
    from lair.clock import seasonal

    # Calculate seasonal cycle
    agg = seasonal(data, ["mean", "std"])[param].unstack(level=0)

    # Plot data
    if ax is None:
        fig, ax = plt.subplots()

    agg["mean"].plot(ax=ax, style=colors, lw=4)

    for season in cast(pd.MultiIndex, agg.columns).levels[1]:
        ax.fill_between(
            agg.index,
            agg["mean", season] - agg["std", season],
            agg["mean", season] + agg["std", season],
            color=colors[season],
            alpha=0.2,
            edgecolor="none",
        )

    ax.set(xlabel="Year", ylabel=_with_units(param, units))

    return ax


def create_polar_ax() -> PolarAxes:
    """
    Create a polar axis with North at the top.

    Returns
    -------
    plt.Axes
        Polar axis.

    See Also
    --------
    polarPlot : Draws a contour plot on it.
    format_radial_axis : Labels its radial axis.

    Examples
    --------
    North is at the top and angles run clockwise:

    .. plot::

       >>> from lair.plotter import create_polar_ax
       >>> ax = create_polar_ax()
       >>> ax.set_rlim(0, 10)
       (0.0, 10.0)
    """
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax = cast(PolarAxes, ax)
    _north_up(ax)

    return ax


def _north_up(ax: PolarAxes) -> None:
    """Put North at the top of ``ax``, angles running clockwise."""
    ax.set_theta_direction(-1)
    ax.set_theta_zero_location("N")
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2], ["N", "E", "S", "W"])


def format_radial_axis(ax: PolarAxes, x: str, scale_angle: float | None) -> None:
    """
    Format radial axis of polar plot.

    Parameters
    ----------
    ax : PolarAxes
        Axis to format.
    x : str
        Label of the radial axis.
    scale_angle : float | None
        Angle to position the label.

    Returns
    -------
    None

    See Also
    --------
    create_polar_ax : The axis it formats.
    polarPlot : Calls it.

    Examples
    --------
    .. plot::

       >>> from lair.plotter import create_polar_ax, format_radial_axis
       >>> ax = create_polar_ax()
       >>> ax.set_rlim(0, 10)
       (0.0, 10.0)
       >>> format_radial_axis(ax, "wind speed [m/s]", scale_angle=45)
    """
    if scale_angle is not None:
        ax.set_rlabel_position(scale_angle)
    ha = "right" if ax.get_rlabel_position() > 180 else "left"
    ax.text(np.deg2rad(ax.get_rlabel_position()), max(ax.get_yticks()), x, ha=ha)
    # TODO
    # auto.text
    # when xbins is a list, x label is not positioned well
    return None


def polarPlot(
    data: pd.DataFrame,
    param: str,
    x: str = "ws",
    wd: str = "wd",
    statistic: str = "mean",
    units: str | None = None,
    min_bin: int = 1,
    xbins: int = 30,
    scale_angle: float | None = None,
    ax: PolarAxes | None = None,
) -> plt.Axes:
    """
    Plot polar contour of data.

    Parameters
    ----------
    data : pd.DataFrame
        Data to plot.
    param : str
        Parameter to plot.
    x : str, optional
        Variable to bin in the radial axis. Defaults to 'ws'.
    wd : str, optional
        Variable to bin in the angular axis. Defaults to 'wd'.
    statistic : str, optional
        Statistic to plot. Defaults to 'mean'.
    units : str | None, optional
        Units of the parameter for the colorbar label. Defaults to None (no
        units in the label).
    min_bin : int, optional
        Minimum count in each bin to plot. Defaults to 1.
    xbins : int, optional
        Number of bin edges in the radial axis (``xbins - 1`` bins), or explicit
        edges; see :func:`lair.air.bin_polar`. Defaults to 30.
    scale_angle : float | None, optional
        Angle to position the radial axis label. Defaults to None.
    ax : PolarAxes | None, optional
        Polar axis to plot on, turned to have North at the top and angles
        running clockwise. Defaults to None: a new one from
        :func:`create_polar_ax`.

    Returns
    -------
    plt.Axes
        Axis with the plot

    See Also
    --------
    lair.air.bin_polar : Bins the data by wind direction and speed.
    polarFreq : How often the winds fall in each bin, not a value by wind.
    create_polar_ax : The axis it draws on.

    Examples
    --------
    .. plot::

       >>> import numpy as np
       >>> import pandas as pd
       >>> from lair.plotter import polarPlot
       >>> rng = np.random.default_rng(0)
       >>> n = 20000
       >>> data = pd.DataFrame(
       ...     {
       ...         "ws": rng.gamma(2.0, 1.5, n),  # wind speed [m/s]
       ...         "wd": rng.uniform(0, 360, n),  # wind direction [degrees]
       ...     }
       ... )
       >>> data["CH4"] = (
       ...     2000
       ...     + 30 * data["ws"] * (1 + np.cos(np.radians(data["wd"] - 90)))
       ...     + rng.normal(0, 20, n)
       ... )
       >>> ax = polarPlot(data, "CH4", units="ppb", min_bin=10)
    """
    from lair.air import bin_polar, circularize_radial_data, sector_radians

    binned_data = bin_polar(data, x=x, wd=wd, xbins=xbins)

    agg = (
        binned_data[[param, "radian_bin", "x_bin"]]
        # observed=False keeps empty speed bins in the grid (pandas 3 defaults
        # to True, which would drop them before the unstack)
        .groupby(["radian_bin", "x_bin"], observed=False)
        .agg([statistic, "count"])[param]
        .unstack()
    )

    # Filter by count in each bin
    bins_n = agg["count"]
    agg = cast(pd.DataFrame, agg[statistic]).where(bins_n >= min_bin)

    # Keep all 16 direction sectors (empty ones as NaN) so the grid is evenly
    # spaced and circularize_radial_data closes it at N, not mid-circle
    agg = agg.reindex(sector_radians())

    theta, r, c = circularize_radial_data(agg)

    if ax is None:
        ax = create_polar_ax()
    else:
        _north_up(ax)

    p = ax.contourf(theta, r, c, cmap="YlOrRd")
    cb = cast(Figure, ax.get_figure()).colorbar(
        p,
        ax=ax,
        pad=0.07,
        label=_with_units(f"{statistic.capitalize()} {param}", units),
    )
    # Keep the colorbar on the axes so callers can adjust it
    ax.colorbar = cb  # pyrefly: ignore[missing-attribute]

    format_radial_axis(ax, x, scale_angle)

    return ax


def polarFreq(
    data: pd.DataFrame,
    x: str = "ws",
    wd: str = "wd",
    xbins: int = 30,
    scale_angle: float | None = None,
    ax: PolarAxes | None = None,
) -> plt.Axes:
    """
    Plot the contoured frequency of the data.

    The colorbar is the percent of all the samples that fall in each bin of
    direction and ``x``, so the bins add up to 100; empty bins are blank.

    Parameters
    ----------
    data : pd.DataFrame
        Data to plot.
    x : str, optional
        Variable to bin in the radial axis. Defaults to 'ws'.
    wd : str, optional
        Variable to bin in the angular axis. Defaults to 'wd'.
    xbins : int, optional
        Number of bin edges in the radial axis (``xbins - 1`` bins), or explicit
        edges; see :func:`lair.air.bin_polar`. Defaults to 30.
    scale_angle : float | None, optional
        Angle to position the radial axis label. Defaults to None.
    ax : PolarAxes | None, optional
        Polar axis to plot on, turned to have North at the top and angles
        running clockwise. Defaults to None: a new one from
        :func:`create_polar_ax`.

    Returns
    -------
    plt.Axes
        Axis with the plot

    See Also
    --------
    lair.air.bin_polar : Bins the data by wind direction and speed.
    polarPlot : A statistic of a variable (its mean, say) in each bin, not the count.
    create_polar_ax : The axis it draws on.

    Examples
    --------
    .. plot::

       >>> import numpy as np
       >>> import pandas as pd
       >>> from lair.plotter import polarFreq
       >>> rng = np.random.default_rng(0)
       >>> n = 20000
       >>> data = pd.DataFrame(
       ...     {
       ...         "ws": rng.gamma(2.0, 1.5, n),  # wind speed [m/s]
       ...         "wd": rng.uniform(0, 360, n),  # wind direction [degrees]
       ...     }
       ... )
       >>> data["CH4"] = (
       ...     2.0
       ...     + 0.03 * data["ws"] * (1 + np.cos(np.radians(data["wd"] - 90)))
       ...     + rng.normal(0, 0.02, n)
       ... )
       >>> ax = polarFreq(data)
    """
    from lair.air import bin_polar, circularize_radial_data, sector_radians

    binned_data = bin_polar(data, x=x, wd=wd, xbins=xbins)

    # observed=False keeps empty speed bins in the grid (count 0); pandas 3
    # defaults to True, which would drop them before the unstack
    counts = (
        binned_data.groupby(["radian_bin", "x_bin"], observed=False).size().unstack()
    )
    # Keep all 16 direction sectors (empty ones count 0) so the grid is evenly
    # spaced and circularize_radial_data closes it at N, not mid-circle
    counts = counts.reindex(sector_radians(), fill_value=0)

    # Convert to percent of all the samples before circularize_radial_data repeats
    # the north row to close the circle, so north is counted once. nansum guards
    # against a NaN in the grid, which would make a plain sum NaN.
    percent = counts / np.nansum(counts.to_numpy()) * 100

    theta, r, c = circularize_radial_data(percent)

    # Set empty bins (0) to nan
    c[c == 0] = np.nan

    if ax is None:
        ax = create_polar_ax()
    else:
        _north_up(ax)

    p = ax.contourf(theta, r, c, cmap="binary")
    cast(Figure, ax.get_figure()).colorbar(p, ax=ax, pad=0.07, label="Frequency [%]")

    format_radial_axis(ax, x, scale_angle)

    return ax


def windvectorPlot(
    data: pd.DataFrame,
    wd: str = "wd",
    ws: str = "ws",
    ax: plt.Axes | None = None,
    unit_length: bool = False,
    **kwargs,
) -> plt.Axes:
    """
    Plot wind vectors.

    Parameters
    ----------
    data : pd.DataFrame
        Data to plot.
    wd : str, optional
        Wind direction variable. Defaults to 'wd'.
    ws : str, optional
        Wind speed variable. Defaults to 'ws'.
    ax : plt.Axes | None, optional
        Axis to plot on. Defaults to None.
    unit_length : bool, optional
        Normalize vectors to unit length. Defaults to False.
    **kwargs
        Additional arguments to pass to plt.quiver.

    Returns
    -------
    plt.Axes
        Axis with the plot

    See Also
    --------
    lair.air.wind_components : The u and v of a wind speed and direction.
    polarPlot : The same wind data as a function of direction.

    Examples
    --------
    Winds turning from north-westerly to southerly over six hours, drawn at
    their speed:

    .. plot::

       >>> import pandas as pd
       >>> from lair.plotter import windvectorPlot
       >>> times = pd.date_range("2024-01-15 00:00", periods=6, freq="1h")
       >>> winds = pd.DataFrame(
       ...     {"wd": [315, 300, 270, 240, 210, 180], "ws": [2, 3, 4, 3, 2, 1]},
       ...     index=times,
       ... )
       >>> ax = windvectorPlot(winds)
    """
    from lair.air import wind_components

    if ax is None:
        fig, ax = plt.subplots()

    u, v = wind_components(data[ws], data[wd])

    if unit_length:
        # Normalize vectors to unit length
        u = u / data[ws]
        v = v / data[ws]

    # Plot wind vectors
    ax.quiver(data.index, data[ws], u, v, **kwargs)
    cast(Figure, ax.get_figure()).autofmt_xdate()

    return ax


# ----- MAPS ----- #


def add_lat_ticks(
    ax: plt.Axes, ylims: list[float], labelsize: int | None = None, more_ticks: int = 0
) -> None:
    """
    Add latitude ticks to the map.

    Parameters
    ----------
    ax : plt.Axes
        Axes object
    ylims : list[float]
        Latitude limits
    labelsize : int, optional
        Font size of the labels, by default None
    more_ticks : int, optional
        Number of additional ticks, by default 0

    Returns
    -------
    None

    See Also
    --------
    add_latlon_ticks : Both axes at once.
    """
    ccrs = import_optional_dependency("cartopy.crs")
    ticker = import_optional_dependency("cartopy.mpl.ticker")
    fig = cast(Figure, ax.figure)
    # One tick per inch of axis height (independent of dpi)
    bins = int(fig.get_size_inches()[1]) + 1

    y_ticks = ticker.LatitudeLocator(nbins=bins + more_ticks, prune="both").tick_values(
        ylims[0], ylims[1]
    )

    ax.set_yticks(y_ticks, crs=ccrs.PlateCarree())
    ax.yaxis.tick_left()
    ax.yaxis.set_major_formatter(ticker.LatitudeFormatter())

    if labelsize is not None:
        ax.tick_params(axis="y", labelsize=labelsize)

    return None


def add_lon_ticks(
    ax: plt.Axes,
    xlims: list[float],
    rotation: int = 0,
    labelsize: int | None = None,
    more_ticks: int = 0,
) -> None:
    """
    Add longitude ticks to the map.

    Parameters
    ----------
    ax : plt.Axes
        Axes object
    xlims : list[float]
        Longitude limits
    rotation : int, optional
        Rotation of the labels, by default 0
    labelsize : int, optional
        Font size of the labels, by default None
    more_ticks : int, optional
        Number of additional ticks, by default 0

    Returns
    -------
    None

    See Also
    --------
    add_latlon_ticks : Both axes at once.
    """
    ccrs = import_optional_dependency("cartopy.crs")
    ticker = import_optional_dependency("cartopy.mpl.ticker")
    fig = cast(Figure, ax.figure)
    # One tick per inch of axis width (independent of dpi)
    bins = int(fig.get_size_inches()[0]) + 1

    x_ticks = ticker.LongitudeLocator(
        nbins=bins + more_ticks, prune="both"
    ).tick_values(xlims[0], xlims[1])

    ax.set_xticks(x_ticks, crs=ccrs.PlateCarree())
    ax.xaxis.tick_bottom()
    ax.xaxis.set_major_formatter(ticker.LongitudeFormatter())

    if rotation != 0:
        ax.set_xticklabels(
            ax.get_xticklabels(), rotation=rotation, ha="right", rotation_mode="anchor"
        )

    if labelsize is not None:
        ax.tick_params(axis="x", labelsize=labelsize)

    return None


def add_latlon_ticks(
    ax: plt.Axes,
    extent: list[float],
    x_rotation: int = 0,
    labelsize: int | None = None,
    more_lon_ticks: int = 0,
    more_lat_ticks: int = 0,
) -> None:
    """
    Add latitude and longitude ticks to the map.

    Parameters
    ----------
    ax : plt.Axes
        Axes object
    extent : list[float]
        Extent of the map. [minx, maxx, miny, maxy]
    x_rotation : int, optional
        Rotation of the longitude labels, by default 0
    labelsize : int, optional
        Font size of the labels, by default None
    more_lon_ticks : int, optional
        Number of additional longitude ticks, by default 0
    more_lat_ticks : int, optional
        Number of additional latitude ticks, by default 0

    Returns
    -------
    None

    See Also
    --------
    add_lat_ticks : The latitude ticks alone.
    add_lon_ticks : The longitude ticks alone.

    Examples
    --------
    Ticks about one per inch, on a map of the Salt Lake Valley
    (:doc:`/examples/maps` draws one)::

        extent = [-112.3, -111.7, 40.4, 41.0]
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        add_latlon_ticks(ax, extent, x_rotation=45)
    """
    xlims, ylims = extent[:2], extent[2:]

    add_lat_ticks(ax, ylims, labelsize=labelsize, more_ticks=more_lat_ticks)

    add_lon_ticks(
        ax, xlims, rotation=x_rotation, labelsize=labelsize, more_ticks=more_lon_ticks
    )

    return None


def add_locator_map(
    ax: GeoAxes,
    main_extent: list[float] | tuple[float, float, float, float],
    main_extent_crs: ccrs.CRS,
    locator_extent: list[float] | tuple[float, float, float, float] | None = None,
    bounds: tuple[float, float, float, float] = (0.7, 0.7, 0.29, 0.29),
    locator_crs: ccrs.Projection | None = None,
    color: str = "red",
    linewidth: float = 2,
    zorder: int = 8,
    scale: str = "50m",
    fill: bool = False,
) -> GeoAxes:
    """
    Add a small locator map inside a map that shows where the main map is.

    The locator map is an inset of ``ax``, placed by ``bounds`` as a fraction of
    the main axes. It shows land, ocean and state boundaries (Natural Earth,
    1:50 million by default) and the extent of the main map as an outline, or
    filled with ``fill=True``. By default it shows the area around the main
    map, centered on it, in the upper right corner.

    Parameters
    ----------
    ax : cartopy.mpl.geoaxes.GeoAxes
        The main map's axes, to add the locator map to
    main_extent : list[float]
        Extent of the main map, ``[minx, maxx, miny, maxy]``, in
        ``main_extent_crs``
    main_extent_crs : ccrs.CRS
        CRS of the main extent
    locator_extent : list[float], optional
        Extent of the locator map, ``[west, east, south, north]`` in degrees
        of longitude and latitude, by default the main extent's center with
        five times its width and height, clipped to the globe
    bounds : tuple[left, bottom, width, height], optional
        Position of the locator map as fractions (0 to 1) of ``ax``, as for
        ``Axes.inset_axes``, by default the upper right corner,
        ``(0.7, 0.7, 0.29, 0.29)``
    locator_crs : ccrs.Projection, optional
        Projection of the locator map, by default an Albers equal-area
        projection centered on the longitude of the main extent's center
    color : str, optional
        Color of the main-extent box drawn on the locator map (its outline, and
        its fill when ``fill=True``), by default ``"red"``
    linewidth : float, optional
        Line width of the main-extent outline, by default 2
    zorder : int, optional
        Zorder of the locator map, by default 8, above the main map's layers
    scale : str, optional
        Natural Earth scale of the ocean, land and state features: ``"10m"``,
        ``"50m"`` or ``"110m"`` (1:10, 1:50 and 1:110 million), by default
        ``"50m"``. A coarser scale is smaller to download and faster to draw.
    fill : bool, optional
        Fill the main-extent box with ``color``, by default False (outline
        only)

    Returns
    -------
    cartopy.mpl.geoaxes.GeoAxes
        Axes object of the locator map

    See Also
    --------
    lair.geo.plot_grid : Draws a grid's cells on the main map.
    add_latlon_ticks : Labels the main map's ticks in degrees.

    Notes
    -----
    Cartopy downloads the Natural Earth features the first time it draws them
    (the internet is needed), and caches them.

    Examples
    --------
    A locator map of the area around the main map in the upper right corner of
    ``ax``, with the main map's extent outlined in red (:doc:`/examples/maps`
    draws one)::

        main_extent = [-112.2, -111.5, 40.4, 41.0]
        add_locator_map(ax, main_extent, ccrs.PlateCarree())

    A locator map of Utah and its neighbors in the upper left corner::

        add_locator_map(
            ax,
            main_extent,
            ccrs.PlateCarree(),
            locator_extent=[-117, -106, 35, 43],
            bounds=(0.02, 0.7, 0.29, 0.29),
            locator_crs=ccrs.PlateCarree(),
        )

    The main map's extent as a filled red box, on the coarser 110 million
    scale::

        add_locator_map(ax, main_extent, ccrs.PlateCarree(), fill=True, scale="110m")
    """
    ccrs = import_optional_dependency("cartopy.crs")
    cfeature = import_optional_dependency("cartopy.feature")
    box = import_optional_dependency("shapely").box

    minx, maxx, miny, maxy = main_extent
    corners = ccrs.PlateCarree().transform_points(
        main_extent_crs,
        np.array([minx, maxx, minx, maxx]),
        np.array([miny, miny, maxy, maxy]),
    )[:, :2]
    (west, south), (east, north) = corners.min(axis=0), corners.max(axis=0)
    # shortcut: a main extent across the antimeridian gets a world-wide locator
    center_lon, center_lat = (west + east) / 2, (south + north) / 2
    if locator_extent is None:
        half_width, half_height = 2.5 * (east - west), 2.5 * (north - south)
        locator_extent = (
            max(center_lon - half_width, -180),
            min(center_lon + half_width, 180),
            max(center_lat - half_height, -90),
            min(center_lat + half_height, 90),
        )
    if locator_crs is None:
        locator_crs = ccrs.AlbersEqualArea(central_longitude=center_lon)

    locator_ax: GeoAxes = ax.inset_axes(bounds, projection=locator_crs, zorder=zorder)
    locator_ax.set_extent(locator_extent, crs=ccrs.PlateCarree())

    locator_ax.add_feature(cfeature.OCEAN.with_scale(scale))
    locator_ax.add_feature(cfeature.LAND.with_scale(scale))
    locator_ax.add_feature(cfeature.STATES.with_scale(scale), linewidth=0.8)

    main_poly = box(minx, miny, maxx, maxy)

    locator_ax.add_geometries(
        [main_poly],
        crs=main_extent_crs,
        facecolor=color if fill else "none",
        edgecolor=color,
        linewidth=linewidth,
    )

    return locator_ax

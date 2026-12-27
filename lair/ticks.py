"""
Tick labels for axes and colorbars.

:func:`log10formatter` labels log10 values as powers of ten. On a cartopy map,
:func:`add_latlon_ticks` (or :func:`add_lat_ticks`, :func:`add_lon_ticks`)
places about one tick per inch of each map axis and labels them in degrees.
These helpers need the ``geo`` extra (see :ref:`optional-dependencies`), imported
when they are called. Colormaps are in :mod:`lair.colors`, maps in :mod:`lair.geo`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from lair._optional import import_optional_dependency

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure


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
       >>> from lair.ticks import log10formatter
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
    fig = cast("Figure", ax.figure)
    # One tick per inch of axis height (independent of dpi)
    bins = int(fig.get_size_inches()[1] * ax.get_position().height) + 1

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
    fig = cast("Figure", ax.figure)
    # One tick per inch of axis width (independent of dpi)
    bins = int(fig.get_size_inches()[0] * ax.get_position().width) + 1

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
    (:doc:`/tutorials/maps` draws one)::

        extent = [-112.3, -111.7, 40.4, 41.0]
        ax.set_extent(extent, crs=PC)
        add_latlon_ticks(ax, extent, x_rotation=45)
    """
    xlims, ylims = extent[:2], extent[2:]

    add_lat_ticks(ax, ylims, labelsize=labelsize, more_ticks=more_lat_ticks)

    add_lon_ticks(
        ax, xlims, rotation=x_rotation, labelsize=labelsize, more_ticks=more_lon_ticks
    )

    return None

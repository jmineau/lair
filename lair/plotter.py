"""
A colorbar formatter and NCL colormaps.

:func:`log10formatter` labels a colorbar of log10 values as powers of ten, and
:func:`NCL_cmap` builds a colormap from one of NCL's color tables. Maps are in
:mod:`lair.geo`, diurnal and seasonal cycles in :mod:`lair.clock`, polar and
wind plots in :mod:`lair.air`.
"""

import matplotlib.colors as mcolors
import pandas as pd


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
    matplotlib.colors.LinearSegmentedColormap.from_list : Builds the colormap.

    Examples
    --------
    Needs the internet:

    >>> from lair.plotter import NCL_cmap
    >>> cmap = NCL_cmap("WhiteBlueGreenYellowRed")  # doctest: +SKIP
    """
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

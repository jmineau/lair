"""
Colormaps, season colors and a colorbar tick formatter.

Colormaps cut from matplotlib's (:func:`truncate_colormap`, :func:`terrain_cmap`)
or read from NCL's tables (:func:`NCL_cmap`), the colors of the four seasons
(:data:`SEASON_COLORS`), and powers-of-ten tick labels (:func:`log10formatter`).
Maps are in :mod:`lair.geo`, diurnal and seasonal cycles in :mod:`lair.clock`,
polar and wind plots in :mod:`lair.air`.
"""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

#: Season colors (ColorBrewer Dark2) used for all season-keyed plots, such as
#: :func:`lair.clock.seasonalPlot`: a color for each of ``"DJF"``, ``"MAM"``,
#: ``"JJA"`` and ``"SON"``.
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
       >>> from lair.colors import log10formatter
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
       >>> from lair.colors import truncate_colormap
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

    >>> from lair.colors import NCL_cmap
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
       >>> from lair.colors import terrain_cmap
       >>> gradient = np.linspace(0, 1, 256).reshape(1, -1)
       >>> fig, ax = plt.subplots(figsize=(6, 0.6))
       >>> mesh = ax.imshow(gradient, aspect="auto", cmap=terrain_cmap())
       >>> ax.set_axis_off()
    """
    return truncate_colormap("terrain", minval=minval, maxval=maxval, n=n)

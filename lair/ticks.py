"""
Tick labels for axes and colorbars.

:func:`log10formatter` labels log10 values as powers of ten. Colormaps are in
:mod:`lair.colors`, maps in :mod:`lair.geo`.
"""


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

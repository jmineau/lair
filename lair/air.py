"""
Winds and polar binning.

:func:`wind_components` and :func:`wind_direction` convert between a wind's
speed and direction (the direction it blows from, in degrees clockwise from
north) and its u and v components (:class:`lair.hrrr.Winds` turns HRRR's
grid-relative components earth-relative). :func:`bin_polar` and its
helpers bin data by wind direction into the 16 compass sectors of
:data:`WIND_SECTORS`, for the polar plots :func:`polarPlot` and
:func:`polarFreq`. :func:`windvectorPlot` draws wind vectors over time.
"""

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.projections.polar import PolarAxes

# %% Polar

#: The 16 compass sectors used by :func:`bin_polar`, in degrees clockwise from N:
#: ``WIND_SECTORS["ESE"]`` is 112.5. :func:`sector_radians` gives them in radians.
WIND_SECTORS = {
    "N": 0.0,
    "NNE": 22.5,
    "NE": 45.0,
    "ENE": 67.5,
    "E": 90.0,
    "ESE": 112.5,
    "SE": 135.0,
    "SSE": 157.5,
    "S": 180.0,
    "SSW": 202.5,
    "SW": 225.0,
    "WSW": 247.5,
    "W": 270.0,
    "WNW": 292.5,
    "NW": 315.0,
    "NNW": 337.5,
}


def bin_polar(
    data: pd.DataFrame,
    x: str = "ws",
    wd: str = "wd",
    xbins: int | ArrayLike = 30,
) -> pd.DataFrame:
    """
    Bin data into polar coordinates.

    Parameters
    ----------
    data : pd.DataFrame
        Data to bin.
    x : str, optional
        Variable to bin. Default is 'ws'.
    wd : str, optional
        Wind direction column name. Default is 'wd'.
    xbins : int | array-like, optional
        Bin edges for x. An int is the number of evenly spaced edges from the
        minimum to the maximum of x (so ``xbins - 1`` bins); a 1-D array-like
        (list, tuple, range or array) gives the edges explicitly. Default is 30.

    Returns
    -------
    pd.DataFrame
        A copy of ``data`` with binned wind direction and speed added as
        ``wd_bin`` (compass sector), ``radian_bin`` and ``x_bin``. The
        caller's frame is not modified.

    Raises
    ------
    ValueError
        If ``xbins`` is neither an int nor a 1-D array-like of edges, or if it
        is an int and ``x`` has no range (every value equal, or none present),
        so there are no distinct edges to put between its minimum and maximum.

    See Also
    --------
    WIND_SECTORS : The sectors.
    sector_radians : The sectors in radians, the ``radian_bin`` values.
    circularize_radial_data : Closes the circle of the aggregated bins for a plot.
    polarPlot : Draws the binned data.

    Examples
    --------
    A wind at 350 and one at 10 degrees are both in the N sector; the speed is
    put in the bin whose upper edge is given:

    >>> import pandas as pd
    >>> from lair.air import bin_polar
    >>> df = pd.DataFrame({"ws": [1.0, 2.5, 4.0], "wd": [350.0, 10.0, 95.0]})
    >>> binned = bin_polar(df, xbins=[0, 2, 4])
    >>> binned[["wd_bin", "x_bin"]].astype(str)
      wd_bin x_bin
    0      N     2
    1      N     4
    2      E     4
    """
    data = data.copy()
    directions = WIND_SECTORS

    wd_bins = np.linspace(0, 360, 17) + 11.25
    wd_bins = np.insert(wd_bins, 0, -0.1)
    # The last interval (348.75-360) wraps round to N. pd.cut only accepts a
    # repeated label for an unordered result, so restore the compass order after.
    labels = [*directions, "N"]
    # pandas-stubs has no pd.cut overload for these argument types
    wd_bin = pd.cut(data[wd], wd_bins, labels=labels, ordered=False)  # pyrefly: ignore[no-matching-overload]
    data["wd_bin"] = wd_bin.cat.reorder_categories(list(directions), ordered=True)

    # Missing (or out of range) directions have no sector and map to NaN
    degrees = data["wd_bin"].astype(object).map(directions).astype(float)
    data["radian_bin"] = np.deg2rad(degrees)

    # Bin x (speed); Series.min/max skip NaN, the builtins do not
    if isinstance(xbins, (int, np.integer)):
        x_min, x_max = data[x].min(), data[x].max()
        if not x_min < x_max:
            raise ValueError(
                f"Cannot make {xbins} evenly spaced edges for '{x}': its values do "
                f"not vary (minimum {x_min}, maximum {x_max}). Pass explicit edges."
            )
        x_bins = np.linspace(x_min, x_max, xbins)
    elif np.ndim(xbins) == 1:
        x_bins = np.asarray(xbins)
    else:
        raise ValueError("Invalid xbins")
    # pyrefly: ignore[no-matching-overload]
    data["x_bin"] = pd.cut(
        data[x],
        x_bins,
        labels=x_bins[1:],
        include_lowest=True,
    )

    return data


def sector_radians() -> np.ndarray:
    """
    Radian values of the 16 direction sectors (``radian_bin`` of :func:`bin_polar`).

    Returns
    -------
    np.ndarray
        N, NNE, ..., NNW in radians clockwise from N.

    See Also
    --------
    WIND_SECTORS : The same sectors in degrees.
    bin_polar : Puts each wind in one of them.

    Examples
    --------
    >>> from lair.air import sector_radians
    >>> sector_radians().round(3)[:4]
    array([0.   , 0.393, 0.785, 1.178])
    """
    return np.deg2rad(np.array(list(WIND_SECTORS.values())))


def circularize_radial_data(agg: pd.DataFrame):
    """
    Circularize radial data for polar plots.

    The rows must be evenly spaced in theta and cover the full circle (e.g.
    all 16 sectors of :func:`sector_radians`); the first row is repeated one
    step past the last to close the circle.

    Parameters
    ----------
    agg : pd.DataFrame
        Aggregated data. Index is theta, columns are r.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Theta, r, and c for polar

    See Also
    --------
    bin_polar : Bins the data the aggregate comes from.
    sector_radians : The theta values of the 16 sectors.
    polarPlot : Does this for a contour plot.

    Examples
    --------
    One value per sector (rows) and per speed (columns): the result has one more
    row, a copy of the first, so the plotted contour closes:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from lair.air import circularize_radial_data, sector_radians
    >>> agg = pd.DataFrame(
    ...     np.arange(32).reshape(16, 2), index=sector_radians(), columns=[2.0, 4.0]
    ... )
    >>> theta, r, c = circularize_radial_data(agg)
    >>> c.shape
    (17, 2)
    >>> bool((c[-1] == c[0]).all())
    True
    """
    theta = agg.index.values
    dtheta = np.diff(theta).mean()
    theta = np.concatenate((theta, theta[-1:] + dtheta))

    r = agg.columns.values
    r, theta = np.meshgrid(r, theta)

    c = agg.values
    c = np.concatenate((c, c[0:1, :]), axis=0)

    return theta, r, c


def _with_units(name: str, units: str | None) -> str:
    """Return ``name [units]``, or ``name`` when ``units`` is None."""
    return name if units is None else f"{name} [{units}]"


def create_polar_ax() -> "PolarAxes":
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

       >>> from lair.air import create_polar_ax
       >>> ax = create_polar_ax()
       >>> ax.set_rlim(0, 10)
       (0.0, 10.0)
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax = cast("PolarAxes", ax)
    _north_up(ax)

    return ax


def _north_up(ax: "PolarAxes") -> None:
    """Put North at the top of ``ax``, angles running clockwise."""
    ax.set_theta_direction(-1)
    ax.set_theta_zero_location("N")
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2], ["N", "E", "S", "W"])


def format_radial_axis(ax: "PolarAxes", x: str, scale_angle: float | None) -> None:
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

       >>> from lair.air import create_polar_ax, format_radial_axis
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
    xbins: int | ArrayLike = 30,
    scale_angle: float | None = None,
    ax: "PolarAxes | None" = None,
) -> "plt.Axes":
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
    xbins : int | array-like, optional
        Number of bin edges in the radial axis (``xbins - 1`` bins), or explicit
        edges; see :func:`bin_polar`. Defaults to 30.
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
    bin_polar : Bins the data by wind direction and speed.
    polarFreq : How often the winds fall in each bin, not a value by wind.
    create_polar_ax : The axis it draws on.

    Examples
    --------
    .. plot::

       >>> import numpy as np
       >>> import pandas as pd
       >>> from lair.air import polarPlot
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
    cb = cast("Figure", ax.get_figure()).colorbar(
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
    xbins: int | ArrayLike = 30,
    scale_angle: float | None = None,
    ax: "PolarAxes | None" = None,
) -> "plt.Axes":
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
    xbins : int | array-like, optional
        Number of bin edges in the radial axis (``xbins - 1`` bins), or explicit
        edges; see :func:`bin_polar`. Defaults to 30.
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
    bin_polar : Bins the data by wind direction and speed.
    polarPlot : A statistic of a variable (its mean, say) in each bin, not the count.
    create_polar_ax : The axis it draws on.

    Examples
    --------
    .. plot::

       >>> import numpy as np
       >>> import pandas as pd
       >>> from lair.air import polarFreq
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
    cb = cast("Figure", ax.get_figure()).colorbar(
        p, ax=ax, pad=0.07, label="Frequency [%]"
    )
    # Keep the colorbar on the axes, as polarPlot does
    ax.colorbar = cb  # pyrefly: ignore[missing-attribute]

    format_radial_axis(ax, x, scale_angle)

    return ax


# %% Wind


def wind_components(speed, wind_direction) -> tuple[Any, Any]:
    """
    Calculate the u and v components of the wind.

    Parameters
    ----------
    speed : float
        Wind speed in m/s.

    wind_direction : float
        Wind direction in degrees clockwise from North (specified as blowing from).

    Returns
    -------
    tuple[float, float]
        u and v components of the wind.

    See Also
    --------
    wind_direction : The direction from the components.

    Examples
    --------
    A west wind (blowing from 270 degrees) at 10 m/s blows toward the east,
    so u is positive:

    >>> from lair.air import wind_components
    >>> u, v = wind_components(10.0, 270.0)
    >>> round(float(u), 6), round(float(v), 6)
    (10.0, 0.0)
    """
    u = -speed * np.sin(np.deg2rad(wind_direction))
    v = -speed * np.cos(np.deg2rad(wind_direction))

    return u, v


def wind_direction(u, v):
    """
    Convert u and v components to wind direction.

    Parameters
    ----------
    u : np.array
        u component of wind
    v : np.array
        v component of wind

    Returns
    -------
    np.array
        wind direction in degrees (blowing from), NaN where u = v = 0: a zero
        vector has no direction, and arctan2(0, 0) = 0 would report 270 (west).
        This matters for vector-mean winds, where a dead-calm period averages
        to exactly zero.

    See Also
    --------
    wind_components : The components from a speed and a direction.

    Examples
    --------
    >>> from lair.air import wind_direction
    >>> float(wind_direction(10.0, 0.0))  # blowing toward the east
    270.0
    >>> float(wind_direction(0.0, 0.0))  # calm
    nan
    """
    direction = (270 - np.rad2deg(np.arctan2(v, u))) % 360
    calm = (np.asarray(u) == 0) & (np.asarray(v) == 0)
    # multiply rather than index, so pandas/xarray inputs keep their labels
    return direction * np.where(calm, np.nan, 1.0)


def windvectorPlot(
    data: pd.DataFrame,
    wd: str = "wd",
    ws: str = "ws",
    ax: "plt.Axes | None" = None,
    unit_length: bool = False,
    **kwargs,
) -> "plt.Axes":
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
    wind_components : The u and v of a wind speed and direction.
    polarPlot : The same wind data as a function of direction.

    Examples
    --------
    Winds turning from north-westerly to southerly over six hours, drawn at
    their speed:

    .. plot::

       >>> import pandas as pd
       >>> from lair.air import windvectorPlot
       >>> times = pd.date_range("2024-01-15 00:00", periods=6, freq="1h")
       >>> winds = pd.DataFrame(
       ...     {"wd": [315, 300, 270, 240, 210, 180], "ws": [2, 3, 4, 3, 2, 1]},
       ...     index=times,
       ... )
       >>> ax = windvectorPlot(winds)
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots()

    u, v = wind_components(data[ws], data[wd])

    if unit_length:
        # Normalize vectors to unit length
        u = u / data[ws]
        v = v / data[ws]

    # Plot wind vectors
    ax.quiver(data.index, data[ws], u, v, **kwargs)
    cast("Figure", ax.get_figure()).autofmt_xdate()

    return ax

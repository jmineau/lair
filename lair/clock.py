"""
Times and time zones.

:func:`convert_timezones` moves times between zones (a time without a zone
needs ``fromtz``).
:func:`to_naive_utc` puts times in lair's form: naive UTC.
The remaining functions turn times into decimal years (:func:`dt2decimalDate`),
intervals, and diurnal and seasonal aggregates, which :func:`diurnalPlot` and
:func:`seasonalPlot` draw.
:doc:`/tutorials/clock` shows the time-zone rules and the afternoon mean.
"""

import datetime as dt
import time
from collections.abc import Callable, Sequence
from contextlib import ContextDecorator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

__all__ = [
    "AFTERNOON",
    "SEASONS",
    "Timer",
    "datetime_accessor",
    "regular_times_to_intervals",
    "diurnal",
    "seasonal",
    "diurnalPlot",
    "seasonalPlot",
    "dt2decimalDate",
    "decimalDate2dt",
    "convert_timezones",
    "to_naive_utc",
]

#: The afternoon hours, 12 to 16 local standard time, when the boundary layer is
#: deep and a site sees regional air.
#:
#: Put the data in local time first, then ``index.hour.isin(AFTERNOON)`` selects
#: them (the :doc:`clock example </tutorials/clock>` shows it).
#:
#: .. seealso:: :func:`convert_timezones`, which puts the data in local time.
AFTERNOON = [12, 13, 14, 15, 16]

#: The meteorological season of each month (1 to 12), as ``'DJF'``, ``'MAM'``,
#: ``'JJA'`` or ``'SON'``.
#:
#: :func:`seasonal` labels its groups with these.
#:
#: .. seealso:: :func:`seasonal`, which groups data by these seasons.
SEASONS = {
    1: "DJF",
    2: "DJF",
    3: "MAM",
    4: "MAM",
    5: "MAM",
    6: "JJA",
    7: "JJA",
    8: "JJA",
    9: "SON",
    10: "SON",
    11: "SON",
    12: "DJF",
}


@dataclass
class Timer(ContextDecorator):
    """
    Time your code using a class, context manager, or decorator

    https://realpython.com/python-timer

    Parameters
    ----------
    name : str, optional
        A name to add the elapsed times up under, in the class's ``timers``
        dict (shared by every Timer). By default None: not recorded.
    text : str, optional
        The message reported when the timer stops, formatted with the elapsed
        seconds. By default ``"Elapsed time: {:0.4f} seconds"``.
    logger : Callable[[str], None] | None, optional
        The function that reports the message, by default ``print``. None
        reports nothing.

    See Also
    --------
    Timer.start : Start it by hand.
    Timer.stop : Stop it by hand.

    Examples
    --------
    As a context manager:

    >>> from lair.clock import Timer
    >>> with Timer(text="took {:.0f} s"):
    ...     total = sum(range(1000))
    took 0 s

    By hand, without a report:

    >>> timer = Timer(logger=None)
    >>> timer.start()
    >>> elapsed = timer.stop()
    >>> elapsed >= 0
    True
    """

    timers: ClassVar[dict[str, float]] = {}
    name: str | None = None
    text: str = "Elapsed time: {:0.4f} seconds"
    logger: Callable[[str], None] | None = print
    _start_time: float | None = field(default=None, init=False, repr=False)

    class TimerError(Exception):
        """A custom exception used to report errors in use of Timer class"""

        pass

    def __post_init__(self) -> None:
        """Add the timer to the dict of timers."""
        if self.name:
            self.timers.setdefault(self.name, 0)

    def start(self) -> None:
        """
        Start a new timer

        Raises
        ------
        Timer.TimerError
            If the timer is already running.

        See Also
        --------
        Timer.stop : Stop it and report the time.
        """
        if self._start_time is not None:
            raise Timer.TimerError("Timer is running. Use .stop() to stop it")

        self._start_time = time.perf_counter()

    def stop(self) -> float:
        """
        Stop the timer, and report the elapsed time

        Returns
        -------
        float
            The elapsed time, in seconds. It is also added to ``timers`` under
            the timer's ``name``, if it has one.

        Raises
        ------
        Timer.TimerError
            If the timer is not running.

        See Also
        --------
        Timer.start : Start it.
        """
        if self._start_time is None:
            raise Timer.TimerError("Timer is not running. Use .start() to start it")

        # Calculate elapsed time
        elapsed_time = time.perf_counter() - self._start_time
        self._start_time = None

        # Report elapsed time
        if self.logger:
            self.logger(self.text.format(elapsed_time))
        if self.name:
            self.timers[self.name] = self.timers.get(self.name, 0) + elapsed_time

        return elapsed_time

    def reset_timers(self):
        """
        Reset class timers

        Empties ``timers``, the elapsed times of every named Timer.

        See Also
        --------
        Timer.stop : Adds to them.
        """
        # Clear in place: existing Timer instances share this dict
        Timer.timers.clear()

    def __enter__(self) -> "Timer":
        """Start a new timer as a context manager"""
        self.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Stop the context manager timer"""
        self.stop()


def datetime_accessor(obj, accessor="dt"):
    """
    Return the datetime accessor of the object.

    A Series of times has its datetime methods under ``.dt``; a DatetimeIndex
    has them itself. This returns whichever ``obj`` has, so code can call
    ``tz_localize`` and the rest on either.

    Parameters
    ----------
    obj : pd.Series | pd.DatetimeIndex | Any
        The times.
    accessor : str, optional
        The name of the accessor, by default ``'dt'``.

    Returns
    -------
    Any
        ``obj.dt`` if ``obj`` has it, else ``obj``.

    See Also
    --------
    convert_timezones : Uses it for a Series or an index.

    Examples
    --------
    >>> import pandas as pd
    >>> from lair.clock import datetime_accessor
    >>> times = pd.Series(pd.date_range("2024-01-01", periods=2, freq="h"))
    >>> type(datetime_accessor(times)).__name__
    'DatetimeProperties'
    >>> type(datetime_accessor(pd.DatetimeIndex(times))).__name__
    'DatetimeIndex'
    """
    if hasattr(obj, accessor):
        return getattr(obj, accessor)
    return obj


def to_naive_utc(t):
    """
    Convert times to naive UTC, lair's form of a time.

    A time with a time zone is converted to UTC and the zone dropped; a time
    without one is taken as UTC (the :ref:`UTC rule <utc-rule>`) and kept.

    Parameters
    ----------
    t : str | dt.datetime | pd.Timestamp | list | pd.DatetimeIndex | pd.Series
        A single time, or many: anything ``pd.to_datetime`` reads. A list may
        mix zones.

    Returns
    -------
    pd.Timestamp | pd.DatetimeIndex | pd.Series
        The times in naive UTC: a ``pd.Timestamp`` for a single time, a
        ``pd.Series`` for a Series, and a ``pd.DatetimeIndex`` otherwise.

    See Also
    --------
    convert_timezones : Converts between any two zones.

    Examples
    --------
    >>> import pandas as pd
    >>> from lair.clock import to_naive_utc
    >>> to_naive_utc(pd.Timestamp("2024-07-15 12:00", tz="America/Denver"))
    Timestamp('2024-07-15 18:00:00')
    >>> to_naive_utc("2024-07-15 18:00")
    Timestamp('2024-07-15 18:00:00')
    """
    t = pd.to_datetime(t, utc=True)
    return t.dt.tz_localize(None) if isinstance(t, pd.Series) else t.tz_localize(None)


def regular_times_to_intervals(
    times,
    time_step="monthly",
    closed: Literal["left", "right", "both", "neither"] = "left",
) -> pd.IntervalIndex:
    """
    Convert an array of regular times to intervals of the specified length.

    Parameters
    ----------
    times : np.array
        A numpy array of datetime64 values indicating the start of each interval.
    time_step : str, optional
        The interval step ('hourly', 'daily', 'monthly', 'annual').
        Determines the length of each interval. Default is 'monthly'.
    closed : str, optional
        Defines if the interval is closed on the 'left', 'right', 'both', or 'neither'. Default is 'left'.

    Returns
    -------
    pd.IntervalIndex
        An index with intervals covering the specified time range.

    Raises
    ------
    ValueError
        If `time_step` is not one of 'hourly', 'daily', 'monthly', or 'annual'.

    See Also
    --------
    pandas.interval_range : Intervals of one length between a start and an end.

    Examples
    --------
    >>> import pandas as pd
    >>> from lair.clock import regular_times_to_intervals
    >>> months = pd.date_range("2024-01-01", periods=2, freq="MS")
    >>> intervals = regular_times_to_intervals(months)
    >>> [str(interval) for interval in intervals]
    ['[2024-01-01 00:00:00, 2024-02-01 00:00:00)', '[2024-02-01 00:00:00, 2024-03-01 00:00:00)']
    """
    # Convert the numpy array to pandas DatetimeIndex
    start_times = pd.to_datetime(times)

    # Define a dictionary mapping time_step to DateOffset
    offsets = {
        "hourly": pd.offsets.DateOffset(hours=1),
        "daily": pd.offsets.DateOffset(days=1),
        "monthly": pd.offsets.DateOffset(months=1),
        "annual": pd.offsets.DateOffset(years=1),
    }

    # Get the offset from the dictionary or raise an error if the time_step is invalid
    if time_step not in offsets:
        raise ValueError("time_step must be 'hourly', 'daily', 'monthly', or 'annual'")
    offset = offsets[time_step]

    # Calculate the end times for each interval
    stop_times = start_times + offset

    # Create the IntervalIndex with specified closure
    intervals = pd.IntervalIndex.from_arrays(start_times, stop_times, closed=closed)
    return intervals


# ----- Time Aggregation ----- #


def diurnal(
    data: pd.DataFrame,
    freq: str = "1h",
    statistic: str | list[str] = "mean",
    method: Literal["floor", "ceil", "round"] = "floor",
):
    """
    Aggregate the data to the specified frequency and compute the statistic for each group.

    Parameters
    ----------
    data : pd.DataFrame
        The data to aggregate. Panda DataFrame with a DateTimeIndex.
    freq : str
        The frequency to aggregate the data to. Sub-Daily.
    statistic : str or list of str, optional
        The statistic to compute for each group. Default is 'mean'.
    method : one of 'floor', 'ceil', 'round'
        The method to use to round the index to the nearest freq.

    Returns
    -------
    pd.DataFrame
        The aggregated data, indexed by the time of day.

    See Also
    --------
    seasonal : Aggregates by season and year.
    diurnalPlot : Plots the cycle.

    Examples
    --------
    The mean of two days of hourly data at each hour of the day:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from lair.clock import diurnal
    >>> times = pd.date_range("2024-01-01", periods=48, freq="h")
    >>> data = pd.DataFrame({"ch4": np.arange(48.0)}, index=times)
    >>> diurnal(data).head(2)
               ch4
    00:00:00  12.0
    01:00:00  13.0
    """
    # Wall-clock time of day: rounding a zone-aware index re-localizes it, which
    # raises in the repeated hour when clocks fall back
    resolution = getattr(pd.DatetimeIndex(data.index).tz_localize(None), method)(
        freq
    ).time
    agg = data.groupby(resolution).agg(statistic)

    return agg


def seasonal(data: pd.DataFrame, statistic: str | list[str] = "mean") -> pd.DataFrame:
    """
    Aggregate data by season and year.

    Seasons are DJF, MAM, JJA and SON. DJF is labeled by the year of its
    January and February: DJF 2024 is Dec 2023 + Jan 2024 + Feb 2024 (December
    rows count towards the next year). The other seasons keep their calendar
    year.

    Partial seasons at the edges of the data are kept, not dropped. For data
    covering calendar year 2024, DJF 2024 is Jan-Feb 2024 only and DJF 2025 is
    Dec 2024 only.

    Parameters
    ----------
    data : pd.DataFrame
        The data to aggregate. Panda DataFrame with a DateTimeIndex.
    statistic : str, optional
        The statistic to compute for each group. Default is 'mean'.

    Returns
    -------
    pd.DataFrame
        The aggregated data, indexed by (``season``, ``year``).

    See Also
    --------
    SEASONS : The season of each month.
    diurnal : Aggregates by the time of day.
    seasonalPlot : Plots the seasons by year.

    Examples
    --------
    Monthly data for 2024, where each month's value is its number minus one:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from lair.clock import seasonal
    >>> months = pd.date_range("2024-01-01", periods=12, freq="MS")
    >>> seasons = seasonal(pd.DataFrame({"value": np.arange(12.0)}, index=months))
    >>> [f"{season} {year}" for season, year in seasons.index]
    ['DJF 2024', 'MAM 2024', 'JJA 2024', 'SON 2024', 'DJF 2025']
    >>> seasons["value"].tolist()
    [0.5, 3.0, 6.0, 9.0, 11.0]
    """
    # Quarters starting in Dec/Mar/Jun/Sep line up with DJF/MAM/JJA/SON
    df = data.resample("QS-DEC").agg(statistic)  # pyrefly: ignore[no-matching-overload]
    index = pd.DatetimeIndex(df.index)
    season = index.month.map(SEASONS)

    # A DJF bin starts on Dec 1, so its label is the following (Jan/Feb) year
    year = index.year + (index.month == 12)
    return df.set_axis(
        pd.MultiIndex.from_arrays([season, year], names=["season", "year"])
    )


# ----- Plots ----- #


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
    ax: "plt.Axes | None" = None,
    colors: str | dict[str, str] | None = None,
    min_count: int = 0,
) -> "plt.Axes":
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
        of the index (:func:`diurnal`), which this does not convert.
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
    diurnal : The cycle it plots, as numbers.

    Examples
    --------
    .. plot::

       >>> import numpy as np
       >>> import pandas as pd
       >>> from lair.clock import diurnalPlot
       >>> rng = np.random.default_rng(0)
       >>> time = pd.date_range("2024-01-01", periods=24 * 90, freq="1h")
       >>> cycle = 0.15 * np.cos(2 * np.pi * (time.hour.to_numpy() - 15) / 24)
       >>> data = pd.DataFrame(
       ...     {"CH4": 2.0 + cycle + rng.normal(0, 0.05, len(time))}, index=time
       ... )
       >>> ax = diurnalPlot(data, "CH4", units="ppm")
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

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
    ax: "plt.Axes | None" = None,
) -> "plt.Axes":
    """
    Plot the seasonal cycle of data by year.

    Each season is one line, with a +/- 1 std band, plotted against its
    season-year from :func:`seasonal`. DJF is labeled (and placed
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
    seasonal : The seasons it plots, as numbers.

    Examples
    --------
    .. plot::

       >>> import numpy as np
       >>> import pandas as pd
       >>> from lair.clock import seasonalPlot
       >>> rng = np.random.default_rng(0)
       >>> time = pd.date_range("2021-01-01", "2023-12-31", freq="1D")
       >>> trend = 1900 + 0.04 * np.arange(len(time))
       >>> annual = 60 * np.cos(2 * np.pi * (time.day_of_year.to_numpy() - 20) / 365.25)
       >>> data = pd.DataFrame(
       ...     {"CH4": trend + annual + rng.normal(0, 20, len(time))}, index=time
       ... )
       >>> ax = seasonalPlot(data, "CH4", units="ppb")
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    from lair.colors import SEASON_COLORS

    colors = SEASON_COLORS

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
    # A season-year is a whole year: no ticks at 2021.5
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    return ax


# ----- Decimal Time ----- #


def _seconds_in_year(year: int) -> float:
    """Return the number of seconds in the calendar year (366 days in a leap year)."""
    return (dt.datetime(year + 1, 1, 1) - dt.datetime(year, 1, 1)).total_seconds()


def dt2decimalDate(datetime: dt.datetime) -> float:
    """
    Convert a datetime object to a decimal date.

    Naive datetimes are used as-is (by convention they are UTC). Timezone-aware
    datetimes (incl. tz-aware ``pd.Timestamp``) are converted to UTC first, so
    the decimal date counts elapsed time from Jan 1 00:00 UTC of the UTC year.
    This gives the same answer for pytz and zoneinfo zones, and keeps the two
    instants of a DST fall-back hour distinct and in order.

    Parameters
    ----------
    datetime : dt.datetime
        The datetime object to convert.

    Returns
    -------
    float
        The decimal date.

    See Also
    --------
    decimalDate2dt : The other way.

    Examples
    --------
    >>> import datetime as dt
    >>> from lair.clock import dt2decimalDate
    >>> round(dt2decimalDate(dt.datetime(2024, 7, 1)), 4)  # 182 of 366 days
    2024.4973
    """
    if datetime.utcoffset() is not None:
        datetime = datetime.astimezone(dt.UTC).replace(tzinfo=None)

    this_year = dt.datetime(datetime.year, 1, 1)
    total_seconds = (datetime - this_year).total_seconds()
    total_seconds_year = _seconds_in_year(datetime.year)
    return datetime.year + (total_seconds / total_seconds_year)


def decimalDate2dt(decimalDate: float) -> dt.datetime:
    """
    Convert a decimal date to a datetime object.

    Parameters
    ----------
    decimalDate : float
        The decimal date to convert.

    Returns
    -------
    dt.datetime
        The naive datetime object. For a decimal date made from a tz-aware
        datetime by :func:`dt2decimalDate`, this is the UTC time.

    See Also
    --------
    dt2decimalDate : The other way.

    Examples
    --------
    >>> from lair.clock import decimalDate2dt
    >>> decimalDate2dt(2024.5)  # half of 366 days
    datetime.datetime(2024, 7, 2, 0, 0)
    """
    year = int(decimalDate)
    rem = decimalDate - year

    this_year = dt.datetime(year, 1, 1)
    total_seconds_year = _seconds_in_year(year)
    # Round to the millisecond: the float year term only carries ~1e-5 s of
    # precision, and without rounding midnight comes back as 23:59:59.999998
    # of the day before
    return this_year + dt.timedelta(seconds=round(total_seconds_year * rem, 3))


# ----- Time Zones ----- #

# The ``ambiguous`` and ``nonexistent`` options of ``convert_timezones``: pandas'
# ``tz_localize`` options.
_Ambiguous = (
    Literal["raise", "NaT", "infer"] | bool | Sequence[bool] | npt.NDArray[np.bool_]
)
_Nonexistent = Literal["raise", "NaT", "shift_forward", "shift_backward"] | dt.timedelta


def convert_timezones(
    x,
    totz,
    fromtz=None,
    *,
    naive=False,
    ambiguous: _Ambiguous = "raise",
    nonexistent: _Nonexistent = "raise",
):
    """
    Convert the times from one timezone to another.

    Parameters
    ----------
    x : dt.datetime | pd.Timestamp | list[dt.datetime] | np.ndarray | xr.DataArray | pd.DatetimeIndex | pd.Series | pd.DataFrame
        The times to convert: a single time, a list (or other iterable) of
        them, a ``datetime64`` array or time coordinate (converted as a
        DatetimeIndex), a DatetimeIndex, the values of a Series, or the index of
        a DataFrame.
    totz : str | datetime.tzinfo
        The timezone to convert the times to: anything pandas'
        ``tz_convert`` reads, the same for every kind of ``x`` (a name such as
        ``'America/Denver'``, an offset such as ``'-07:00'``, a ``ZoneInfo`` or a
        ``datetime.timezone``).
    fromtz : str, optional
        The timezone of the naive input times. Required if any input time is
        naive (tz-aware times are converted from their own timezone).
    naive : bool, optional
        If True, drop the time zone from the result and keep the clock time of
        ``totz``. Default False.
    ambiguous : 'raise' | 'NaT' | 'infer' | bool | array of bool, optional
        How to localize naive times that happen twice in ``fromtz`` (DST
        fall-back), with pandas ``tz_localize`` semantics: True is the DST
        (first) instant, False the standard-time (second) one, 'NaT' gives NaT,
        and 'raise' (the default) raises a ValueError. An array gives one flag
        per input time (for a list, aware elements' flags are ignored).
    nonexistent : 'raise' | 'NaT' | 'shift_forward' | 'shift_backward' | timedelta, optional
        How to localize naive times that don't exist in ``fromtz`` (DST
        spring-forward), with pandas ``tz_localize`` semantics. Default 'raise'.

    Returns
    -------
    dt.datetime | pd.Timestamp | list[dt.datetime] | pd.DatetimeIndex | pd.Series | pd.DataFrame
        The converted times, of the type of ``x`` (a DatetimeIndex for an array
        or a time coordinate). A single time gives a single
        time, converted the way each element of a list is: a ``datetime`` stays
        a ``datetime`` and a ``pd.Timestamp`` stays a ``pd.Timestamp`` (``pd.NaT``
        if ``ambiguous`` or ``nonexistent`` is ``'NaT'`` and the time is one of
        those). A DataFrame comes back as a copy with its index converted.

    Raises
    ------
    ValueError
        If there are naive times and no ``fromtz``, or a naive time is ambiguous
        or nonexistent in ``fromtz`` and ``ambiguous``/``nonexistent`` is 'raise'.
    TypeError
        If the values of a Series, or the items of a list, are not times (pass
        ``series.to_frame()`` or ``series.index`` to convert a Series' index,
        and ``pd.to_datetime(x)`` or an array for strings).

    See Also
    --------
    to_naive_utc : Converts times to naive UTC, the form lair's functions take.
    diurnal : Average by hour of the day, once the data is in local time.
    AFTERNOON : The hours to select once the data is in local time.

    Examples
    --------
    18:00 UTC in January is 11:00 in Salt Lake City:

    >>> import datetime as dt
    >>> from lair.clock import convert_timezones
    >>> convert_timezones(dt.datetime(2024, 1, 15, 18), "America/Denver", fromtz="UTC")
    datetime.datetime(2024, 1, 15, 11, 0, tzinfo=zoneinfo.ZoneInfo(key='America/Denver'))

    A list gives a list, converted time by time:

    >>> convert_timezones(
    ...     [dt.datetime(2024, 1, 15, 18)], "America/Denver", fromtz="UTC"
    ... )
    [datetime.datetime(2024, 1, 15, 11, 0, tzinfo=zoneinfo.ZoneInfo(key='America/Denver'))]

    The index of a DataFrame, kept naive in local time with ``naive=True``:

    >>> import pandas as pd
    >>> data = pd.DataFrame(
    ...     {"ch4": [2000.0]}, index=pd.to_datetime(["2024-07-15 18:00"])
    ... )
    >>> convert_timezones(data, "America/Denver", fromtz="UTC", naive=True)
                            ch4
    2024-07-15 12:00:00  2000.0
    """
    if isinstance(x, pd.DataFrame):
        out = x.copy()
        out.index = convert_timezones(
            out.index,
            totz,
            fromtz,
            naive=naive,
            ambiguous=ambiguous,
            nonexistent=nonexistent,
        )
        return out

    # An array or a time coordinate converts as an index, as to_naive_utc takes them
    if isinstance(x, (np.ndarray, xr.DataArray)):
        return convert_timezones(
            pd.DatetimeIndex(np.asarray(x)),
            totz,
            fromtz,
            naive=naive,
            ambiguous=ambiguous,
            nonexistent=nonexistent,
        )

    if isinstance(x, (pd.Series, pd.DatetimeIndex)):
        if isinstance(x, pd.Series) and not hasattr(x, "dt"):
            raise TypeError(
                "convert_timezones converts a Series' values, and these are not "
                "times: pass series.to_frame() or series.index to convert its index"
            )
        # If the times are not tz-aware, assign them the fromtz timezone.
        if datetime_accessor(x).tz is None:
            if fromtz is None:
                raise ValueError("Naive times need fromtz: the timezone they are in")
            x = datetime_accessor(x).tz_localize(
                fromtz, ambiguous=ambiguous, nonexistent=nonexistent
            )
        x = datetime_accessor(x).tz_convert(totz)
        return datetime_accessor(x).tz_localize(None) if naive else x

    # A single time: convert it as a list of one, and give back the one
    if isinstance(x, dt.datetime):
        return convert_timezones(
            [x],
            totz,
            fromtz,
            naive=naive,
            ambiguous=ambiguous,
            nonexistent=nonexistent,
        )[0]

    times = list(x)
    not_times = {type(t).__name__ for t in times if not isinstance(t, dt.datetime)}
    if not_times:
        raise TypeError(
            f"convert_timezones takes datetime objects in a list, not "
            f"{', '.join(sorted(not_times))}: pass pd.to_datetime(x) or an array to "
            "convert them"
        )

    # Assign the fromtz timezone to the naive times (aware times keep theirs).
    # Localize with pandas so DST transitions behave like a Series or an index.
    naive_at = [i for i, t in enumerate(times) if t.tzinfo is None]
    if naive_at:
        if fromtz is None:
            raise ValueError("Naive times need fromtz: the timezone they are in")
        if np.ndim(ambiguous) > 0:
            # one flag per input time -> keep the naive ones
            ambiguous = np.asarray(ambiguous)[naive_at]
        localized = pd.DatetimeIndex([times[i] for i in naive_at]).tz_localize(
            fromtz,
            # pandas-stubs leave out the scalar bool and the list it accepts
            # pyrefly: ignore[bad-argument-type]
            ambiguous=ambiguous,
            nonexistent=nonexistent,
        )
        for i, t in zip(naive_at, localized, strict=True):
            if t is pd.NaT or isinstance(times[i], pd.Timestamp):
                times[i] = t
            else:
                times[i] = t.to_pydatetime()

    # Convert with pandas, as an index does, so totz is read one way
    def convert(t):
        out = pd.Timestamp(t).tz_convert(totz)
        return out if isinstance(t, pd.Timestamp) else out.to_pydatetime()

    converted = [t if t is pd.NaT else convert(t) for t in times]

    if naive:
        converted = [t if t is pd.NaT else t.replace(tzinfo=None) for t in converted]
    return converted

Average a time series by local hour and by season
=================================================

This example takes a year of hourly data stamped in UTC, moves it to local
time, and averages it by hour of the day, over the afternoon, and by season.
Three rules come out of it:

.. _utc-rule:

* **A time without a time zone is UTC** in lair's functions that take a time,
  such as :func:`~lair.soundings.get_soundings` and
  :func:`~lair.clock.dt2decimalDate`. The exception is
  :func:`~lair.clock.convert_timezones`, which raises on one unless you give
  ``fromtz`` (the third rule); :func:`~lair.clock.to_naive_utc` puts any time
  in lair's form. Convert to local time before you group by hour, or the hours
  are UTC hours.
* :func:`~lair.clock.diurnal` **and** :func:`~lair.clock.seasonal` average by
  hour of the day and by season and year.
* :func:`~lair.clock.convert_timezones` **does not guess.** It needs
  ``fromtz`` for a time without a zone, and ``ambiguous=`` or
  ``nonexistent=`` for a local time that daylight saving time repeats or skips
  (see `Times that will not convert`_).

This page runs when the docs build, on made-up data.

The data
--------

A year of hourly methane, in ppm, stamped in UTC. It is made up: a daily cycle
that peaks at 12 UTC (5 a.m. in Utah, under the night-time inversion), a
seasonal cycle that peaks in January, and noise.

.. ipython:: python

   import numpy as np
   import pandas as pd

   rng = np.random.default_rng(0)
   times = pd.date_range("2023-12-01", "2024-11-30 23:00", freq="1h")  # UTC
   daily = 0.05 * np.cos(2 * np.pi * (times.hour - 12) / 24)
   yearly = 0.02 * np.cos(2 * np.pi * (times.day_of_year - 15) / 366)
   data = pd.DataFrame({"ch4": 2.0 + daily + yearly + rng.normal(0, 0.01, times.size)}, index=times)
   data.head(3)

Local time
----------

:func:`~lair.clock.convert_timezones` converts between time zones. Utah's
standard time, 7 hours behind UTC all year, is ``"Etc/GMT+7"`` (the sign is
POSIX's, reversed); the tz database's ``"MST"`` is Phoenix's time, which kept
daylight saving time in 1967 and the war years. ``fromtz="UTC"`` says what the
naive times are (the first rule). The function takes the type you have: a
``DataFrame`` has its index converted, a ``Series`` its values:

.. ipython:: python

   from lair.clock import convert_timezones

   local = convert_timezones(data, "Etc/GMT+7", fromtz="UTC")
   local.head(3)

It also takes a ``DatetimeIndex``, a single time, or a list of them. A single
time comes back as a single time (a ``datetime`` as a ``datetime``, a
``pd.Timestamp`` as a ``pd.Timestamp``). ``"America/Denver"`` follows daylight
saving time, so in July 18:00 UTC is 12:00 there:

.. ipython:: python

   import datetime as dt

   convert_timezones(dt.datetime(2024, 7, 15, 18), "America/Denver", fromtz="UTC")
   convert_timezones(pd.Timestamp("2024-07-15 18:00"), "America/Denver", fromtz="UTC")

Standard time is the same offset from UTC all year, so every day is 24 hours
long and noon is noon in January and in July. That is why the afternoon below
is in standard time.

By hour of the day
------------------

:func:`~lair.clock.diurnal` groups the rows by their time of day (rounded down
to ``freq``, an hour by default) and averages each group:

.. ipython:: python

   from lair.clock import diurnal

   cycle = diurnal(local)
   cycle.round(3).head(8)

   @savefig clock_diurnal.png width=5in
   cycle.plot(xlabel="hour (MST)", ylabel="CH$_4$ (ppm)", legend=False);

The cycle peaks at 05:00 MST, where the made-up data put it. Without the
conversion it would peak at 12:00: the same data, labeled in UTC.

The afternoon
-------------

``AFTERNOON`` lists the hours from noon to 4 p.m., standard time. Selecting
those hours and averaging each day gives one afternoon value per day:

.. ipython:: python

   from lair.clock import AFTERNOON

   AFTERNOON
   afternoon = local[local.index.hour.isin(AFTERNOON)].resample("D").mean()
   afternoon.round(3).head(3)

By season
---------

:func:`~lair.clock.seasonal` averages over DJF, MAM, JJA and SON in each year.
A DJF season takes the year of its January and February, so December 2023
counts toward DJF 2024.

.. ipython:: python

   from lair.clock import seasonal

   seasonal(local).round(3)

The data start at midnight UTC on December 1, which is 5 p.m. on November 30 in
MST. Those seven hours make an "SON 2023" of their own: a season the data cover
only in part is kept, not dropped, so drop it yourself if you do not want it.

Decimal dates
-------------

Some tools, NOAA's curve-fitting filter among them, count time in decimal
years. :func:`~lair.clock.dt2decimalDate` and
:func:`~lair.clock.decimalDate2dt` convert both ways (a time with a time zone
is converted to UTC first):

.. ipython:: python

   import datetime as dt

   from lair.clock import decimalDate2dt, dt2decimalDate

   dt2decimalDate(dt.datetime(2024, 7, 1))
   decimalDate2dt(2024.5)

.. _dst-errors:

Times that will not convert
---------------------------

:func:`~lair.clock.convert_timezones` stops with a ``ValueError`` when it would
have to guess. The message says what to add.

**A time without a zone, and no** ``fromtz``. The calls above pass
``fromtz="UTC"``, which is the first rule at work. Without it, the function
does not apply that rule: it asks.

.. ipython:: python

   try:
       convert_timezones(data, "America/Denver")
   except ValueError as err:
       print(err)

   convert_timezones(data, "America/Denver", fromtz="UTC").head(2)

A time that already has a zone, such as ``local`` above, needs no ``fromtz``: it
converts from its own.

.. ipython:: python

   convert_timezones(local, "UTC").head(2)

**A local time that happens twice, or not at all.** Only a zone with daylight
saving time can do this, and only when you convert *from* it, here from
``"America/Denver"`` (local time in Utah) to UTC. In Utah, the clocks go back at 2 a.m. on the first
Sunday in November, so 1:00 to 2:00 happens twice. They go forward on the second
Sunday in March, so 2:00 to 3:00 never happens. A file whose times are
Utah clock time has these hours:

.. ipython:: python

   fall = pd.DataFrame(
       {"ch4": range(5)},
       index=pd.date_range("2023-11-05 00:00", periods=5, freq="1h"),
   )  # Utah clock time
   try:
       convert_timezones(fall, "UTC", fromtz="America/Denver")
   except ValueError as err:
       print(err)

``ambiguous=`` says which of the two 1:00s the file means: ``True`` the first
(daylight time, 07:00 UTC) or ``False`` the second (standard time, 08:00 UTC).
``"NaT"`` gives up on it and leaves a missing time, and ``"infer"`` works out
which is which in a file that lists both, in order. Here is the 1:00 row each
way:

.. ipython:: python

   convert_timezones(fall, "UTC", fromtz="America/Denver", ambiguous=True).index[1]
   convert_timezones(fall, "UTC", fromtz="America/Denver", ambiguous=False).index[1]

An hour that never happened is the same kind of error, and ``nonexistent=`` is
the matching option. ``"shift_forward"`` moves a 2:00 time to 3:00, so it lands
on the same instant as the real 3:00 row. ``"shift_backward"`` moves it to the
last instant before the gap, and ``"NaT"`` leaves a missing time:

.. ipython:: python

   spring = pd.DataFrame(
       {"ch4": range(5)},
       index=pd.date_range("2024-03-10 00:00", periods=5, freq="1h"),
   )  # Utah clock time
   try:
       convert_timezones(spring, "UTC", fromtz="America/Denver")
   except ValueError as err:
       print(err)

   convert_timezones(spring, "UTC", fromtz="America/Denver", nonexistent="shift_forward")

Standard time and UTC have no such hours, so converting from them never raises
these. If the instrument that wrote a file kept standard time all year (its
manual or settings say), convert it from ``"Etc/GMT+7"`` and nothing is
ambiguous:

.. ipython:: python

   convert_timezones(fall, "UTC", fromtz="Etc/GMT+7").index[1]

Next
----

:mod:`lair.clock` lists the rest.

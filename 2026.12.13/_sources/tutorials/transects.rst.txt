Build a transect matrix from a drive
====================================

This example turns the record of a vehicle that drives the same route six times
into a matrix of methane, one row for each one-way transit and one column for
each point of the route, and asks where methane is enhanced and when. The drive
is made up. Three rules come out of it:

* **Put each sample where its air was taken in.** Air takes a while to reach the
  analyzer, so a sample belongs where the vehicle was ``lag_s`` seconds
  earlier, not where it was logged. At 10 m/s and 40 s, that is 400 m, and the
  error flips sign between the way out and the way back.
* **A transit is one way along the route.** :func:`~lair.transects.split_transits`
  ends one at a gap in time and at a turning point, so the trip out and the trip
  back are two rows.
* **An enhancement is measured against its own transit.**
  :func:`~lair.transects.enhancement` subtracts each row's low percentile, so a
  background that drifts from one transit to the next does not read as a plume.

.. note::

   This page does not run when the docs build. ``snap_to_route`` and
   ``split_transits`` need ``scipy``, from the ``science`` extra (see
   :ref:`optional-dependencies`). The output below was recorded from one run of
   this code on 2026-11-30, with lair 2026.12.13.dev50+g400122331.d20261130.

The drive
---------

A route 2 km long, with a point every 100 m, driven out and back at 10 m/s six
times, every two hours from 13:00 UTC. A sample is logged every 5 s, with the
vehicle's position at that moment. The methane has a background that rises 0.05
ppm from one trip to the next, and a plume 1200 m along the route that some
trips drive through. The plume is in the air that entered the inlet 40 s before
the sample was logged:

.. code-block:: ipython

   In [1]: import numpy as np
      ...: import pandas as pd
      ...:
      ...: rng = np.random.default_rng(0)
      ...: route = np.column_stack([np.arange(0, 2001, 100.0), np.zeros(21)])  # meters
      ...: lag_s = 40.0
      ...:
      ...: t = np.arange(0, 401, 5.0)  # seconds into a trip
      ...: x = 2000 - np.abs(2000 - 10 * t)  # out to 2 km and back at 10 m/s
      ...: x_air = np.interp(t - lag_s, t, x)  # where the air was taken in
      ...:
      ...: plume = [0.8, 0.0, 0.6, 0.0, 1.0, 0.5]  # ppm, one for each trip
      ...: trips = []
      ...: for k, amplitude in enumerate(plume):
      ...:     start = pd.Timestamp("2024-01-15 13:00") + pd.Timedelta(hours=2 * k)  # UTC
      ...:     ch4 = (
      ...:         2.0
      ...:         + 0.05 * k
      ...:         + amplitude * np.exp(-0.5 * ((x_air - 1200) / 150) ** 2)
      ...:         + rng.normal(0, 0.01, len(t))
      ...:     )
      ...:     time = start + pd.to_timedelta(t, unit="s")
      ...:     trips.append(pd.DataFrame({"time": time, "x": x, "ch4": ch4}))
      ...: drive = pd.concat(trips, ignore_index=True)
      ...: drive.shape
   Out[1]: (486, 3)

.. code-block:: ipython

   In [2]: drive.head(3)
   Out[2]:
                    time      x       ch4
   0 2024-01-15 13:00:00    0.0  2.001257
   1 2024-01-15 13:00:05   50.0  1.998679
   2 2024-01-15 13:00:10  100.0  2.006404

Where the air was taken in
--------------------------

:func:`~lair.transects.lag_positions` moves each sample to where the vehicle
was ``lag_s`` earlier. Give it the positions in projected meters, a UTM zone
or another projection that keeps distances: the next step,
:func:`~lair.transects.snap_to_route`, measures the straight-line distance in the
units of the positions, so lon/lat would make its ``max_dist`` degrees, and Web
Mercator stretches distances by about a third at Salt Lake City's latitude,
so they would not agree with the geodesic meters of
:func:`~lair.transects.along_route_distance`. The highest value of the first
way out was logged at 1600 m and belongs at 1200 m, the plume's center:

.. code-block:: ipython

   In [3]: from lair.transects import lag_positions
      ...:
      ...: xy = np.column_stack([drive["x"], np.zeros(len(drive))])
      ...: xy_air = lag_positions(drive["time"], xy, lag_s=lag_s)
      ...: peak = drive["ch4"][:41].argmax()  # the first way out
      ...: float(xy[peak, 0]), float(xy_air[peak, 0])
   Out[3]: (1600.0, 1200.0)

Snap, then cut into transits
----------------------------

:func:`~lair.transects.snap_to_route` gives each sample the route point nearest
to it, or -1 when none is within ``max_dist`` meters (a sample off the route).
:func:`~lair.transects.split_transits` wants the distance along the route of
each sample. Here the route is a straight line along x, so that is the x of its
point; for a route with bends, use the cumulative distance of its points
(:func:`~lair.transects.along_route_distance` of the points' lon and lat,
which agrees with UTM meters to within 0.1%). Its table has one
row for each transit:

.. code-block:: ipython

   In [4]: from lair.transects import snap_to_route, split_transits
      ...:
      ...: point, distance = snap_to_route(xy_air, route, max_dist=100)
      ...: s = np.where(point >= 0, route[point, 0], np.nan)
      ...: transit, table = split_transits(drive["time"], s)
      ...: table[["direction", "s_min", "s_max", "n"]].head(4)
   Out[4]:
            direction  s_min   s_max   n
   transit
   0                1    0.0  1900.0  48
   1               -1  400.0  2000.0  33
   2                1    0.0  1900.0  48
   3               -1  400.0  2000.0  33

Twelve transits, an outbound and a return for each trip: ``direction`` is +1
along increasing distance and -1 against it. The turning sample starts the
return, so the outbound ends at 1900 m. The return stops at 400 m because the
air of the last 40 s of the trip was taken in 400 m earlier.

The matrix
----------

:func:`~lair.transects.transect_matrix` averages the samples onto
``[transit, point]``, and returns the mean time of each cell and the number of
samples in it too. A cell without a sample is NaN:

.. code-block:: ipython

   In [5]: from lair.transects import transect_matrix
      ...:
      ...: obs, obs_time, n = transect_matrix(
      ...:     transit,
      ...:     point,
      ...:     drive["ch4"],
      ...:     drive["time"],
      ...:     n_transits=len(table),
      ...:     n_points=len(route),
      ...: )
      ...: obs.shape
   Out[5]: (12, 21)

Enhancement and detection
-------------------------

Each transit's own 5th percentile is its baseline, so the 0.05 ppm that the
background rises from trip to trip drops out.
:func:`~lair.transects.detection_frequency` is then the fraction of the transits
with data at a point that are enhanced by more than ``threshold``, here 0.3 ppm,
and a point needs ``min_transits`` of them:

.. code-block:: ipython

   In [6]: from lair.transects import detection_frequency, enhancement
      ...:
      ...: enh = enhancement(obs)
      ...: freq = detection_frequency(enh, threshold=0.3, min_transits=3)
      ...: pd.Series(freq, index=route[:, 0]).loc[800:1600].round(2)
   Out[6]:
   800.0     0.00
   900.0     0.00
   1000.0    0.42
   1100.0    0.67
   1200.0    0.67
   1300.0    0.67
   1400.0    0.17
   1500.0    0.00
   1600.0    0.00
   dtype: float64

Eight of the twelve transits drive through the plume: the frequency is 0.67 in
its core and falls toward its edges.

By time of day
--------------

:func:`~lair.transects.transit_times` gives one time for each transit, in UTC.
:func:`~lair.transects.profile` bins the transits by the hour of the times it
is given, as they are given: convert to local time first. It returns the bins
and, for each bin and each point, the detection frequency and the median
magnitude of the detected transits:

.. code-block:: ipython

   In [7]: from lair.transects import profile, transit_times
      ...:
      ...: times = transit_times(obs_time).tz_localize("UTC").tz_convert("America/Denver")
      ...: bins, freq, mag = profile(enh, times, by="hour", threshold=0.3, min_transits=2)
      ...: at_plume = pd.DataFrame(
      ...:     {"frequency": freq[:, 12], "magnitude": mag[:, 12]},
      ...:     index=pd.Index(bins, name="hour"),
      ...: )
      ...: at_plume.dropna(subset=["frequency"])
   Out[7]:
         frequency  magnitude
   hour
   6           1.0   0.784793
   8           0.0        NaN
   10          1.0   0.603841
   12          0.0        NaN
   14          1.0   0.971515
   16          1.0   0.494467

The plume is there at 6, 10, 14 and 16 o'clock local time and not at 8 and 12,
as it was made. ``by="weekday"`` and ``by="month"`` bin the same way.

Next
----

The first three steps (lag, snap, split) turn a log of positions into
transits; the matrix is what every metric reads. :mod:`lair.transects` lists the
rest, with an example in each function's page.

"""Tests for lair.clock (time/date utilities)."""

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from lair import clock


class TestLeapYearSeconds:
    def test_leap_year(self):
        assert clock._seconds_in_year(2024) == 366 * 86400

    def test_common_year(self):
        assert clock._seconds_in_year(2023) == 365 * 86400


class TestDecimalDate:
    def test_start_of_year_is_integer(self):
        assert clock.dt2decimalDate(dt.datetime(2024, 1, 1)) == pytest.approx(2024.0)

    def test_midyear_round_trip(self):
        d = dt.datetime(2024, 7, 2, 12)
        decimal = clock.dt2decimalDate(d)
        assert 2024.0 < decimal < 2025.0
        # Round-trip is accurate to within a second.
        recovered = clock.decimalDate2dt(decimal)
        assert abs((recovered - d).total_seconds()) < 1.0

    @pytest.mark.parametrize(
        "d",
        [
            dt.datetime(2023, 3, 1),
            dt.datetime(2024, 12, 31),
            dt.datetime(2020, 7, 4, 6),
        ],
    )
    def test_round_trip_is_exact(self, d):
        # Midnight used to come back as 23:59:59.999998 of the previous day
        assert clock.decimalDate2dt(clock.dt2decimalDate(d)) == d

    def test_aware_timestamp_is_converted_to_utc(self):
        # 12:00 MDT is 18:00 UTC (not the wall clock, and not the time elapsed
        # since local Jan 1)
        t = pd.Timestamp("2024-06-01 12:00", tz="America/Denver")
        expected = 2024 + (152 + 18 / 24) / 366
        assert clock.dt2decimalDate(t) == pytest.approx(expected, abs=1e-12)
        assert clock.dt2decimalDate(t) == clock.dt2decimalDate(
            dt.datetime(2024, 6, 1, 18)
        )

    def test_aware_datetime_is_converted_to_utc(self):
        d = dt.datetime(2024, 6, 1, 12, tzinfo=ZoneInfo("America/Denver"))
        assert clock.dt2decimalDate(d) == clock.dt2decimalDate(
            dt.datetime(2024, 6, 1, 18)
        )

    def test_aware_year_is_the_utc_year(self):
        # 20:00 MST on Dec 31 is already 03:00 UTC on Jan 1
        d = dt.datetime(2024, 12, 31, 20, tzinfo=ZoneInfo("America/Denver"))
        assert clock.dt2decimalDate(d) == pytest.approx(2025 + 3 / 24 / 365, abs=1e-12)

    def test_fall_back_instants_are_distinct_and_ordered(self):
        # 01:30 happens twice on 2024-11-03 in Denver (fold=0 MDT, fold=1 MST)
        first = dt.datetime(2024, 11, 3, 1, 30, tzinfo=ZoneInfo("America/Denver"))
        second = first.replace(fold=1)
        hour = 3600 / (366 * 86400)
        assert clock.dt2decimalDate(second) - clock.dt2decimalDate(first) == (
            pytest.approx(hour, rel=1e-6)
        )

    def test_aware_round_trip_gives_naive_utc(self):
        t = pd.Timestamp("2024-06-01 12:00", tz="America/Denver")
        assert clock.decimalDate2dt(clock.dt2decimalDate(t)) == dt.datetime(
            2024, 6, 1, 18
        )


class TestToNaiveUTC:
    aware = pd.Timestamp("2024-06-01 12:00", tz="America/Denver")
    utc = pd.Timestamp("2024-06-01 18:00")

    def test_aware_scalar_and_index_become_naive_utc(self):
        assert clock.to_naive_utc(self.aware) == self.utc
        out = clock.to_naive_utc(pd.DatetimeIndex([self.aware]))
        assert out.tz is None and out[0] == self.utc

    def test_naive_is_kept(self):
        assert clock.to_naive_utc(self.utc) == self.utc
        assert clock.to_naive_utc("2024-06-01 18:00") == self.utc

    def test_series_stays_a_series(self):
        out = clock.to_naive_utc(pd.Series([self.aware, pd.NaT]))
        assert isinstance(out, pd.Series) and out.dt.tz is None
        assert out[0] == self.utc and out[1] is pd.NaT

    def test_list_may_mix_zones(self):
        times = [self.aware, dt.datetime(2024, 6, 1, 18)]
        assert list(clock.to_naive_utc(times)) == [self.utc, self.utc]


class TestTimer:
    def test_context_manager_returns_timer(self):
        with clock.Timer(logger=None) as t:
            assert isinstance(t, clock.Timer)

    def test_stop_without_start_raises(self):
        timer = clock.Timer(logger=None)
        with pytest.raises(clock.Timer.TimerError):
            timer.stop()

    def test_double_start_raises(self):
        timer = clock.Timer(logger=None)
        timer.start()
        with pytest.raises(clock.Timer.TimerError):
            timer.start()

    def test_logger_gets_the_formatted_elapsed_time(self):
        messages = []
        with clock.Timer(text="took {:.1f} s", logger=messages.append) as t:
            pass
        assert t._start_time is None  # stopped on exit
        assert len(messages) == 1
        assert messages[0].startswith("took ") and messages[0].endswith(" s")
        assert float(messages[0].split()[1]) >= 0.0

    def test_elapsed_is_nonnegative(self):
        timer = clock.Timer(logger=None)
        timer.start()
        assert timer.stop() >= 0.0


class TestTimezones:
    def test_utc_to_mst_offset(self):
        # MST is UTC-7 (no DST).
        converted = clock.convert_timezones(
            [dt.datetime(2024, 1, 1, 18)], "Etc/GMT+7", fromtz="UTC"
        )
        assert converted[0].hour == 11
        assert str(converted[0].tzinfo) == "Etc/GMT+7"

    @pytest.mark.parametrize(
        "totz",
        [
            "Etc/GMT+7",
            ZoneInfo("America/Denver"),
            dt.timezone(dt.timedelta(hours=-7)),
            "-07:00",
            "UTC-07:00",
        ],
    )
    def test_every_kind_of_input_reads_totz_as_an_index_does(self, totz):
        d = dt.datetime(2024, 7, 15, 18)
        want = clock.convert_timezones(pd.DatetimeIndex([d]), totz, fromtz="UTC")[0]
        assert clock.convert_timezones(d, totz, fromtz="UTC") == want
        assert clock.convert_timezones([d], totz, fromtz="UTC")[0] == want

    def test_arrays_and_time_coordinates_convert_as_an_index(self):
        import numpy as np
        import xarray as xr

        times = np.array(["2024-07-15T18:00"], dtype="datetime64[ns]")
        for x in (times, xr.DataArray(times, dims="time")):
            out = clock.convert_timezones(x, "America/Denver", fromtz="UTC")
            assert out.tolist() == [
                pd.Timestamp("2024-07-15 12:00", tz="America/Denver")
            ]

    def test_naive_drops_tzinfo(self):
        converted = clock.convert_timezones(
            [dt.datetime(2024, 1, 1, 18)], "Etc/GMT+7", fromtz="UTC", naive=True
        )
        assert converted[0].tzinfo is None
        assert converted[0].hour == 11

    def test_naive_without_fromtz_raises(self):
        # Used to silently assume the machine's local timezone
        with pytest.raises(ValueError, match="fromtz"):
            clock.convert_timezones([dt.datetime(2024, 1, 1, 18)], totz="UTC")

    def test_aware_without_fromtz_is_fine(self):
        d = dt.datetime(2024, 1, 1, 18, tzinfo=dt.UTC)
        assert clock.convert_timezones([d], totz="MST")[0].hour == 11

    def test_mixed_list_naive_elements_use_fromtz(self):
        aware = dt.datetime(2024, 1, 1, 18, tzinfo=dt.UTC)
        # Not the machine's zone, so local-time fallback can't pass by accident
        naive = dt.datetime(2024, 1, 1, 18)  # EST -> 23:00 UTC
        out = clock.convert_timezones(
            [naive, aware], totz="UTC", fromtz="America/New_York", naive=True
        )
        assert out == [dt.datetime(2024, 1, 1, 23), dt.datetime(2024, 1, 1, 18)]

    def test_ambiguous_nat_gives_nat(self):
        out = _from_mtn([dt.datetime(2024, 11, 3, 1, 30)], ambiguous="NaT")
        assert out[0] is pd.NaT

    def test_ambiguous_array_is_per_element(self):
        times = [dt.datetime(2024, 11, 3, 1, 30)] * 2
        out = _from_mtn(times, ambiguous=[True, False], naive=True)
        assert out == [dt.datetime(2024, 11, 3, 7, 30), dt.datetime(2024, 11, 3, 8, 30)]


def _from_mtn(x, **kwargs):
    """Convert Salt Lake City clock times to UTC."""
    return clock.convert_timezones(x, "UTC", fromtz="America/Denver", **kwargs)


class TestSingleTimeDST:
    """A single time meets the DST errors and options of the list form."""

    fall_back = dt.datetime(2024, 11, 3, 1, 30)  # happens twice
    spring_forward = dt.datetime(2024, 3, 10, 2, 30)  # never happens

    def test_ambiguous_raises_by_default(self):
        with pytest.raises(ValueError, match="ambiguous"):
            _from_mtn(self.fall_back)

    @pytest.mark.parametrize("ambiguous, hour", [(True, 7), (False, 8)])
    def test_ambiguous_flag_picks_the_instant(self, ambiguous, hour):
        out = _from_mtn(self.fall_back, ambiguous=ambiguous)
        assert out == dt.datetime(2024, 11, 3, hour, 30, tzinfo=dt.UTC)

    def test_ambiguous_nat_gives_nat(self):
        assert _from_mtn(self.fall_back, ambiguous="NaT") is pd.NaT

    def test_nonexistent_raises_by_default(self):
        with pytest.raises(ValueError, match="nonexistent"):
            _from_mtn(self.spring_forward)

    def test_nonexistent_shift_forward(self):
        out = _from_mtn(self.spring_forward, nonexistent="shift_forward")
        assert out == dt.datetime(2024, 3, 10, 9, tzinfo=dt.UTC)

    def test_timestamp_keeps_its_type(self):
        out = _from_mtn(pd.Timestamp(self.fall_back), ambiguous=False)
        assert isinstance(out, pd.Timestamp)
        assert out == pd.Timestamp("2024-11-03 08:30", tz="UTC")

    def test_convert_timezones_takes_a_single_time_without_fromtz_raises(self):
        with pytest.raises(ValueError, match="fromtz"):
            clock.convert_timezones(dt.datetime(2024, 7, 15, 18), "MST")


def _mtn2utc(times, form, **kwargs):
    """Convert a list or a Series from Salt Lake City time to naive UTC, as a list."""
    if form == "series":
        times = pd.Series(pd.to_datetime(times))
    return list(_from_mtn(times, naive=True, **kwargs))


@pytest.mark.parametrize("form", ["list", "series"])
class TestDST:
    """A list and a Series treat DST transitions the same way (pandas semantics)."""

    fall_back = dt.datetime(2024, 11, 3, 1, 30)  # happens twice
    spring_forward = dt.datetime(2024, 3, 10, 2, 30)  # never happens

    def test_ambiguous_raises_by_default(self, form):
        with pytest.raises(ValueError):
            _mtn2utc([self.fall_back], form)

    @pytest.mark.parametrize(
        "ambiguous, hour",
        [(True, 7), (False, 8)],  # True = DST (MDT, UTC-6)
    )
    def test_ambiguous_flag_picks_the_instant(self, form, ambiguous, hour):
        out = _mtn2utc([self.fall_back], form, ambiguous=ambiguous)
        assert out == [dt.datetime(2024, 11, 3, hour, 30)]

    def test_nonexistent_raises_by_default(self, form):
        with pytest.raises(ValueError):
            _mtn2utc([self.spring_forward], form)

    def test_nonexistent_shift_forward(self, form):
        # Shifted to 03:00 MDT = 09:00 UTC
        out = _mtn2utc([self.spring_forward], form, nonexistent="shift_forward")
        assert out == [dt.datetime(2024, 3, 10, 9)]

    def test_unaffected_times_unchanged(self, form):
        out = _mtn2utc([dt.datetime(2024, 6, 1, 12), dt.datetime(2024, 1, 1, 12)], form)
        assert out == [dt.datetime(2024, 6, 1, 18), dt.datetime(2024, 1, 1, 19)]


class TestIntervalHelpers:
    def test_regular_times_to_intervals_monthly(self):
        times = pd.to_datetime(["2024-01-01", "2024-02-01"])
        intervals = clock.regular_times_to_intervals(times, "monthly")
        assert isinstance(intervals, pd.IntervalIndex)
        assert intervals[0].left == pd.Timestamp("2024-01-01")
        assert intervals[0].right == pd.Timestamp("2024-02-01")

    def test_regular_times_to_intervals_invalid_step(self):
        with pytest.raises(ValueError):
            clock.regular_times_to_intervals(pd.to_datetime(["2024-01-01"]), "weekly")


class TestConvertTimezonesPandas:
    def test_dataframe_index_converted(self):
        df = pd.DataFrame(
            {"v": [1, 2]},
            index=pd.to_datetime(["2024-01-01 18:00", "2024-01-01 19:00"]),
        )
        out = clock.convert_timezones(df, totz="MST", fromtz="UTC")
        assert list(out.index.hour) == [11, 12]  # UTC-7
        assert str(out.index.tz) == "MST"
        assert df.index.tz is None  # the input is left alone

    def test_datetime_index_gives_an_index(self):
        index = pd.to_datetime(["2024-01-01 18:00"])
        out = clock.convert_timezones(index, totz="MST", fromtz="UTC", naive=True)
        assert isinstance(out, pd.DatetimeIndex)
        assert out[0] == pd.Timestamp("2024-01-01 11:00")

    def test_series_of_datetimes_converted(self):
        s = pd.Series(pd.to_datetime(["2024-01-01 18:00", "2024-01-01 19:00"]))
        out = clock.convert_timezones(s, totz="MST", fromtz="UTC")
        assert list(out.dt.hour) == [11, 12]

    def test_series_of_values_is_refused(self):
        s = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-15", periods=2, freq="h")
        )
        with pytest.raises(TypeError, match="to_frame"):
            clock.convert_timezones(s, "MST", fromtz="UTC")

    @pytest.mark.parametrize(
        ("times", "kind"),
        [(["2024-01-15 00:00"], "str"), ([np.datetime64("2024-01-15")], "datetime64")],
    )
    def test_list_of_non_datetimes_is_refused(self, times, kind):
        with pytest.raises(TypeError, match=kind):
            clock.convert_timezones(times, "MST", fromtz="UTC")

    def test_aware_times_keep_their_instants(self):
        # 18:00 UTC is 11:00 MST (UTC-7); fromtz is for naive times only
        s = pd.Series(pd.to_datetime(["2024-01-01 18:00"], utc=True))
        out = clock.convert_timezones(s, totz="MST", fromtz="America/New_York")
        assert out.iloc[0] == pd.Timestamp("2024-01-01 11:00", tz="MST")
        assert out.iloc[0] == s.iloc[0]

    def test_naive_drops_tz(self):
        df = pd.DataFrame({"v": [1]}, index=pd.to_datetime(["2024-01-01 18:00"]))
        out = clock.convert_timezones(df, totz="MST", fromtz="UTC", naive=True)
        assert out.index.tz is None

    def test_naive_without_fromtz_raises(self):
        s = pd.Series(pd.to_datetime(["2024-01-01 18:00"]))
        with pytest.raises(ValueError, match="fromtz"):
            clock.convert_timezones(s, totz="MST")

    def test_unknown_fromtz_is_not_reported_as_dst(self):
        # Only DST errors are re-raised as ValueError; anything else (here an
        # unknown zone, a KeyError under both pytz and zoneinfo) passes through
        s = pd.Series(pd.to_datetime(["2024-01-01 18:00"]))
        with pytest.raises(KeyError, match="Not/AZone"):
            clock.convert_timezones(s, totz="MST", fromtz="Not/AZone")


class TestAggregation:
    def test_diurnal_collapses_to_hours(self):
        df = pd.DataFrame(
            {"v": range(48)}, index=pd.date_range("2024-01-01", periods=48, freq="h")
        )
        out = clock.diurnal(df)  # the default freq must parse (uppercase '1H' does not)
        assert len(out) == 24  # two days collapse onto 24 unique hours

    @pytest.mark.parametrize("freq", ["1h", "30min"])
    def test_diurnal_of_a_year_in_a_dst_zone(self, freq):
        # Clocks fall back at 02:00 on 2024-11-03 in Denver: 01:00 occurs twice
        utc = pd.date_range("2024-01-01", "2024-12-31 23:00", freq=freq)
        df = pd.DataFrame({"v": 1.0}, index=utc)
        local = clock.convert_timezones(df, "America/Denver", fromtz="UTC")
        out = clock.diurnal(local, freq=freq)
        assert len(out) == pd.Timedelta("1D") // pd.Timedelta(freq)
        assert out["v"].eq(1.0).all()
        assert out.index[0] == dt.time(0, 0)

    def test_seasonal_indexes_by_season_and_year(self):
        df = pd.DataFrame(
            {"v": range(12)}, index=pd.date_range("2024-01-31", periods=12, freq="ME")
        )
        out = clock.seasonal(df)
        assert "season" in out.index.names

    def test_seasonal_with_several_statistics_keeps_the_columns(self):
        # Several statistics give MultiIndex columns; the season is only in the index.
        idx = pd.date_range("2023-01-31", "2024-12-31", freq="ME")
        df = pd.DataFrame({"v": idx.month.astype(float)}, index=idx)
        out = clock.seasonal(df, ["mean", "max"])

        assert out.columns.tolist() == [("v", "mean"), ("v", "max")]
        assert out.index.names == ["season", "year"]
        assert out.loc[("DJF", 2024), ("v", "max")] == 12

    def test_seasonal_labels_djf_by_january_year(self):
        # Two years of monthly values equal to the month number
        idx = pd.date_range("2023-01-31", "2024-12-31", freq="ME")
        df = pd.DataFrame({"v": idx.month.astype(float)}, index=idx)
        out = clock.seasonal(df)["v"]

        assert out.index.names == ["season", "year"]
        # DJF 2024 = Dec 2023 + Jan 2024 + Feb 2024
        assert out["DJF", 2024] == pytest.approx((12 + 1 + 2) / 3)
        # Partial edge seasons are kept: Jan-Feb 2023 and Dec 2024 only
        assert out["DJF", 2023] == pytest.approx((1 + 2) / 2)
        assert out["DJF", 2025] == pytest.approx(12)
        # Other seasons keep their calendar year
        assert out["MAM", 2024] == pytest.approx((3 + 4 + 5) / 3)
        assert out["SON", 2023] == pytest.approx((9 + 10 + 11) / 3)
        assert sorted(out.xs("JJA").index) == [2023, 2024]


class TestTimerAccumulation:
    def test_named_timer_accumulates(self):
        clock.Timer(name="acc", logger=None).reset_timers()
        with clock.Timer(name="acc", logger=None):
            pass
        assert "acc" in clock.Timer.timers
        assert clock.Timer.timers["acc"] >= 0.0

    def test_existing_timer_survives_reset(self):
        t = clock.Timer(name="survivor", logger=None)
        t.reset_timers()
        with t:  # used to raise KeyError: the name was gone from the new dict
            pass
        assert clock.Timer.timers["survivor"] >= 0.0


def test_datetime_accessor_passthrough_without_dt():
    # A plain list has no `.dt` accessor -> returned unchanged.
    obj = [1, 2, 3]
    assert clock.datetime_accessor(obj) is obj

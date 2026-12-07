"""
Tests for lair.soundings.

Requires the `requests` extra (requests/siphon) — skipped when not installed.
Parsing, interpolation and get_soundings are tested offline against small
synthetic CSVs shaped like saved Wyoming responses. The download path
(download_sounding/download_soundings, incl. their retry/skip rules) runs with
siphon's WyomingUpperAir replaced by a fake; live fetches are not exercised.
"""

import datetime as dt
import importlib
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

# exc_type=ImportError covers both ModuleNotFoundError and the plain ImportError
# that lair._optional raises for missing extras.
soundings = pytest.importorskip(
    "lair.soundings", reason="requires requests/siphon", exc_type=ImportError
)


def test_importable():
    """lair.soundings imports when its optional deps are available."""
    assert soundings is not None


#: The module that is blocked, for each download package that may be missing
_BLOCKED = {"requests": "requests", "siphon": "siphon.simplewebservice.wyoming"}


@pytest.mark.parametrize("missing", _BLOCKED)
def test_reading_needs_no_download_package(monkeypatch, missing):
    # None in sys.modules makes the import raise ModuleNotFoundError for it
    monkeypatch.delitem(sys.modules, "lair.soundings", raising=False)
    monkeypatch.setitem(sys.modules, _BLOCKED[missing], None)
    assert importlib.import_module("lair.soundings").Sounding is not None


@pytest.mark.parametrize(
    "missing, call",
    [
        pytest.param(
            "requests",
            lambda: soundings.download_soundings("SLC", "2024-01-01", "2024-01-02"),
            id="download_soundings",
        ),
        pytest.param(
            "siphon",
            lambda: soundings.download_sounding("SLC", "2024-01-01 12:00", "SLC"),
            id="download_sounding",
        ),
    ],
)
def test_missing_download_package_says_what_to_install(
    monkeypatch, tmp_path, missing, call
):
    monkeypatch.setitem(sys.modules, _BLOCKED[missing], None)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(
        ImportError,
        match=f"Optional `lair` dependency '{_BLOCKED[missing]}'.*`requests` extra",
    ) as info:
        call()
    assert not isinstance(info.value, ModuleNotFoundError)


def _write_sounding(dirpath, station, time, top=3000.0, with_pw=True, elevation=1289.0):
    """Write a small CSV shaped like a saved siphon/Wyoming response."""
    heights = np.arange(elevation, top + 1, 100.0)
    df = pd.DataFrame(
        {
            "pressure": np.linspace(870.0, 700.0, heights.size),
            "height": heights,
            "temperature": np.linspace(0.0, -15.0, heights.size),
            "dewpoint": np.linspace(-5.0, -20.0, heights.size),
            "direction": 180.0,
            "speed": 5.0,
            "u_wind": 0.0,
            "v_wind": 5.0,
            "station": station,
            "station_number": 72572,
            "time": time,
            "latitude": 40.77,
            "longitude": -111.95,
            "elevation": elevation,
        }
    )
    if with_pw:
        df["pw"] = 10.0
    path = dirpath / f"{station}_{time:%Y%m%d%H}.csv"
    df.to_csv(path, index=False)
    return path


class TestInterpolate:
    def test_levels_above_sounding_top_are_nan(self, tmp_path):
        path = _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01"), top=3000.0)
        ds = soundings.Sounding(str(path)).interpolate(
            start=1300, stop=5000, interval=100
        )
        T = ds.temperature.isel(time=0).to_series()
        assert T.loc[:2900].notna().all()
        assert T.loc[3000:].isna().all()  # no extrapolation past the top (2989 m)

    def test_target_on_bottom_and_top_levels_takes_raw_values(self, tmp_path):
        # Raw levels 1289, 1389, ..., 2989 m; the grid hits the bottom and top
        # levels exactly (#45: the top one came back NaN)
        path = _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01"), top=3000.0)
        snd = soundings.Sounding(str(path))
        ds = snd.interpolate(start=1289, stop=2990, interval=100)
        T = ds.temperature.isel(time=0).to_series()
        raw = snd.data.set_index("height")["temperature"]
        assert T.index.tolist() == raw.index.tolist()
        np.testing.assert_allclose(T.to_numpy(), raw.to_numpy())
        assert T.loc[2989] == pytest.approx(-15.0)
        assert T.loc[1289] == pytest.approx(0.0)

    def test_duplicate_raw_heights(self, tmp_path):
        # A repeated raw level must not duplicate or drop the target level
        path = _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01"), top=3000.0)
        df = pd.read_csv(path)
        df = pd.concat([df, df.iloc[[-1]]]).sort_values("height")
        df.to_csv(path, index=False)
        ds = soundings.Sounding(str(path)).interpolate(
            start=1289, stop=2990, interval=100
        )
        T = ds.temperature.isel(time=0).to_series()
        assert T.index.is_unique
        assert T.loc[2989] == pytest.approx(-15.0)

    def test_duplicate_raw_heights_keep_the_later_row(self, tmp_path):
        # A level repeated with different values takes the later row's values
        path = _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01"), top=3000.0)
        df = pd.read_csv(path)
        repeat = df[df["height"] == 1689.0].assign(temperature=99.0)
        df = pd.concat([df, repeat]).sort_values("height", kind="stable")
        df.to_csv(path, index=False)
        ds = soundings.Sounding(str(path)).interpolate(
            start=1289, stop=2990, interval=100
        )
        T = ds.temperature.isel(time=0).to_series()
        assert T.index.is_unique
        assert T.loc[1689] == pytest.approx(99.0)

    def test_wind_direction_interpolates_across_north(self, tmp_path):
        # 350 deg below and 10 deg above: halfway is ~0/360 deg, not 180 deg
        direction = np.array([350.0, 10.0])
        speed = np.array([10.0, 10.0])
        df = pd.DataFrame(
            {
                "pressure": [870.0, 860.0],
                "height": [1300.0, 1400.0],
                "temperature": [0.0, -1.0],
                "dewpoint": [-5.0, -6.0],
                "direction": direction,
                "speed": speed,
                "u_wind": -speed * np.sin(np.deg2rad(direction)),
                "v_wind": -speed * np.cos(np.deg2rad(direction)),
                "station": "SLC",
                "time": pd.Timestamp("2024-01-01"),
            }
        )
        path = tmp_path / "SLC_2024010100.csv"
        df.to_csv(path, index=False)
        ds = soundings.Sounding(str(path)).interpolate(
            start=1300, stop=1400, interval=50
        )
        wd = ds.direction.isel(time=0).to_series()
        ws = ds.speed.isel(time=0).to_series()
        # Angular distance from north at the midpoint
        assert min(wd.loc[1350] % 360, 360 - wd.loc[1350] % 360) == pytest.approx(
            0.0, abs=1e-6
        )
        assert wd.loc[1300] == pytest.approx(350.0)
        assert ws.loc[1300] == pytest.approx(10.0)
        # Speed is the magnitude of the interpolated vector
        assert ws.loc[1350] == pytest.approx(10.0 * np.cos(np.deg2rad(10.0)))

    def test_missing_pw_is_nan(self, tmp_path):
        path = _write_sounding(
            tmp_path, "SLC", pd.Timestamp("2024-01-01"), with_pw=False
        )
        ds = soundings.Sounding(str(path)).interpolate()
        assert np.isnan(ds.pw.item())


def _write_levels(dirpath, heights, pressures=None, name="SLC_2024031300.csv"):
    """Write a sounding with these heights, in this order, with linear profiles."""
    n = len(heights)
    if pressures is None:
        pressures = np.linspace(868.0, 200.0, n)
    df = pd.DataFrame(
        {
            "pressure": pressures,
            "height": heights,
            "temperature": np.linspace(6.6, -56.0, n),
            "dewpoint": -10.0,
            "direction": 180.0,
            "speed": 5.0,
            "u_wind": 0.0,
            "v_wind": -5.0,
            "station": "SLC",
            "time": "2024-03-13 00:00:00",
            "elevation": 1289.0,
        }
    )
    path = dirpath / name
    df.to_csv(path, index=False)
    return path


def _wrap_warnings(caplog):
    return [
        r for r in caplog.records if r.levelname == "WARNING" and "wrap" in r.message
    ]


class TestWrappedHeights:
    """Heights that wrap at 10 km are unwrapped as they are read (#179)."""

    def test_one_wrap_adds_10_km_to_every_level_after_it(self, tmp_path, caplog):
        heights = [1289.0, 1460.0, 5700.0, 9200.0, 9998.0, 96.0, 270.0, 1340.0]
        path = _write_levels(tmp_path, heights)
        snd = soundings.Sounding(str(path))
        assert snd.data["height"].tolist() == [
            1289.0, 1460.0, 5700.0, 9200.0, 9998.0, 10096.0, 10270.0, 11340.0,
        ]  # fmt: skip
        (record,) = _wrap_warnings(caplog)
        assert "SLC_2024031300.csv" in record.message
        assert "9998 m to 96 m" in record.message

    def test_two_wraps_add_10_km_each(self, tmp_path, caplog):
        heights = [1289.0, 9998.0, 96.0, 5000.0, 9990.0, 40.0, 500.0]
        path = _write_levels(tmp_path, heights)
        snd = soundings.Sounding(str(path))
        assert snd.data["height"].tolist() == [
            1289.0, 9998.0, 10096.0, 15000.0, 19990.0, 20040.0, 20500.0,
        ]  # fmt: skip
        (record,) = _wrap_warnings(caplog)
        assert "(2 in the file)" in record.message

    def test_small_falls_are_kept(self, tmp_path, caplog):
        # A balloon pushed down: 10 to 50 m lower than the level before
        heights = [1289.0, 2300.0, 2290.0, 2600.0, 2550.0, 3000.0]
        path = _write_levels(tmp_path, heights)
        snd = soundings.Sounding(str(path))
        assert snd.data["height"].tolist() == heights
        assert not _wrap_warnings(caplog)

    @pytest.mark.parametrize(
        ("fall", "wrapped"), [(8900.0, False), (9000.0, False), (9100.0, True)]
    )
    def test_a_wrap_is_a_fall_of_more_than_9_km(self, tmp_path, caplog, fall, wrapped):
        heights = [1289.0, 9500.0, 9500.0 - fall, 1000.0]
        path = _write_levels(tmp_path, heights)
        snd = soundings.Sounding(str(path))
        added = 10_000.0 if wrapped else 0.0
        assert snd.data["height"].tolist() == [
            1289.0, 9500.0, 9500.0 - fall + added, 1000.0 + added,
        ]  # fmt: skip
        assert len(_wrap_warnings(caplog)) == int(wrapped)

    def test_rising_heights_are_unchanged(self, tmp_path, caplog):
        path = _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01"))
        snd = soundings.Sounding(str(path))
        pd.testing.assert_series_equal(snd.data["height"], pd.read_csv(path)["height"])
        assert not _wrap_warnings(caplog)

    def test_a_level_without_a_height_is_skipped(self, tmp_path, caplog):
        heights = [1289.0, np.nan, 9998.0, np.nan, 96.0, 270.0]
        path = _write_levels(tmp_path, heights)
        height = soundings.Sounding(str(path)).data["height"]
        np.testing.assert_array_equal(
            height.to_numpy(), [1289.0, np.nan, 9998.0, np.nan, 10096.0, 10270.0]
        )
        assert len(_wrap_warnings(caplog)) == 1

    def test_interpolation_runs_through_the_levels_below_the_wrap(self, tmp_path):
        # The issue's sounding: 1389 m lies between the 1289 m and 1460 m levels
        rows = [
            (868, 1289), (850, 1460), (800, 1948), (700, 3012), (500, 5700),
            (300, 9200), (261, 9998), (257, 96), (250, 270), (230, 1340), (215, 1700),
        ]  # fmt: skip
        temperature = [6.6, 4.2, 1.1, -5.1, -20.0, -45.0, -50.0, -51.0, -52.0, -54.0, -56.0]  # fmt: skip
        path = _write_levels(
            tmp_path, [float(h) for _, h in rows], [float(p) for p, _ in rows]
        )
        df = pd.read_csv(path).assign(temperature=temperature)
        df.to_csv(path, index=False)
        ds = soundings.Sounding(str(path)).interpolate(stop=2000, interval=100)
        at = ds.sel(height=1389.0).isel(time=0)
        weight = 100.0 / 171.0
        assert at.pressure.item() == pytest.approx(868 + weight * (850 - 868))
        assert at.temperature.item() == pytest.approx(6.6 + weight * (4.2 - 6.6))

    def test_get_soundings_reads_the_unwrapped_heights(self, tmp_path, caplog):
        # Temperatures 6.6, -9.05, -24.7, -40.35 and -56 degC
        heights = [1289.0, 3000.0, 9998.0, 96.0, 2000.0]
        _write_levels(tmp_path, heights)
        df = soundings.get_soundings("SLC", sounding_dir=str(tmp_path), driver="pandas")
        assert df["height"].tolist() == [1289.0, 3000.0, 9998.0, 10096.0, 12000.0]
        ds = soundings.get_soundings("SLC", sounding_dir=str(tmp_path))
        # Read as 2000 m, the last level would sit between 1289 and 3000 m
        expected = 6.6 + (1999.0 - 1289.0) / (3000.0 - 1289.0) * (-9.05 - 6.6)
        assert ds.temperature.sel(height=1999.0).item() == pytest.approx(expected)
        assert any("SLC_2024031300.csv" in r.message for r in _wrap_warnings(caplog))


class TestInterpolateStart:
    """The levels start at each station's own ground (#117), not at SLC's."""

    def test_slc_default_is_unchanged(self, tmp_path):
        path = _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01"))
        ds = soundings.Sounding(str(path)).interpolate()
        assert ds.height.values[0] == 1289.0
        assert ds.height.values[-1] == 4999.0
        assert ds.sizes["height"] == 372
        assert ds.attrs["notes"] == "Interpolated to 1289-5000m at 10m intervals."

    def test_low_station_keeps_its_lowest_levels(self, tmp_path):
        # A station at 300 m used to lose everything below 1289 m
        path = _write_sounding(
            tmp_path, "OAK", pd.Timestamp("2024-01-01"), elevation=300.0, top=2000.0
        )
        snd = soundings.Sounding(str(path))
        ds = snd.interpolate(interval=100)
        T = ds.temperature.isel(time=0).to_series()
        assert T.index[0] == 300.0
        raw = snd.data.set_index("height")["temperature"]
        assert T.loc[300.0] == pytest.approx(raw.loc[300.0])
        assert T.loc[300.0:2000.0].notna().all()

    def test_high_station_has_no_levels_below_ground(self, tmp_path):
        # A station at 2000 m used to get 72 empty levels from 1289 to 1999 m
        path = _write_sounding(
            tmp_path, "XYZ", pd.Timestamp("2024-01-01"), elevation=2000.0, top=4000.0
        )
        ds = soundings.Sounding(str(path)).interpolate()
        T = ds.temperature.isel(time=0).to_series()
        assert T.index[0] == 2000.0
        assert T.index[-1] == 4990.0
        assert T.loc[:4000.0].notna().all()

    def test_file_without_elevation_starts_at_first_level(self, tmp_path):
        # Soundings downloaded from Wyoming today have no elevation column
        path = _write_sounding(
            tmp_path, "OAK", pd.Timestamp("2024-01-01"), elevation=3.0, top=1000.0
        )
        pd.read_csv(path).drop(columns="elevation").to_csv(path, index=False)
        snd = soundings.Sounding(str(path))
        assert not hasattr(snd, "elevation")
        ds = snd.interpolate(interval=50)
        assert ds.height.values[0] == 3.0
        assert ds.temperature.isel(time=0).to_series().loc[3.0] == pytest.approx(0.0)

    def test_without_elevation_a_wrong_height_does_not_move_the_start(self, tmp_path):
        # One SLC file has a level at 15 m further up: the first level is the
        # ground, not the lowest height
        path = _write_sounding(
            tmp_path, "OAK", pd.Timestamp("2024-01-01"), elevation=300.0, top=1000.0
        )
        df = pd.read_csv(path).drop(columns="elevation")
        df.loc[3, "height"] = 15.0
        df.to_csv(path, index=False)
        ds = soundings.Sounding(str(path)).interpolate(interval=50)
        assert ds.height.values[0] == 300.0

    def test_explicit_start_still_wins(self, tmp_path):
        path = _write_sounding(
            tmp_path, "OAK", pd.Timestamp("2024-01-01"), elevation=300.0
        )
        ds = soundings.Sounding(str(path)).interpolate(start=0, stop=500, interval=50)
        T = ds.temperature.isel(time=0).to_series()
        assert T.index.tolist() == list(np.arange(0.0, 500.0, 50.0))
        assert T.loc[:250.0].isna().all()  # below the ground
        assert T.loc[300.0] == pytest.approx(0.0)

    def test_get_soundings_starts_at_the_station_ground(self, tmp_path):
        times = pd.date_range("2024-01-01 00:00", periods=2, freq="12h")
        for t in times:
            _write_sounding(tmp_path, "OAK", t, elevation=300.0)
        ds = soundings.get_soundings("OAK", sounding_dir=str(tmp_path))
        assert ds.height.values[0] == 300.0
        assert ds.height.values[-1] == 4990.0
        assert ds.temperature.sel(height=300.0).notnull().all()

    def test_get_soundings_shares_one_evenly_spaced_grid(self, tmp_path):
        # Two files whose elevations differ by less than the spacing: one grid
        # from the lower ground, not the union of two grids 3 m apart
        _write_sounding(
            tmp_path, "OAK", pd.Timestamp("2024-01-01 00:00"), elevation=300.0
        )
        _write_sounding(
            tmp_path, "OAK", pd.Timestamp("2024-01-01 12:00"), elevation=303.0
        )
        ds = soundings.get_soundings("OAK", sounding_dir=str(tmp_path))
        assert ds.height.values[0] == 300.0
        np.testing.assert_array_equal(np.diff(ds.height.values), 10.0)
        T = ds.temperature.to_pandas()
        assert np.isnan(T.iloc[1].loc[300.0])  # below the second station's ground
        assert T.iloc[1].loc[310.0:2900.0].notna().all()


class TestGetSoundings:
    def test_start_is_inclusive_and_other_files_skipped(self, tmp_path):
        times = pd.date_range("2024-01-01 00:00", periods=3, freq="12h")
        for t in times:
            _write_sounding(tmp_path, "SLC", t)
        (tmp_path / "README.txt").write_text("not a sounding")
        ds = soundings.get_soundings(
            "SLC",
            start=times[0].to_pydatetime(),
            end=times[-1].to_pydatetime(),
            sounding_dir=str(tmp_path),
        )
        assert ds.sizes["time"] == 3

    def test_months_filter_applies_to_existing_files(self, tmp_path):
        for t in ["2024-01-15 00:00", "2024-02-15 00:00", "2024-03-15 00:00"]:
            _write_sounding(tmp_path, "SLC", pd.Timestamp(t))
        ds = soundings.get_soundings("SLC", sounding_dir=str(tmp_path), months=[1, 3])
        assert sorted(pd.DatetimeIndex(ds.time.values).month) == [1, 3]

    def test_misspelled_argument_raises(self, tmp_path):
        # get_soundings once took **kwargs and ignored them: month=[1] read every month
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-15 00:00"))
        with pytest.raises(TypeError, match="month"):
            soundings.get_soundings("SLC", sounding_dir=str(tmp_path), month=[1])

    def test_string_start_end(self, tmp_path):
        for t in pd.date_range("2024-01-01 00:00", periods=3, freq="12h"):
            _write_sounding(tmp_path, "SLC", t)
        ds = soundings.get_soundings(
            "SLC",
            start="2024-01-01 12:00",
            end="2024-01-02",
            sounding_dir=str(tmp_path),
        )
        assert ds.sizes["time"] == 2

    def test_tz_aware_start_end(self, tmp_path):
        # tz-aware bounds are converted to UTC before comparing with the
        # (naive UTC) file times
        for t in pd.date_range("2024-01-01 00:00", periods=3, freq="12h"):
            _write_sounding(tmp_path, "SLC", t)
        ds = soundings.get_soundings(
            "SLC",
            start=pd.Timestamp("2024-01-01 05:00", tz="America/Denver"),  # 12Z
            end=dt.datetime(2024, 1, 2, tzinfo=dt.UTC),
            sounding_dir=str(tmp_path),
        )
        assert list(pd.DatetimeIndex(ds.time.values)) == [
            pd.Timestamp("2024-01-01 12:00"),
            pd.Timestamp("2024-01-02 00:00"),
        ]

    def test_missing_dir_raises(self, tmp_path):
        with pytest.raises(ValueError, match="No soundings found"):
            soundings.get_soundings("SLC", sounding_dir=str(tmp_path / "missing"))

    def test_reads_only_the_requested_station(self, tmp_path):
        t = pd.Timestamp("2024-01-15 12:00")
        _write_sounding(tmp_path, "SLC", t, elevation=1289.0)
        _write_sounding(tmp_path, "BOI", t, elevation=874.0)
        for driver in ["xarray", "pandas"]:
            out = soundings.get_soundings(
                "SLC", sounding_dir=str(tmp_path), driver=driver
            )
            times = out.time.values if driver == "xarray" else out.time.unique()
            assert len(times) == 1
        ds = soundings.get_soundings("SLC", sounding_dir=str(tmp_path))
        assert ds.attrs["station"] == "SLC"
        assert ds.height.values[0] == 1289.0  # not BOI's lower ground
        assert (
            soundings.get_soundings("BOI", sounding_dir=str(tmp_path)).sizes["time"]
            == 1
        )

    def test_station_with_no_files_in_a_shared_folder_raises(self, tmp_path):
        _write_sounding(tmp_path, "BOI", pd.Timestamp("2024-01-15 12:00"))
        with pytest.raises(ValueError, match="No soundings found"):
            soundings.get_soundings("SLC", sounding_dir=str(tmp_path))

    def test_stop_and_interval_reach_the_profiles(self, tmp_path):
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-15 12:00"), top=12000.0)
        ds = soundings.get_soundings(
            "SLC", sounding_dir=str(tmp_path), stop=12000, interval=50
        )
        assert ds.height.values[0] == 1289.0
        assert ds.height.values[-1] == 11989.0
        np.testing.assert_array_equal(np.diff(ds.height.values), 50.0)
        assert ds.temperature.notnull().all()

    def test_default_dir_is_env_root_plus_station(self, tmp_path, monkeypatch):
        (tmp_path / "SLC").mkdir()
        _write_sounding(tmp_path / "SLC", "SLC", pd.Timestamp("2024-01-01"))
        monkeypatch.setenv("LAIR_SOUNDING_DIR", str(tmp_path))
        ds = soundings.get_soundings("SLC")
        assert ds.sizes["time"] == 1

    def test_unset_env_raises(self, monkeypatch):
        monkeypatch.delenv("LAIR_SOUNDING_DIR", raising=False)
        with pytest.raises(ValueError, match="LAIR_SOUNDING_DIR"):
            soundings.get_soundings("SLC")

    def test_nothing_in_range_raises(self, tmp_path):
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01"))
        with pytest.raises(ValueError, match="No soundings found"):
            soundings.get_soundings(
                "SLC", start=dt.datetime(2025, 1, 1), sounding_dir=str(tmp_path)
            )


class TestDownloadSoundings:
    @pytest.fixture
    def requested(self, monkeypatch):
        """Record the times download_soundings asks for, without any network."""
        times = []
        monkeypatch.setattr(
            soundings,
            "download_sounding",
            lambda station, date, sounding_dir=None: times.append(pd.Timestamp(date)),
        )
        return times

    def test_times_snap_to_00z_12z(self, requested):
        soundings.download_soundings(
            "SLC", dt.datetime(2024, 1, 1, 6), dt.datetime(2024, 1, 2, 6)
        )
        assert requested == [
            pd.Timestamp("2024-01-01 12:00"),
            pd.Timestamp("2024-01-02 00:00"),
        ]

    def test_bounds_on_synoptic_times_are_inclusive(self, requested):
        soundings.download_soundings("SLC", "2024-01-01 00:00", "2024-01-01 12:00")
        assert requested == [
            pd.Timestamp("2024-01-01 00:00"),
            pd.Timestamp("2024-01-01 12:00"),
        ]

    def test_tz_aware_bounds_are_utc(self, requested):
        # 17:00 MST is 00Z the next day
        soundings.download_soundings(
            "SLC",
            pd.Timestamp("2024-01-01 17:00", tz="America/Denver"),
            pd.Timestamp("2024-01-02 05:00", tz="America/Denver"),
        )
        assert requested == [
            pd.Timestamp("2024-01-02 00:00"),
            pd.Timestamp("2024-01-02 12:00"),
        ]

    def test_months_filter(self, requested):
        soundings.download_soundings(
            "SLC", "2024-01-31 00:00", "2024-02-01 12:00", months=[2]
        )
        assert requested == [
            pd.Timestamp("2024-02-01 00:00"),
            pd.Timestamp("2024-02-01 12:00"),
        ]


def _with_units(df, units):
    """Set ``df.units`` the way siphon does (a plain attribute, not a column)."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "Pandas doesn't allow columns to be created", UserWarning
        )
        df.units = units
    return df


#: What siphon 0.9 reports for the columns (the winds in knots)
SIPHON_UNITS = {
    "pressure": "hPa",
    "height": "meter",
    "temperature": "degC",
    "dewpoint": "degC",
    "direction": "degrees",
    "speed": "knot",
    "u_wind": "knot",
    "v_wind": "knot",
    "station": None,
    "time": None,
    "latitude": "degrees",
    "longitude": "degrees",
    "elevation": "meter",
    "pw": "millimeter",
}


def _wyoming_frame(date, station="SLC"):
    """A frame shaped like siphon's ``WyomingUpperAir.request_data`` output."""
    df = pd.DataFrame(
        {
            "pressure": [870.0, 850.0, 700.0],
            "height": [1289.0, 1480.0, 3050.0],
            "temperature": [2.0, 0.5, -12.0],
            "dewpoint": [-3.0, -4.0, -20.0],
            "direction": [180.0, 200.0, 250.0],
            "speed": [5.0, 8.0, 20.0],
            "u_wind": [0.0, 2.7, 18.8],
            "v_wind": [5.0, 7.5, 6.8],
            "station": station,
            "station_number": 72572,
            "time": pd.Timestamp(date),
            "latitude": 40.77,
            "longitude": -111.95,
            "elevation": 1289.0,
            "pw": 9.5,
        }
    )
    return _with_units(df, dict(SIPHON_UNITS))


def _current_frame(date, station="SLC", wind_unit="m/s"):
    """
    A frame shaped like siphon 0.11's output for Wyoming's current service.

    The winds are in ``wind_unit`` (siphon 0.11 says m/s), there is no
    ``elevation``, ``pw`` or ``station_number``, and the service's new columns
    ``relative_humidity`` and ``mixing_ratio`` are there.
    """
    df = _wyoming_frame(date, station).drop(
        columns=["elevation", "pw", "station_number"]
    )
    df["relative_humidity"] = [70.0, 75.0, 40.0]
    df["mixing_ratio"] = [3.0, 3.2, 1.0]
    winds = dict.fromkeys(["speed", "u_wind", "v_wind"], wind_unit)
    return _with_units(df, {**SIPHON_UNITS, **winds})


class _FakeWyoming:
    """
    Stand-in for siphon's WyomingUpperAir: records requests, no network.

    ``requests`` holds each (time, station); ``formatted`` the time as siphon
    writes it into the request URL, which the server reads as UTC.
    ``errors`` maps a request time to a list of exceptions raised by successive
    requests for it, before the data is returned. ``frame`` builds the response
    from the time and the station.
    """

    def __init__(self, errors=None, frame=None):
        self.requests = []
        self.formatted = []
        self.errors = errors or {}
        self.frame = frame or _wyoming_frame

    def request_data(self, time, site_id):
        self.requests.append((pd.Timestamp(time), site_id))
        self.formatted.append(f"{time:%Y-%m-%d %H:%M:%S}")
        pending = self.errors.get(pd.Timestamp(time))
        if pending:
            raise pending.pop(0)
        return self.frame(time, site_id)


class TestDownloadSounding:
    """download_sounding with siphon's Wyoming client stubbed out."""

    @pytest.fixture
    def wyoming(self, monkeypatch):
        fake = _FakeWyoming()
        monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
        return fake

    def test_writes_csv_that_sounding_reads(self, tmp_path, wyoming):
        date = dt.datetime(2024, 1, 1, 12)
        path = soundings.download_sounding("SLC", date, str(tmp_path))

        assert path == tmp_path / "SLC_2024010112.csv"
        assert wyoming.requests == [(pd.Timestamp(date), "SLC")]
        snd = soundings.Sounding(path)
        assert snd.station == "SLC"
        assert snd.time == date
        assert snd.pw == pytest.approx(9.5)
        assert snd.data["height"].tolist() == [1289.0, 1480.0, 3050.0]
        # Metadata columns become attributes, not data columns
        assert "station_number" not in snd.data.columns

    def test_existing_file_is_not_requested_again(self, tmp_path, wyoming):
        date = dt.datetime(2024, 1, 1, 12)
        soundings.download_sounding("SLC", date, str(tmp_path))
        soundings.download_sounding("SLC", date, str(tmp_path))
        assert len(wyoming.requests) == 1

    def test_default_sounding_dir_is_env_root_plus_station(
        self, tmp_path, monkeypatch, wyoming
    ):
        monkeypatch.setenv("LAIR_SOUNDING_DIR", str(tmp_path))
        path = soundings.download_sounding("SLC", dt.datetime(2024, 1, 1))
        assert path == tmp_path / "SLC" / "SLC_2024010100.csv"
        assert (tmp_path / "SLC" / "SLC_2024010100.csv").is_file()

    @pytest.mark.parametrize(
        ("date", "utc"),
        [
            pytest.param(dt.datetime(2024, 1, 15, 12), "2024-01-15 12", id="naive"),
            pytest.param(
                dt.datetime(2024, 1, 15, 12, tzinfo=dt.UTC), "2024-01-15 12", id="utc"
            ),
            pytest.param(
                dt.datetime(2024, 1, 15, 5, tzinfo=dt.timezone(dt.timedelta(hours=-7))),
                "2024-01-15 12",
                id="fixed-offset-datetime",
            ),
            pytest.param(
                pd.Timestamp("2024-01-15 05:00", tz="America/Denver"),
                "2024-01-15 12",
                id="mst",
            ),
            pytest.param(
                pd.Timestamp("2024-07-15 06:00", tz="America/Denver"),
                "2024-07-15 12",
                id="mdt",
            ),
            # The local date and the UTC date differ: 17:00 MST is 00 UTC the next day
            pytest.param(
                pd.Timestamp("2024-01-15 17:00", tz="America/Denver"),
                "2024-01-16 00",
                id="utc-date-is-next-day",
            ),
        ],
    )
    def test_time_is_requested_and_named_in_utc(self, tmp_path, wyoming, date, utc):
        # Naive times are UTC; aware ones are converted before the request
        # (Wyoming reads the time as UTC) and before the file is named
        expected = pd.Timestamp(f"{utc}:00")
        path = soundings.download_sounding("SLC", date, str(tmp_path))

        assert wyoming.formatted == [f"{expected:%Y-%m-%d %H:%M:%S}"]
        assert path == tmp_path / f"SLC_{expected:%Y%m%d%H}.csv"
        assert soundings.Sounding(path).time == expected.to_pydatetime()

    def test_same_instant_in_two_zones_is_one_file(self, tmp_path, wyoming):
        soundings.download_sounding("SLC", dt.datetime(2024, 1, 15, 12), str(tmp_path))
        soundings.download_sounding(
            "SLC", pd.Timestamp("2024-01-15 05:00", tz="America/Denver"), str(tmp_path)
        )
        assert len(wyoming.requests) == 1
        assert sorted(p.name for p in tmp_path.iterdir()) == ["SLC_2024011512.csv"]


#: Knots in one unit of speed: a knot is 1852 m per hour
KNOTS_PER = {
    "knot": 1.0,
    "m/s": 3600 / 1852,
    "meter/second": 3600 / 1852,
    "km/h": 1000 / 1852,
    "mph": 1609.344 / 1852,
}


class TestDownloadSoundingUnits:
    """A downloaded file is in knots, with an elevation, whatever siphon sent (#98)."""

    WINDS = ["speed", "u_wind", "v_wind"]

    @pytest.fixture
    def download(self, tmp_path, monkeypatch):
        """Download one sounding from a fake siphon that answers with ``frame``."""

        def download(frame):
            fake = _FakeWyoming(frame=frame)
            monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
            date = dt.datetime(2024, 1, 15, 12)
            return soundings.download_sounding("SLC", date, str(tmp_path))

        return download

    @pytest.mark.parametrize("unit", list(KNOTS_PER))
    def test_winds_are_converted_to_knots(self, download, unit):
        date = pd.Timestamp("2024-01-15 12:00")
        sent = _current_frame(date, wind_unit=unit)
        path = download(lambda *_: sent)

        saved = pd.read_csv(path)
        for column in self.WINDS:
            np.testing.assert_allclose(
                saved[column], sent[column] * KNOTS_PER[unit], rtol=1e-12
            )
        # Only the winds change: direction is an angle, the rest keep their units
        for column in ["pressure", "height", "temperature", "dewpoint", "direction"]:
            np.testing.assert_array_equal(saved[column], sent[column])

    def test_knots_stay_as_they_are(self, download):
        # A siphon that reports knots (0.9 did) has its values saved untouched
        date = pd.Timestamp("2024-01-15 12:00")
        sent = _wyoming_frame(date)
        path = download(lambda *_: sent)
        saved = pd.read_csv(path)
        for column in self.WINDS:
            assert saved[column].tolist() == sent[column].tolist()

    def test_sounding_reads_the_winds_in_knots(self, download):
        # 10 m/s from the south is 19.4 knots in Sounding.data and in the
        # interpolated profile, the unit Sounding.units names
        def frame(date, station):
            df = _current_frame(date, station)
            df["speed"], df["u_wind"], df["v_wind"] = 10.0, 0.0, 10.0
            return df

        snd = soundings.Sounding(download(frame))
        assert snd.units["speed"] == "knot"
        assert snd.data["speed"].tolist() == pytest.approx([19.438444924] * 3)
        ds = snd.interpolate(start=1289, stop=1400, interval=10)
        assert ds.speed.isel(time=0, height=0).item() == pytest.approx(19.438444924)
        assert ds.v_wind.isel(time=0, height=0).item() == pytest.approx(19.438444924)

    def test_a_frame_without_some_wind_columns_converts_the_rest(self, download):
        # Only the speed is there: it is converted, and no wind column is made up
        date = pd.Timestamp("2024-01-15 12:00")
        full = _current_frame(date)
        sent = _with_units(full.drop(columns=["u_wind", "v_wind"]), dict(full.units))
        saved = pd.read_csv(download(lambda *_: sent))
        assert saved["speed"].tolist() == pytest.approx(
            (sent["speed"] * 3600 / 1852).tolist()
        )
        assert "u_wind" not in saved.columns and "v_wind" not in saved.columns

    def test_the_original_frame_is_not_changed(self, download):
        date = pd.Timestamp("2024-01-15 12:00")
        sent = _current_frame(date)
        before = sent.copy()
        download(lambda *_: sent)
        pd.testing.assert_frame_equal(sent, before)
        assert "elevation" not in sent.columns

    @pytest.mark.parametrize(
        "unit", ["wibble", "degC", "hPa", "m/", "dimensionless", "", None]
    )
    def test_an_unknown_unit_raises_and_saves_nothing(self, tmp_path, download, unit):
        date = pd.Timestamp("2024-01-15 12:00")
        sent = _current_frame(date, wind_unit=unit)
        with pytest.raises(ValueError, match="'speed'"):
            download(lambda *_: sent)
        assert list(tmp_path.iterdir()) == []

    def test_the_error_names_the_column_and_the_unit(self, download):
        date = pd.Timestamp("2024-01-15 12:00")
        sent = _current_frame(date)
        sent.units["v_wind"] = "wibble"  # speed and u_wind are fine
        with pytest.raises(ValueError, match="'v_wind' column in 'wibble'"):
            download(lambda *_: sent)

    def test_missing_units_raise(self, tmp_path, download):
        # A siphon that sets no units at all, and one that lacks the u_wind unit
        date = pd.Timestamp("2024-01-15 12:00")
        bare = _current_frame(date)
        del bare.units
        with pytest.raises(ValueError, match="no unit.*'speed'"):
            download(lambda *_: bare)

        partial = _current_frame(date)
        del partial.units["u_wind"]
        with pytest.raises(ValueError, match="no unit.*'u_wind'"):
            download(lambda *_: partial)
        assert list(tmp_path.iterdir()) == []

    def test_download_soundings_does_not_swallow_an_unknown_unit(
        self, tmp_path, monkeypatch
    ):
        fake = _FakeWyoming(frame=lambda t, s: _current_frame(t, s, wind_unit="wibble"))
        monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
        with pytest.raises(ValueError, match="'wibble'"):
            soundings.download_soundings(
                "SLC", "2024-01-15 00:00", "2024-01-15 12:00", str(tmp_path)
            )

    def test_elevation_is_the_first_level_when_siphon_sends_none(self, download):
        date = pd.Timestamp("2024-01-15 12:00")
        snd = soundings.Sounding(download(lambda t, s: _current_frame(t, s)))
        assert snd.elevation == 1289.0
        assert not hasattr(snd, "pw")
        assert not hasattr(snd, "station_number")
        # The new columns and the interpolated profile's attributes
        assert {"relative_humidity", "mixing_ratio"} <= set(snd.data.columns)
        assert snd.interpolate().attrs["elevation"] == 1289.0
        assert snd.time == date.to_pydatetime()

    def test_elevation_is_the_first_level_not_the_lowest(self, download):
        def frame(date, station):
            df = _current_frame(date, station)
            df["height"] = [300.0, 15.0, 1000.0]  # a wrong height after the ground
            return df

        assert soundings.Sounding(download(frame)).elevation == 300.0

    def test_elevation_siphon_sends_is_kept(self, download):
        def frame(date, station):
            df = _current_frame(date, station)
            df["elevation"] = 1300.0  # not the height of the first level, 1289
            return df

        assert soundings.Sounding(download(frame)).elevation == 1300.0

    def test_get_soundings_reads_a_downloaded_sounding(self, tmp_path, monkeypatch):
        # What valleyheatdeficit needs: the elevation in the profile's attributes,
        # and winds that are knots like the soundings saved before
        fake = _FakeWyoming(frame=lambda t, s: _current_frame(t, s))
        monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
        ds = soundings.get_soundings(
            "SLC",
            start="2024-01-15 12:00",
            end="2024-01-15 12:00",
            sounding_dir=str(tmp_path),
            download=True,
        )
        assert ds.attrs["elevation"] == 1289.0
        raw_speed = _current_frame(pd.Timestamp("2024-01-15 12:00")).speed
        assert ds.speed.isel(time=0, height=0).item() == pytest.approx(
            raw_speed.iloc[0] * 3600 / 1852
        )


class TestDownloadSoundingsErrors:
    """How download_soundings treats the errors siphon raises."""

    START, END = "2024-01-01 00:00", "2024-01-02 00:00"  # 00Z, 12Z, 00Z

    def _run(self, tmp_path, monkeypatch, errors):
        fake = _FakeWyoming(errors)
        monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
        sleeps = []
        monkeypatch.setattr(soundings, "sleep", sleeps.append)
        soundings.download_soundings("SLC", self.START, self.END, str(tmp_path))
        return fake, sleeps

    @staticmethod
    def _saved(tmp_path):
        return sorted(p.name for p in tmp_path.iterdir())

    def test_no_data_is_skipped(self, tmp_path, monkeypatch, caplog):
        noon = pd.Timestamp("2024-01-01 12:00")
        errors = {noon: [ValueError("No data available for 2024-01-01 12Z")]}
        _, sleeps = self._run(tmp_path, monkeypatch, errors)
        assert self._saved(tmp_path) == ["SLC_2024010100.csv", "SLC_2024010200.csv"]
        assert sleeps == []
        assert "No data available" in caplog.text

    def test_index_error_is_skipped(self, tmp_path, monkeypatch):
        # siphon raises IndexError on some malformed/empty responses
        noon = pd.Timestamp("2024-01-01 12:00")
        self._run(tmp_path, monkeypatch, {noon: [IndexError("list index")]})
        assert self._saved(tmp_path) == ["SLC_2024010100.csv", "SLC_2024010200.csv"]

    def test_other_value_error_is_raised(self, tmp_path, monkeypatch):
        noon = pd.Timestamp("2024-01-01 12:00")
        with pytest.raises(ValueError, match="bad station"):
            self._run(tmp_path, monkeypatch, {noon: [ValueError("bad station")]})
        # The sounding before the failure was kept
        assert self._saved(tmp_path) == ["SLC_2024010100.csv"]

    def test_server_busy_is_retried(self, tmp_path, monkeypatch):
        import requests

        noon = pd.Timestamp("2024-01-01 12:00")
        busy = requests.exceptions.HTTPError("503: Please try again later.")
        fake, sleeps = self._run(tmp_path, monkeypatch, {noon: [busy, busy]})
        # Retried in place (same time, before moving on), after a pause that doubles
        assert [t for t, _ in fake.requests] == [
            pd.Timestamp("2024-01-01 00:00"),
            noon,
            noon,
            noon,
            pd.Timestamp("2024-01-02 00:00"),
        ]
        assert sleeps == [2, 4]
        assert len(self._saved(tmp_path)) == 3

    def test_server_busy_for_good_raises_after_ten_requests(
        self, tmp_path, monkeypatch
    ):
        import requests

        noon = pd.Timestamp("2024-01-01 12:00")
        busy = requests.exceptions.HTTPError("503: Please try again later.")
        fake = _FakeWyoming({noon: [busy] * 50})  # never stops saying so
        monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
        sleeps = []
        monkeypatch.setattr(soundings, "sleep", sleeps.append)

        with pytest.raises(
            requests.exceptions.HTTPError, match="SLC.*2024-01-01 12:00"
        ):
            soundings.download_soundings("SLC", self.START, self.END, str(tmp_path))

        # 10 requests for the noon sounding, a doubling pause between them, and
        # the one after it never asked for
        requested = [t for t, _ in fake.requests]
        assert requested.count(noon) == 10
        assert pd.Timestamp("2024-01-02 00:00") not in requested
        assert sleeps == [2**n for n in range(1, 10)]

    def test_other_http_error_is_raised(self, tmp_path, monkeypatch):
        import requests

        noon = pd.Timestamp("2024-01-01 12:00")
        error = requests.exceptions.HTTPError("404: Not Found")
        with pytest.raises(requests.exceptions.HTTPError, match="404"):
            self._run(tmp_path, monkeypatch, {noon: [error]})


class TestDownloadSoundingsSiphonErrors:
    """
    The HTTP errors siphon wraps, as the installed siphon wraps them.

    Only the HTTP GET is replaced, so what ``WyomingUpperAir`` makes of an
    HTTPError (siphon 0.11 raises an empty ``ValueError`` chained to it) is the
    installed siphon's own.
    """

    START, END = "2024-01-01 00:00", "2024-01-02 00:00"  # 00Z, 12Z, 00Z

    @staticmethod
    def _csv(time):
        """Wyoming's CSV for a sounding: what siphon reads."""
        return (
            "pressure_hPa,geopotential height_m,temperature_degC,"
            "dew point temperature_degC,wind direction_degree,wind speed_m/s,"
            "time,latitude,longitude\n"
            f"870,1289,2,-3,180,5,{time},40.77,-111.95\n"
            f"700,3050,-12,-20,250,10,{time},40.77,-111.95\n"
        )

    def _run(self, tmp_path, monkeypatch, errors):
        """Download three soundings; ``errors`` maps a time to its pending errors."""
        import re
        from types import SimpleNamespace

        import requests
        from siphon.http_util import HTTPEndPoint

        def get_path(_endpoint, path, params=None):
            time = re.search(r"datetime=([\d-]+ [\d:]+)&", path).group(1)
            pending = errors.get(time[:16])
            if pending:
                # siphon's own wording of a failed request
                raise requests.HTTPError(
                    f"Error accessing {path}\nServer Error ({pending.pop(0)})"
                )
            return SimpleNamespace(text=self._csv(time))

        monkeypatch.setattr(HTTPEndPoint, "get_path", get_path)
        sleeps = []
        monkeypatch.setattr(soundings, "sleep", sleeps.append)
        soundings.download_soundings("SLC", self.START, self.END, str(tmp_path))
        return sleeps

    @staticmethod
    def _saved(tmp_path):
        return sorted(p.name for p in tmp_path.iterdir())

    @pytest.mark.parametrize(
        "status", [" 503: Please try again later", " 503: Service Unavailable"]
    )
    def test_a_busy_server_is_retried(self, tmp_path, monkeypatch, status):
        sleeps = self._run(tmp_path, monkeypatch, {"2024-01-01 12:00": [status] * 2})
        assert sleeps == [2, 4]
        assert len(self._saved(tmp_path)) == 3

    def test_a_missing_sounding_is_skipped(self, tmp_path, monkeypatch):
        errors = {"2024-01-01 12:00": [" 404: No data available"]}
        sleeps = self._run(tmp_path, monkeypatch, errors)
        assert sleeps == []
        assert self._saved(tmp_path) == ["SLC_2024010100.csv", "SLC_2024010200.csv"]

    def test_another_http_error_stops_with_its_status(self, tmp_path, monkeypatch):
        import requests

        errors = {"2024-01-01 12:00": [" 500: Internal Server Error"]}
        with pytest.raises(requests.exceptions.HTTPError, match="500: Internal"):
            self._run(tmp_path, monkeypatch, errors)
        assert self._saved(tmp_path) == ["SLC_2024010100.csv"]


class TestGetSoundingsDownloads:
    """``get_soundings`` downloads only with ``download=True``."""

    @pytest.fixture
    def wyoming(self, monkeypatch):
        fake = _FakeWyoming()
        monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
        return fake

    def test_empty_dir_downloads_then_reads(self, tmp_path, monkeypatch):
        fake = _FakeWyoming()
        monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
        station_dir = tmp_path / "SLC"  # does not exist yet
        ds = soundings.get_soundings(
            "SLC",
            start="2024-01-01 00:00",
            end="2024-01-01 12:00",
            sounding_dir=str(station_dir),
            download=True,
        )
        assert len(fake.requests) == 2
        assert list(pd.DatetimeIndex(ds.time.values)) == [
            pd.Timestamp("2024-01-01 00:00"),
            pd.Timestamp("2024-01-01 12:00"),
        ]
        # The downloaded profile is interpolated onto the default height grid
        T = ds.temperature.isel(time=0).to_series()
        assert T.loc[1289.0] == pytest.approx(2.0)
        assert T.loc[3049.0] == pytest.approx(-12.0 + 1 / 1570 * 12.5, abs=1e-6)
        assert np.isnan(T.loc[3059.0])  # above the top level

    @pytest.mark.parametrize("make_dir", [False, True], ids=["missing", "empty"])
    def test_default_downloads_nothing(self, tmp_path, wyoming, make_dir):
        # The folder is missing or empty: the old default downloaded
        station_dir = tmp_path / "SLC"
        if make_dir:
            station_dir.mkdir()
        with pytest.raises(ValueError, match="No soundings found") as info:
            soundings.get_soundings(
                "SLC",
                start="2024-01-01 00:00",
                end="2024-01-01 12:00",
                sounding_dir=str(station_dir),
            )
        assert wyoming.requests == []
        assert station_dir.exists() is make_dir  # reading creates no folder
        # The error names the folder and how to download
        assert str(station_dir) in str(info.value)
        assert "download=True" in str(info.value)

    def test_default_downloads_nothing_for_a_period_the_dir_lacks(
        self, tmp_path, wyoming
    ):
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01 00:00"))
        with pytest.raises(ValueError, match="download=True"):
            soundings.get_soundings(
                "SLC",
                start="2024-02-01",
                end="2024-02-02",
                sounding_dir=str(tmp_path),
            )
        assert wyoming.requests == []
        assert [p.name for p in tmp_path.iterdir()] == ["SLC_2024010100.csv"]

    def test_default_reads_what_is_there_without_downloading(self, tmp_path, wyoming):
        # A gap inside the period is not filled
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01 00:00"))
        ds = soundings.get_soundings(
            "SLC", start="2024-01-01", end="2024-01-02", sounding_dir=str(tmp_path)
        )
        assert ds.sizes["time"] == 1
        assert wyoming.requests == []

    def test_download_fills_the_missing_soundings(self, tmp_path, wyoming):
        # The folder holds one of the three soundings in the period
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01 12:00"))
        ds = soundings.get_soundings(
            "SLC",
            start="2024-01-01 00:00",
            end="2024-01-02 00:00",
            sounding_dir=str(tmp_path),
            download=True,
        )
        assert [t for t, _ in wyoming.requests] == [
            pd.Timestamp("2024-01-01 00:00"),
            pd.Timestamp("2024-01-02 00:00"),
        ]
        assert ds.sizes["time"] == 3

    def test_download_respects_months(self, tmp_path, wyoming):
        ds = soundings.get_soundings(
            "SLC",
            start="2024-01-31 12:00",
            end="2024-02-01 00:00",
            sounding_dir=str(tmp_path),
            months=[2],
            download=True,
        )
        assert [t for t, _ in wyoming.requests] == [pd.Timestamp("2024-02-01 00:00")]
        assert ds.sizes["time"] == 1

    @pytest.mark.parametrize(
        "dates", [{}, {"start": "2024-01-01"}, {"end": "2024-01-02"}]
    )
    def test_download_needs_start_and_end(self, tmp_path, wyoming, dates):
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01 00:00"))
        with pytest.raises(ValueError, match="start and end"):
            soundings.get_soundings(
                "SLC", sounding_dir=str(tmp_path), download=True, **dates
            )
        assert wyoming.requests == []

    def test_nothing_from_wyoming_raises_without_the_hint(self, tmp_path, monkeypatch):
        # Wyoming has no sounding for the period: asking again would not help
        error = ValueError("No data available for 2024-01-01 00Z")
        fake = _FakeWyoming({pd.Timestamp("2024-01-01 00:00"): [error]})
        monkeypatch.setattr("siphon.simplewebservice.wyoming.WyomingUpperAir", fake)
        with pytest.raises(ValueError, match="No soundings found") as info:
            soundings.get_soundings(
                "SLC",
                start="2024-01-01 00:00",
                end="2024-01-01 00:00",
                sounding_dir=str(tmp_path),
                download=True,
            )
        assert "download=True" not in str(info.value)


class TestGetSoundingsPandas:
    def test_pandas_driver_merges_raw_soundings(self, tmp_path):
        times = [pd.Timestamp("2024-01-01 00:00"), pd.Timestamp("2024-01-01 12:00")]
        for t in times:
            _write_sounding(tmp_path, "SLC", t, top=1500.0)
        df = soundings.get_soundings("SLC", sounding_dir=str(tmp_path), driver="pandas")
        assert isinstance(df, pd.DataFrame)
        # Raw levels 1289, 1389, 1489 m for each sounding, not interpolated
        assert len(df) == 6
        assert sorted(set(df["time"])) == [t.to_pydatetime() for t in times]
        assert (df["station"] == "SLC").all()
        assert (df["station_number"] == 72572).all()
        assert (df["pw"] == 10.0).all()
        assert sorted(df["height"].unique()) == [1289.0, 1389.0, 1489.0]

    @pytest.mark.parametrize("driver", ["pandas", "xarray"])
    def test_soundings_come_in_time_order_whatever_the_disk_lists_first(
        self, tmp_path, monkeypatch, driver
    ):
        # A gap filled later is written after the newer files, and a disk lists
        # files in its own order: pin the listing to the newest first
        hours = pd.date_range("2024-01-01", periods=4, freq="12h")
        for t in [hours[2], hours[3], hours[0], hours[1]]:
            _write_sounding(tmp_path, "SLC", t, top=1389.0)
        listdir = soundings.os.listdir
        monkeypatch.setattr(
            soundings.os, "listdir", lambda path: sorted(listdir(path), reverse=True)
        )
        data = soundings.get_soundings("SLC", sounding_dir=str(tmp_path), driver=driver)
        expected = [t.to_pydatetime() for t in hours]
        if driver == "xarray":
            assert pd.DatetimeIndex(data.time.values).tolist() == hours.tolist()
        else:
            assert list(data["time"].drop_duplicates()) == expected
            assert data.index.is_unique

    def test_a_sounding_without_pw_has_no_pw(self, tmp_path):
        # The 00 UTC file has precipitable water (10 mm), the 12 UTC file has none
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01 00:00"), top=1289.0)
        _write_sounding(
            tmp_path, "SLC", pd.Timestamp("2024-01-01 12:00"), top=1289.0, with_pw=False
        )
        df = soundings.get_soundings("SLC", sounding_dir=str(tmp_path), driver="pandas")
        pw = df.set_index("time")["pw"]
        assert pw[dt.datetime(2024, 1, 1, 0)] == 10.0
        assert np.isnan(pw[dt.datetime(2024, 1, 1, 12)])
        assert (df["station"] == "SLC").all()

    def test_invalid_driver_raises(self, tmp_path):
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01"))
        with pytest.raises(ValueError, match="Invalid driver"):
            soundings.get_soundings("SLC", sounding_dir=str(tmp_path), driver="zarr")

    def test_unreadable_file_is_skipped(self, tmp_path, caplog):
        _write_sounding(tmp_path, "SLC", pd.Timestamp("2024-01-01 00:00"))
        # Right name, wrong content (no 'time' column)
        (tmp_path / "SLC_2024010112.csv").write_text("a,b\n1,2\n")
        ds = soundings.get_soundings("SLC", sounding_dir=str(tmp_path))
        assert list(pd.DatetimeIndex(ds.time.values)) == [pd.Timestamp("2024-01-01")]
        assert "Error reading file" in caplog.text
        assert "SLC_2024010112.csv" in caplog.text

    def test_end_is_inclusive_and_later_files_skipped(self, tmp_path):
        for t in pd.date_range("2024-01-01 00:00", periods=3, freq="12h"):
            _write_sounding(tmp_path, "SLC", t, top=1500.0)
        df = soundings.get_soundings(
            "SLC", end="2024-01-01 12:00", sounding_dir=str(tmp_path), driver="pandas"
        )
        assert sorted(set(df["time"])) == [
            dt.datetime(2024, 1, 1, 0),
            dt.datetime(2024, 1, 1, 12),
        ]

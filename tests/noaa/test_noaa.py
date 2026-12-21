"""
Tests for lair.noaa (NOAA greenhouse-gas data: CarbonTracker + GML).

No network: download() calls are checked with ftp_download stubbed out. The
pure logic is tested directly, the field sampler against a tiny synthetic
CarbonTracker-like grid, and sample()/background()/.molefractions/.data against
small synthetic files shaped like the real releases.
"""

import multiprocessing
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from lair import noaa
from lair.noaa import CarbonTracker, CarbonTrackerCH4, CarbonTrackerCO2, GMLData


class TestVersionDispatch:
    @pytest.mark.parametrize(
        "version, specie",
        [
            ("CT-CH4-2025", "ch4"),
            ("CT-CH4-2023", "ch4"),
            ("ct-ch4-test", "ch4"),  # case-insensitive
            ("CT2022", "co2"),
            ("CT-NRT.v2023", "co2"),
        ],
    )
    def test_get_specie_from_version(self, version, specie):
        assert CarbonTracker.get_specie_from_version(version) == specie

    def test_from_version_returns_ch4_subclass(self):
        ct = CarbonTracker.from_version("CT-CH4-2025", carbon_tracker_dir="/tmp/ct")
        assert isinstance(ct, CarbonTrackerCH4)
        assert ct.specie == "ch4"

    def test_from_version_returns_co2_subclass(self):
        ct = CarbonTracker.from_version("CT2019B", carbon_tracker_dir="/tmp/ct")
        assert isinstance(ct, CarbonTrackerCO2)
        assert ct.directory.as_posix() == "/tmp/ct/co2/CT2019B"

    def test_from_version_passes_other_arguments_on(self):
        # The grid, the cache and the worker count can be chosen (#485)
        ct = CarbonTracker.from_version(
            "CT2019B", "/tmp/ct", grid="glb3x2", cache=False, workers=2
        )
        assert isinstance(ct, CarbonTrackerCO2)
        assert (ct.grid, ct.cache, ct.workers) == ("glb3x2", False, 2)
        ch4 = CarbonTracker.from_version("CT-CH4-2025", "/tmp/ct", workers=3)
        assert isinstance(ch4, CarbonTrackerCH4)
        assert ch4.workers == 3

    def test_base_class_needs_a_specie(self):
        with pytest.raises(TypeError, match="from_version"):
            CarbonTracker("CT2019B", carbon_tracker_dir="/tmp/ct")


class TestCarbonTrackerPaths:
    def test_directory_from_env(self, monkeypatch):
        monkeypatch.setenv("LAIR_CARBONTRACKER_DIR", "/env/ct")
        ct = CarbonTrackerCH4(version="CT-CH4-2025")
        assert ct.directory.as_posix() == "/env/ct/ch4/CT-CH4-2025"

    def test_directory_unset_raises(self, monkeypatch):
        monkeypatch.delenv("LAIR_CARBONTRACKER_DIR", raising=False)
        with pytest.raises(ValueError, match="LAIR_CARBONTRACKER_DIR"):
            CarbonTrackerCH4(version="CT-CH4-2025")

    def test_directory_layout(self):
        ct = CarbonTrackerCH4(version="CT-CH4-2025", carbon_tracker_dir="/data/ct")
        assert ct.directory.as_posix() == "/data/ct/ch4/CT-CH4-2025"
        assert (
            ct.molefractions_dir.as_posix() == "/data/ct/ch4/CT-CH4-2025/molefractions"
        )

    def test_repr_and_str(self):
        ct = CarbonTrackerCH4(version="CT-CH4-2025", carbon_tracker_dir="/data/ct")
        assert "CarbonTrackerCH4" in repr(ct)
        assert "CT-CH4-2025" in repr(ct)
        assert str(ct) == "CarbonTrackerCH4(CT-CH4-2025)"


class TestOneFilePerDayCheck:
    def test_names_without_a_date_are_not_compared(self):
        # Two files of one name in two folders are not "the same day": only a
        # name that ends with a date says which day it covers
        check = noaa._check_one_file_per_day
        check(["/a/molefrac.nc", "/b/molefrac.nc"])
        with pytest.raises(ValueError, match="2020-01-01"):
            check(["/a/x_2020-01-01.nc", "/b/y_2020-01-01.nc", "/a/molefrac.nc"])


class TestPreprocessMolefractions:
    def test_builds_time_from_components(self):
        ds = xr.Dataset(
            {
                "time_components": (
                    ("time", "n"),
                    np.array([[2020, 1, 1, 0, 0, 0], [2020, 1, 2, 0, 0, 0]]),
                )
            },
            coords={"time": [0, 1]},
        )
        out = CarbonTrackerCH4._preprocess_molefractions(ds)
        assert np.issubdtype(out["time"].dtype, np.datetime64)
        assert "time_components" not in out
        assert pd.Timestamp(out["time"].values[0]) == pd.Timestamp("2020-01-01")

    def test_passthrough_when_already_datetime(self):
        ds = xr.Dataset(coords={"time": pd.to_datetime(["2025-01-01", "2025-01-02"])})
        out = CarbonTrackerCH4._preprocess_molefractions(ds)
        assert np.issubdtype(out["time"].dtype, np.datetime64)

    def test_no_time_variable_takes_the_centers(self):
        # CT-CH4-2023 and the CTCH4_2024 files: a time dimension, no variable
        ds = _ct_ch4_2025_layout().drop_vars(["time", "time_bounds"])
        out = CarbonTrackerCH4._preprocess_molefractions(ds)
        assert out["time"].dtype == "datetime64[ns]"
        assert pd.DatetimeIndex(out["time"].values).strftime("%H:%M").tolist() == [
            "01:30",
            "04:30",
            "07:30",
        ]

    def test_ct_ch4_2025_time_moves_to_the_centers(self):
        # CT-CH4-2025: time is the end of each 3-hour mean, time_bounds are
        # 1.5 h late too, and time_components hold the centers (#143)
        out = CarbonTrackerCH4._preprocess_molefractions(_ct_ch4_2025_layout())
        assert pd.DatetimeIndex(out["time"].values).tolist() == list(
            pd.to_datetime(["2015-06-15 01:30", "2015-06-15 04:30", "2015-06-15 07:30"])
        )
        bounds = pd.DatetimeIndex(out["time_bounds"].values.ravel())
        assert bounds.strftime("%H:%M").tolist() == [
            "00:00",
            "03:00",
            "03:00",
            "06:00",
            "06:00",
            "09:00",
        ]
        assert "time_components" not in out
        assert out["ch4"].values.tolist() == [1.0, 2.0, 3.0]

    def test_co2_times_that_agree_are_kept(self):
        # CT2019B: time already holds the centers, as time_components do
        ds = _ct_ch4_2025_layout().drop_vars("time_bounds")
        ds = ds.assign_coords(
            time=pd.to_datetime(
                ["2015-06-15 01:30", "2015-06-15 04:30", "2015-06-15 07:30"]
            ).as_unit("ns")
        )
        ds["decimal_date"] = ("time", [2015.45, 2015.46, 2015.47])
        out = CarbonTrackerCO2._preprocess_molefractions(ds)
        xr.testing.assert_identical(
            out, ds.drop_vars(["time_components", "decimal_date"])
        )


def _ct_ch4_2025_layout() -> xr.Dataset:
    """Three 3-hour steps of 2015-06-15 as CT-CH4-2025 holds them, decoded."""
    ends = pd.to_datetime(["2015-06-15 03:00", "2015-06-15 06:00", "2015-06-15 09:00"])
    late = ends - pd.Timedelta("1.5h")
    return xr.Dataset(
        {
            "ch4": ("time", [1.0, 2.0, 3.0]),
            "time_bounds": (
                ("time", "bound2"),
                np.stack([late, late + pd.Timedelta("3h")], axis=1),
            ),
            "time_components": (
                ("time", "components"),
                np.array([[2015, 6, 15, h, 30, 0] for h in (1, 4, 7)]),
            ),
        },
        coords={"time": ends.as_unit("ns")},
    )


class TestCalcMolefractionsPressure:
    def test_hybrid_sigma_pressure(self):
        mf = xr.Dataset(
            {
                "at": ("boundary", np.array([0.0, 100.0])),
                "bt": ("boundary", np.array([1.0, 0.5])),
                "surf_pressure": ((), 100000.0),
            }
        )
        out = CarbonTrackerCH4.calc_molefractions_pressure(mf)
        # P = (at + bt * surf_pressure) / 100  (Pa -> hPa)
        assert out["P"].values.tolist() == pytest.approx([1000.0, 501.0])
        assert out["P"].dims == ("boundary",)
        assert out["P"].attrs["units"] == "hPa"


class TestSampleField:
    """_sample_field places each point in the gph layer enclosing its z_asl."""

    @staticmethod
    def _synthetic_ct() -> xr.Dataset:
        times = pd.to_datetime(["2020-01-01", "2020-01-02"])
        lat = np.array([40.0, 41.0])
        lon = np.array([-112.0, -111.0])
        level = np.array([1, 2])
        boundary = np.array([0, 1, 2])
        # gph boundaries at 0, 100, 1000 m everywhere -> layers [0,100), [100,1000)
        gph = np.broadcast_to(
            np.array([0.0, 100.0, 1000.0])[None, :, None, None], (2, 3, 2, 2)
        ).copy()
        ch4 = np.empty((2, 2, 2, 2))
        ch4[:, 0, :, :] = 1900.0  # level 1
        ch4[:, 1, :, :] = 1850.0  # level 2
        return xr.Dataset(
            {
                "gph": (("time", "boundary", "latitude", "longitude"), gph),
                "ch4": (("time", "level", "latitude", "longitude"), ch4),
            },
            coords={
                "time": times,
                "latitude": lat,
                "longitude": lon,
                "level": level,
                "boundary": boundary,
            },
        )

    def test_selects_enclosing_level(self):
        ds = self._synthetic_ct()
        points = pd.DataFrame(
            {
                "time": ["2020-01-01 00:00", "2020-01-02 00:00"],
                "lat": [40.0, 41.0],
                "lon": [-112.0, -111.0],
                "zagl": [10.0, 200.0],  # -> level 1, level 2
                "indx": [1, 2],
            }
        )
        out = CarbonTracker._sample_field(points, ds, "ch4")
        assert out["ct_ch4_ppb"].tolist() == [1900.0, 1850.0]
        assert out["ct_level"].tolist() == [1.0, 2.0]
        assert "indx" in out.columns  # passthrough columns preserved

    def test_points_outside_grid_are_nan(self):
        ds = self._synthetic_ct()  # cells centred on 40-41 N, 112-111 W
        points = pd.DataFrame(
            {
                "time": ["2020-01-01", "2020-01-01"],
                "lat": [40.2, 45.0],
                "lon": [-112.0, -112.0],
                "zagl": [10.0, 10.0],
            }
        )
        out = CarbonTracker._sample_field(points, ds, "ch4")
        assert out["ct_ch4_ppb"].iloc[0] == 1900.0
        assert np.isnan(out["ct_ch4_ppb"].iloc[1])
        assert np.isnan(out["ct_level"].iloc[1])
        # The cell the lookup clamped to is not reported
        assert np.isnan(out["ct_latitude"].iloc[1])
        assert out["ct_latitude"].iloc[0] == 40.0

    def test_a_one_cell_axis_has_no_edge_to_test(self):
        # One latitude (a grid one cell tall): its cell width is unknown, so only
        # the longitude is tested against the grid, as for a grid with many cells
        ds = self._synthetic_ct().isel(latitude=[0])
        points = pd.DataFrame(
            {
                "time": ["2020-01-01", "2020-01-01"],
                "lat": [40.0, 40.0],
                "lon": [-112.0, -100.0],  # on a cell centre; far east of the grid
                "zagl": [10.0, 10.0],
            }
        )
        out = CarbonTracker._sample_field(points, ds, "ch4")
        assert out["ct_ch4_ppb"].iloc[0] == 1900.0
        assert np.isnan(out["ct_ch4_ppb"].iloc[1])

    def test_units_in_column_name(self):
        ds = self._synthetic_ct().rename({"ch4": "co2"})
        points = pd.DataFrame(
            {
                "time": ["2020-01-01"],
                "lat": [40.0],
                "lon": [-112.0],
                "zagl": [10.0],
            }
        )
        out = CarbonTracker._sample_field(points, ds, "co2", units="ppm")
        assert "ct_co2_ppm" in out.columns


class TestCarbonTrackerCO2:
    def test_file_lookup_flat_layout_and_grid(self, tmp_path):
        ct = CarbonTrackerCO2("CT2019B", carbon_tracker_dir=tmp_path)
        d = ct.molefractions_dir
        assert d.as_posix().endswith("co2/CT2019B/molefractions/co2_total")
        d.mkdir(parents=True)
        for grid in ("glb3x2", "nam1x1"):
            (d / f"CT2019B.molefrac_{grid}_2015-06-01.nc").touch()
        assert [Path(f).name for f in ct._molefraction_files()] == [
            "CT2019B.molefrac_nam1x1_2015-06-01.nc"
        ]
        glb = CarbonTrackerCO2("CT2019B", carbon_tracker_dir=tmp_path, grid="glb3x2")
        assert [Path(f).name for f in glb._molefraction_files()] == [
            "CT2019B.molefrac_glb3x2_2015-06-01.nc"
        ]

    def test_background_is_already_ppm(self):
        class _FakeCO2(CarbonTrackerCO2):
            def sample(self, points):
                return pd.DataFrame({"ct_co2_ppm": [400.0, 402.0]})

        out = _FakeCO2("CT2019B", carbon_tracker_dir="/tmp/ct").background(
            pd.DataFrame({"x": [1]})
        )
        assert out["background_ppm"].iloc[0] == pytest.approx(401.0)


class TestDownload:
    def test_sub_dirs_none_downloads_whole_version(self, monkeypatch):
        import lair.noaa as noaa

        calls = []
        monkeypatch.setattr(
            noaa,
            "ftp_download",
            lambda host, paths, *args, **kwargs: calls.append(paths),
        )
        ct = CarbonTrackerCH4(carbon_tracker_dir="/tmp/ct")
        ct.download(sub_dirs=None)
        assert calls == [[f"/products/carbontracker/{ct.specie}/{ct.version}"]]


class TestSample:
    def test_empty_points(self):
        ct = CarbonTrackerCH4(carbon_tracker_dir="/tmp/ct")
        empty = pd.DataFrame(columns=["time", "lon", "lat", "zagl"])
        assert ct.sample(empty).empty

    def test_points_without_molefraction_files_get_nan(self, tmp_path):
        # molefractions_dir exists but holds no files -> a NaN row for each point.
        ct = CarbonTrackerCH4(carbon_tracker_dir=tmp_path)
        ct.molefractions_dir.mkdir(parents=True)
        points = pd.DataFrame(
            {
                "time": ["2020-01-01"],
                "lat": [40.0],
                "lon": [-112.0],
                "zagl": [10.0],
            }
        )
        out = ct.sample(points)
        assert out["lat"].tolist() == [40.0]
        assert out["ct_ch4_ppb"].isna().all()


class TestBackground:
    """background() averages the sampled field; output is ppm (field is ppb)."""

    def test_no_molefraction_files_gives_nan(self, tmp_path):
        ct = CarbonTrackerCH4(carbon_tracker_dir=tmp_path)
        ct.molefractions_dir.mkdir(parents=True)
        points = pd.DataFrame(
            {
                "time": ["2020-01-01"],
                "lat": [40.0],
                "lon": [-112.0],
                "zagl": [10.0],
            }
        )
        out = ct.background(points)
        assert np.isnan(out["background_ppm"].iloc[0])
        assert out["n_endpoints"].iloc[0] == 0

    class _FakeCT(CarbonTrackerCH4):
        def sample(self, points):
            return pd.DataFrame(
                {"ct_ch4_ppb": [1900.0, 2100.0, 2000.0], "run_time": ["a", "a", "b"]}
            )

    def test_overall_summary(self):
        ct = self._FakeCT(carbon_tracker_dir="/tmp/ct")
        out = ct.background(pd.DataFrame({"x": [1]}))
        assert out["background_ppm"].iloc[0] == pytest.approx(2.0)
        assert out["sigma_ppm"].iloc[0] == pytest.approx(0.1)
        assert out["n_endpoints"].iloc[0] == 3

    def test_grouped_summary(self):
        ct = self._FakeCT(carbon_tracker_dir="/tmp/ct")
        out = ct.background(pd.DataFrame({"x": [1]}), by="run_time")
        assert out.loc["a", "background_ppm"] == pytest.approx(2.0)
        assert out.loc["a", "n_endpoints"] == 2
        assert out.loc["b", "n_endpoints"] == 1


class TestGMLData:
    def test_filename_and_extension_pandas(self):
        g = GMLData(
            "co2", "spo", gml_dir="/data/gml"
        )  # surface/flask/1/ccgg/event, pandas
        assert g.ext == "txt"
        assert g.filename == "co2_spo_surface-flask_1_ccgg_event.txt"

    def test_filename_and_extension_xarray(self):
        g = GMLData("ch4", "mlo", driver="xarray", gml_dir="/data/gml")
        assert g.ext == "nc"
        assert g.filename == "ch4_mlo_surface-flask_1_ccgg_event.nc"

    def test_invalid_driver_raises(self):
        with pytest.raises(ValueError, match="'pandas' or 'xarray', got 'netcdf'"):
            GMLData("ch4", "mlo", driver="netcdf", gml_dir="/data/gml")

    def test_gml_dir_from_env(self, monkeypatch):
        monkeypatch.setenv("LAIR_GML_DIR", "/env/gml")
        assert GMLData("ch4", "mlo").directory.as_posix() == "/env/gml/ch4/flask"

    def test_gml_dir_unset_raises(self, monkeypatch):
        monkeypatch.delenv("LAIR_GML_DIR", raising=False)
        with pytest.raises(ValueError, match="LAIR_GML_DIR"):
            GMLData("ch4", "mlo")

    def test_directory_and_filepath(self):
        g = GMLData("ch4", "mlo", gml_dir="/data/gml")
        assert g.directory.as_posix() == "/data/gml/ch4/flask"
        assert g.filepath.as_posix() == "/data/gml/ch4/flask/" + g.filename

    def test_repr_str(self):
        g = GMLData("ch4", "mlo", gml_dir="/data/gml")
        assert "GMLData" in repr(g)
        assert str(g) == "NOAA GML Data(ch4, mlo, flask)"

    def test_data_pandas_driver(self, tmp_path):
        g = GMLData("ch4", "xxx", gml_dir=str(tmp_path))
        g.directory.mkdir(parents=True, exist_ok=True)
        g.filepath.write_text(
            "datetime value qcflag\n"
            "2020-01-01T00:00:00Z 1900.0 ...\n"
            "2020-01-02T00:00:00Z 1910.0 .X.\n"
        )
        data = g.data
        assert len(data) == 2
        assert data.index.name == "datetime"


class TestGMLMonthly:
    def test_reads_monthly_means(self, tmp_path):
        g = GMLData("ch4", "uta", frequency="month", gml_dir=str(tmp_path))
        g.directory.mkdir(parents=True, exist_ok=True)
        g.filepath.write_text(
            "# number_of_header_lines: 3\n"
            "# comment line\n"
            "# data_fields: site year month value\n"
            "UTA 1993  5  1788.16\n"
            "UTA 1993  6  1781.70\n"
        )
        data = g.data
        assert list(data.columns) == ["site", "year", "month", "value"]
        assert data.index.tolist() == [
            pd.Timestamp("1993-05-01"),
            pd.Timestamp("1993-06-01"),
        ]
        assert data["value"].iloc[1] == pytest.approx(1781.70)

    def test_a_header_without_data_gives_no_rows(self, tmp_path):
        g = GMLData("ch4", "uta", frequency="month", gml_dir=str(tmp_path))
        g.directory.mkdir(parents=True, exist_ok=True)
        g.filepath.write_text("# data_fields: site year month value\n")
        data = g.data
        assert list(data.columns) == ["site", "year", "month", "value"]
        assert len(data) == 0
        assert data.index.name == "datetime"


class TestApplyQAQC:
    @pytest.fixture
    def data(self):
        return pd.DataFrame(
            {"value": [1, 2, 3, 4], "qcflag": ["...", ".X.", "...", "A.."]}
        )

    def test_monthly_data_has_no_flags(self):
        monthly = pd.DataFrame({"value": [1.0, 2.0]})
        with pytest.raises(ValueError, match="no qcflag"):
            GMLData.apply_qaqc(monthly)

    def test_keeps_only_good_by_default(self, data):
        assert GMLData.apply_qaqc(data)["value"].tolist() == [1, 3]

    def test_allows_extra_flags(self, data):
        assert GMLData.apply_qaqc(data, flags="A..")["value"].tolist() == [1, 3, 4]

    def test_allows_a_list_of_extra_flags(self, data):
        assert GMLData.apply_qaqc(data, flags=["A..", ".X."])["value"].tolist() == [
            1,
            2,
            3,
            4,
        ]
        assert GMLData.apply_qaqc(data, flags=[".X."])["value"].tolist() == [1, 2, 3]

    def test_xarray_dataset(self):
        ds = xr.Dataset(
            {
                "value": ("obs", [1.0, 2.0, 3.0]),
                "qcflag": ("obs", ["...", ".X.", "..."]),
            }
        )
        out = GMLData.apply_qaqc(ds)
        assert out["value"].values.tolist() == [1.0, 3.0]

    def test_xarray_netcdf_char_flags(self, tmp_path):
        # GML/ObsPack netCDF files store qcflag as a char array (obs, nchar) with
        # no _Encoding attribute, so xarray decodes it to bytes (b'...').
        netCDF4 = pytest.importorskip("netCDF4")
        g = GMLData("ch4", "xxx", driver="xarray", gml_dir=str(tmp_path))
        g.directory.mkdir(parents=True, exist_ok=True)
        with netCDF4.Dataset(g.filepath, "w") as nc:
            nc.createDimension("obs", 3)
            nc.createDimension("string_of_3chars", 3)
            time = nc.createVariable("time", "f8", ("obs",))
            time.units = "seconds since 1970-01-01"
            time[:] = [0.0, 60.0, 120.0]
            nc.createVariable("value", "f8", ("obs",))[:] = [1.0, 2.0, 3.0]
            chars = np.array([list(f) for f in ["...", ".X.", "..."]], dtype="S1")
            nc.createVariable("qcflag", "S1", ("obs", "string_of_3chars"))[:] = chars
        assert g.data["qcflag"].dtype.kind == "S"
        out = GMLData.apply_qaqc(g.data)
        assert out["value"].values.tolist() == [1.0, 3.0]
        out = GMLData.apply_qaqc(g.data, flags=".X.")
        assert out["value"].values.tolist() == [1.0, 2.0, 3.0]


# --- reading molefraction files end to end -----------------------------------
#
# Tiny daily files shaped like the real releases: CT-CH4 (older versions) has a
# non-datetime ``time`` plus ``time_components``; CT2019B CO2 decodes time
# natively and carries ``time_components``/``decimal_date`` extras, one file per
# grid in a flat ``co2_total/`` directory.

_LEVELS = np.array([1, 2])
_GPH_BOUNDS = np.array([0.0, 100.0, 1000.0])  # layers [0, 100), [100, 1000) m


def _molefraction_day(day, values, variable="ch4", lat=(40.0, 41.0), ch4_time=True):
    """One day (00Z and 12Z) of a field equal to ``values[level]`` everywhere."""
    times = pd.to_datetime([f"{day} 00:00", f"{day} 12:00"])
    lat = np.asarray(lat)
    lon = np.array([-112.0, -111.0])
    shape = (2, 2, lat.size, lon.size)
    field = np.empty(shape)
    for i, value in enumerate(values):
        field[:, i] = value
    gph = np.broadcast_to(
        _GPH_BOUNDS[None, :, None, None], (2, 3, lat.size, lon.size)
    ).copy()
    components = np.array([[t.year, t.month, t.day, t.hour, 0, 0] for t in times])
    ds = xr.Dataset(
        {
            "gph": (("time", "boundary", "latitude", "longitude"), gph),
            variable: (("time", "level", "latitude", "longitude"), field),
            "time_components": (("time", "ncomp"), components),
        },
        coords={
            "latitude": lat,
            "longitude": lon,
            "level": _LEVELS,
            "boundary": np.arange(3),
        },
    )
    if ch4_time:
        # Older CT-CH4: time is a plain number, the real time is in components
        ds = ds.assign_coords(time=[0.0, 0.5])
    else:
        ds = ds.assign_coords(time=times)
        ds["decimal_date"] = ("time", [2015.4, 2015.41])
    return ds


@pytest.fixture
def ct_ch4(tmp_path):
    """CT-CH4 with files for 2020-01-01 and 2020-01-02 (none for 01-05)."""
    ct = CarbonTrackerCH4(
        version="CT-CH4-2023",
        carbon_tracker_dir=tmp_path,
        cache=False,
        workers=1,
    )
    month = ct.molefractions_dir / "2020" / "01"
    month.mkdir(parents=True)
    for day, values in (
        ("2020-01-01", (1900.0, 1850.0)),
        ("2020-01-02", (1950.0, 1800.0)),
    ):
        _molefraction_day(day, values).to_netcdf(
            month / f"CT-CH4-2023.molefrac_glb3x2_{day}.nc"
        )
    return ct


@pytest.fixture
def ct_co2(tmp_path):
    """CT2019B with nam1x1 and glb3x2 files for 2015-06-01."""
    ct = CarbonTrackerCO2(
        "CT2019B", carbon_tracker_dir=tmp_path, cache=False, workers=1
    )
    ct.molefractions_dir.mkdir(parents=True)
    day = "2015-06-01"
    _molefraction_day(day, (400.0, 395.0), "co2", ch4_time=False).to_netcdf(
        ct.molefractions_dir / f"CT2019B.molefrac_nam1x1_{day}.nc"
    )
    # The global grid holds different values on different latitudes
    _molefraction_day(
        day, (410.0, 405.0), "co2", lat=(-30.0, 30.0), ch4_time=False
    ).to_netcdf(ct.molefractions_dir / f"CT2019B.molefrac_glb3x2_{day}.nc")
    return ct


_POINTS = pd.DataFrame(
    {
        "time": ["2020-01-01 11:00", "2020-01-02 01:00", "2020-01-05 00:00"],
        "lat": [40.1, 40.9, 40.0],
        "lon": [-112.0, -111.1, -112.0],
        "zagl": [10.0, 500.0, 10.0],
        "receptor": ["a", "a", "b"],
    }
)


class TestSampleFromFiles:
    def test_ch4_values_times_and_levels(self, ct_ch4):
        out = ct_ch4.sample(_POINTS)
        # 2020-01-05 has no file -> a NaN row, in its place
        assert len(out) == 3
        assert out["receptor"].tolist() == ["a", "a", "b"]
        assert out["lat"].tolist() == _POINTS["lat"].tolist()
        np.testing.assert_array_equal(out["ct_ch4_ppb"], [1900.0, 1800.0, np.nan])
        np.testing.assert_array_equal(out["ct_level"], [1.0, 2.0, np.nan])
        # Nearest model time/cell, with time rebuilt from time_components
        assert out["ct_time"].tolist()[:2] == [
            pd.Timestamp("2020-01-01 12:00"),
            pd.Timestamp("2020-01-02 00:00"),
        ]
        assert pd.isna(out["ct_time"].iloc[2])
        np.testing.assert_array_equal(out["ct_latitude"], [40.0, 41.0, np.nan])
        np.testing.assert_array_equal(out["ct_longitude"], [-112.0, -111.0, np.nan])

    def test_points_on_days_without_a_file_get_nan(self, ct_ch4):
        out = ct_ch4.sample(_POINTS.iloc[[2]])
        assert out["receptor"].tolist() == ["b"]
        assert out["ct_ch4_ppb"].isna().all()
        assert {"ct_time", "ct_latitude", "ct_longitude", "ct_level"} <= set(out)

    def test_a_point_with_no_time_gets_nan(self, ct_ch4):
        points = _POINTS.iloc[[0, 1]].assign(
            time=pd.to_datetime(["2020-01-01 11:00", None])
        )
        out = ct_ch4.sample(points)
        np.testing.assert_array_equal(out["ct_ch4_ppb"], [1900.0, np.nan])
        # Only such points: no file is read
        out = ct_ch4.sample(points.iloc[[1]])
        assert out["ct_ch4_ppb"].isna().all()

    def test_one_point(self, ct_ch4):
        # The files open lazily, and a dask level index fails isel for one point
        out = ct_ch4.sample(_POINTS.iloc[[0]])
        assert out["ct_ch4_ppb"].tolist() == [1900.0]

    def test_times_with_a_zone_are_read_as_utc(self, ct_ch4):
        # 18:00 on 2020-01-01 in Denver is 01:00 UTC on 01-02: another file
        utc = _POINTS.iloc[[0, 1]]
        local = utc.assign(
            time=pd.to_datetime(utc["time"])
            .dt.tz_localize("UTC")
            .dt.tz_convert("America/Denver")
        )
        pd.testing.assert_frame_equal(
            ct_ch4.sample(local).drop(columns="time"),
            ct_ch4.sample(utc).drop(columns="time"),
        )

    def test_a_longitude_in_0_360_is_wrapped(self, ct_ch4):
        points = _POINTS.iloc[[0, 1]].assign(lon=[248.0, 248.9])  # -112, -111.1
        out = ct_ch4.sample(points)
        assert out["ct_ch4_ppb"].tolist() == [1900.0, 1800.0]
        assert out["ct_longitude"].tolist() == [-112.0, -111.0]

    def test_two_files_for_a_day_raise_as_molefractions_does(self, ct_ch4):
        # CT-CH4-2026 sorts before CT-CH4-2023: the old lookup took the last name
        month = ct_ch4.molefractions_dir / "2020" / "01"
        _molefraction_day("2020-01-01", (2222.0, 2222.0)).to_netcdf(
            month / "CT-CH4-2026.molefrac_glb3x2_2020-01-01.nc"
        )
        with pytest.raises(ValueError, match="Two molefraction files cover 2020-01-01"):
            ct_ch4.sample(_POINTS.iloc[[0]])
        # A day with one file is still read
        assert ct_ch4.sample(_POINTS.iloc[[1]])["ct_ch4_ppb"].tolist() == [1800.0]

    def test_files_in_the_folder_itself_are_found(self, ct_ch4):
        # molefractions globs at any depth; so does sample
        month = ct_ch4.molefractions_dir / "2020" / "01"
        for file in month.iterdir():
            file.rename(ct_ch4.molefractions_dir / file.name)
        out = ct_ch4.sample(_POINTS.iloc[[0, 1]])
        assert out["ct_ch4_ppb"].tolist() == [1900.0, 1800.0]

    def test_days_without_a_file_are_named_in_a_warning(self, ct_ch4, caplog):
        with caplog.at_level("WARNING", logger="lair.noaa"):
            out = ct_ch4.sample(_POINTS)  # 2020-01-05 has no file
        assert len(out) == 3
        assert "2020-01-05" in caplog.text
        assert "2020-01-01" not in caplog.text

    def test_samples_a_runtraj_endpoints_table(self, ct_ch4):
        # The columns runtraj's ``particles.runtraj.endpoints()`` gives, as is
        endpoints = pd.DataFrame(
            {
                "particle": [1, 2],
                "age": [-86400.0, -86400.0],
                "time": pd.to_datetime(["2020-01-01 11:00", "2020-01-02 01:00"]),
                "lon": [-112.0, -111.1],
                "lat": [40.1, 40.9],
                "zagl": [10.0, 500.0],
            }
        )
        out = ct_ch4.sample(endpoints)
        assert out["ct_ch4_ppb"].tolist() == [1900.0, 1800.0]
        assert out["particle"].tolist() == [1, 2]  # carried through
        assert out["time"].tolist() == endpoints["time"].tolist()

    def test_ct_ch4_2025_points_take_the_period_they_are_in(self, tmp_path):
        # A CT-CH4-2025 file as NOAA writes it: time and time_bounds encoded
        # 1.5 h late, time_components at the centers (#143)
        ct = CarbonTrackerCH4(carbon_tracker_dir=tmp_path, cache=False, workers=1)
        month = ct.molefractions_dir / "2015" / "06"
        month.mkdir(parents=True)
        day = _molefraction_day("2015-06-15", (1900.0, 1850.0))
        day["ch4"] = day["ch4"] + xr.DataArray([0.0, 100.0], dims="time")
        hours = 398427.0 + np.array([0.0, 3.0])  # 03:00 and 06:00, the ends
        day = day.assign_coords(
            time=(
                "time",
                hours,
                {"units": "hours since 1970-01-01T00:00:00", "bounds": "time_bounds"},
            )
        )
        day["time_bounds"] = (
            ("time", "bound2"),
            np.stack([hours - 1.5, hours + 1.5], 1),
        )
        day["time_components"] = (
            ("time", "ncomp"),
            np.array([[2015, 6, 15, 1, 30, 0], [2015, 6, 15, 4, 30, 0]]),
        )
        day.to_netcdf(month / "CTCH4_2025.molefrac_glb3x2_2015-06-15.nc")

        points = pd.DataFrame(
            {
                # In the first period (00:00-03:00), in the second (03:00-06:00)
                # but nearer the first's file time, and on the boundary
                "time": [
                    "2015-06-15 02:30",
                    "2015-06-15 03:30",
                    "2015-06-15 03:00",
                ],
                "lat": [40.0] * 3,
                "lon": [-112.0] * 3,
                "zagl": [10.0] * 3,
            }
        )
        out = ct.sample(points)
        assert out["ct_time"].tolist() == list(
            pd.to_datetime(["2015-06-15 01:30", "2015-06-15 04:30", "2015-06-15 04:30"])
        )
        assert out["ct_ch4_ppb"].tolist() == [1900.0, 2000.0, 2000.0]
        bounds = pd.DatetimeIndex(ct.molefractions["time_bounds"].values.ravel())
        assert bounds.strftime("%H:%M").tolist() == ["00:00", "03:00", "03:00", "06:00"]

    def test_background_from_files_in_ppm(self, ct_ch4):
        out = ct_ch4.background(_POINTS, by="receptor")
        # receptor a: 1900 and 1800 ppb -> 1.85 ppm; b has no file
        assert out.loc["a", "background_ppm"] == pytest.approx(1.85)
        assert out.loc["a", "n_endpoints"] == 2
        assert np.isnan(out.loc["b", "background_ppm"])
        assert out.loc["b", "n_endpoints"] == 0

    def test_co2_reads_only_its_grid(self, ct_co2):
        points = pd.DataFrame(
            {
                "time": ["2015-06-01 00:00", "2015-06-01 12:00"],
                "lat": [40.0, 41.0],
                "lon": [-112.0, -111.0],
                "zagl": [10.0, 200.0],
            }
        )
        out = ct_co2.sample(points)
        assert out["ct_co2_ppm"].tolist() == [400.0, 395.0]
        assert ct_co2.background(points)["background_ppm"].iloc[0] == pytest.approx(
            397.5
        )


class TestMolefractionsProperty:
    def test_ch4_opens_every_file_with_decoded_time(self, ct_ch4):
        ds = ct_ch4.molefractions
        assert pd.DatetimeIndex(ds.time.values).tolist() == list(
            pd.to_datetime(
                [
                    "2020-01-01 00:00",
                    "2020-01-01 12:00",
                    "2020-01-02 00:00",
                    "2020-01-02 12:00",
                ]
            )
        )
        assert "time_components" not in ds
        assert ds["ch4"].sel(level=1).isel(latitude=0, longitude=0).values.tolist() == [
            1900.0,
            1900.0,
            1950.0,
            1950.0,
        ]

    def test_ch4_cache_reuses_the_opened_dataset(self, ct_ch4, tmp_path, monkeypatch):
        import lair.noaa as noaa

        cache_dir = tmp_path / "cache"
        monkeypatch.setenv("LAIR_CACHE_DIR", str(cache_dir))
        ct_ch4.cache = True
        first = ct_ch4.molefractions
        folder = cache_dir / "carbontracker" / "ch4" / "CT-CH4-2023" / "molefractions"
        assert len(list(folder.glob("*.pkl"))) == 1

        # A new object with the same files must not reopen them
        def fail(*args, **kwargs):
            raise AssertionError("open_mfdataset called despite the cache")

        monkeypatch.setattr(noaa.xr, "open_mfdataset", fail)
        again = CarbonTrackerCH4(
            version="CT-CH4-2023",
            carbon_tracker_dir=tmp_path,
            workers=1,
        )
        xr.testing.assert_identical(again.molefractions, first)

    def test_ch4_cache_notices_an_edited_preprocess_function(
        self, ct_ch4, tmp_path, monkeypatch
    ):
        # #219: a release that edits the preprocess function must not be served
        # the dataset an older one left in the cache
        monkeypatch.setenv("LAIR_CACHE_DIR", str(tmp_path / "cache"))
        ct_ch4.cache = True
        first = ct_ch4.molefractions

        original = CarbonTracker._preprocess_molefractions

        def shifted(ds):
            ds = original(ds)
            return ds.assign_coords(time=ds.time + pd.Timedelta(hours=1))

        shifted.__qualname__ = original.__qualname__  # the same name, other code
        shifted.__module__ = original.__module__
        monkeypatch.setattr(
            CarbonTracker, "_preprocess_molefractions", staticmethod(shifted)
        )
        again = CarbonTrackerCH4(
            version="CT-CH4-2023",
            carbon_tracker_dir=tmp_path,
            workers=1,
        )
        shift = pd.DatetimeIndex(again.molefractions.time.values) - pd.DatetimeIndex(
            first.time.values
        )
        assert set(shift) == {pd.Timedelta(hours=1)}

    def test_co2_cache_notices_an_edited_preprocess_function(
        self, ct_co2, tmp_path, monkeypatch
    ):
        # The CO2 reader passes the same function as CH4, so an edit to the
        # time handling reaches its cache key too
        monkeypatch.setenv("LAIR_CACHE_DIR", str(tmp_path / "cache"))
        ct_co2.cache = True
        first = ct_co2.molefractions

        original = CarbonTracker._preprocess_molefractions

        def shifted(ds):
            ds = original(ds)
            return ds.assign_coords(time=ds.time + pd.Timedelta(hours=1))

        shifted.__qualname__ = original.__qualname__  # the same name, other code
        shifted.__module__ = original.__module__
        monkeypatch.setattr(
            CarbonTracker, "_preprocess_molefractions", staticmethod(shifted)
        )
        again = CarbonTrackerCO2("CT2019B", carbon_tracker_dir=tmp_path, workers=1)
        shift = pd.DatetimeIndex(again.molefractions.time.values) - pd.DatetimeIndex(
            first.time.values
        )
        assert set(shift) == {pd.Timedelta(hours=1)}

    def test_co2_opens_only_its_grid(self, ct_co2):
        ds = ct_co2.molefractions
        assert ds.latitude.values.tolist() == [40.0, 41.0]  # nam1x1, not glb3x2
        assert "time_components" not in ds and "decimal_date" not in ds
        assert float(ds["co2"].sel(level=2).max()) == 395.0

    def test_co2_cache_file_names_the_grid(self, ct_co2, tmp_path, monkeypatch):
        monkeypatch.setenv("LAIR_CACHE_DIR", str(tmp_path / "cache"))
        ct_co2.cache = True
        _ = ct_co2.molefractions
        folder = tmp_path / "cache/carbontracker/co2/CT2019B/molefractions_nam1x1"
        assert len(list(folder.glob("*.pkl"))) == 1

    def test_co2_without_files_raises(self, tmp_path):
        ct = CarbonTrackerCO2("CT2019B", carbon_tracker_dir=tmp_path)
        with pytest.raises(FileNotFoundError, match="nam1x1"):
            _ = ct.molefractions

    def test_ch4_without_files_raises(self, tmp_path):
        # #303: xarray's bare "no files to open" OSError, with no folder named
        ct = CarbonTrackerCH4(carbon_tracker_dir=tmp_path)
        with pytest.raises(FileNotFoundError, match="molefractions"):
            _ = ct.molefractions

    @pytest.mark.parametrize("gas", ["ch4", "co2"])
    def test_files_open_in_name_order_and_stray_names_are_left_alone(
        self, gas, request, monkeypatch
    ):
        # #303: the CH4 list came in os.walk order, and any name ending in
        # "nc" went in
        ct = request.getfixturevalue(f"ct_{gas}")
        if gas == "ch4":  # fixture: 2020-01-01 and 2020-01-02 in a month folder
            folder = ct.molefractions_dir / "2020" / "01"
            name, days = "CTCH4_2025.molefrac_glb3x2", ("2020-01-04", "2020-01-03")
        else:  # fixture: 2015-06-01 in the flat folder
            folder = ct.molefractions_dir
            name, days = "CT2019B.molefrac_nam1x1", ("2015-06-03", "2015-06-02")
        for day in days:  # made after the fixture's files, out of order
            _molefraction_day(day, (1.0, 1.0), gas, ch4_time=False).to_netcdf(
                folder / f"{name}_{day}.nc"
            )
        (folder / "notanc").touch()
        (folder / "README.nc").touch()

        opened = []
        real = noaa._open_mfdataset

        def spy(files, *args, **kwargs):
            opened.extend(files)
            return real(files, *args, **kwargs)

        monkeypatch.setattr(noaa, "_open_mfdataset", spy)
        ds = ct.molefractions
        assert len(opened) == (4 if gas == "ch4" else 3)
        assert opened == sorted(opened)
        assert all("molefrac" in f for f in opened)
        assert pd.DatetimeIndex(ds.time.values).is_monotonic_increasing


class TestOneFilePerDay:
    """``molefractions`` stops when two files cover one day, before it opens any."""

    @staticmethod
    def _older_release(ct, day, values):
        """A file of an older release, beside the fixture's file for ``day``."""
        path = (
            ct.molefractions_dir
            / day[:4]
            / day[5:7]
            / f"CTCH4_2024.molefrac_glb3x2_{day}.nc"
        )
        _molefraction_day(day, values).to_netcdf(path)
        return path

    @pytest.mark.parametrize(
        "values", [(1900.0, 1850.0), (1800.0, 1750.0)], ids=["same", "other values"]
    )
    def test_ch4_two_files_for_one_day_raise(self, ct_ch4, values):
        # The values do not matter: two files for a day are refused either way
        older = self._older_release(ct_ch4, "2020-01-01", values)
        newer = older.with_name("CT-CH4-2023.molefrac_glb3x2_2020-01-01.nc")
        assert newer.is_file()
        with pytest.raises(ValueError, match="2020-01-01") as err:
            _ = ct_ch4.molefractions
        assert str(older) in str(err.value)
        assert str(newer) in str(err.value)
        assert "days in all" not in str(err.value)  # only one day is repeated

    def test_the_message_counts_the_repeated_days(self, ct_ch4):
        self._older_release(ct_ch4, "2020-01-01", (1900.0, 1850.0))
        self._older_release(ct_ch4, "2020-01-02", (1950.0, 1800.0))
        with pytest.raises(ValueError, match="2020-01-01") as err:
            _ = ct_ch4.molefractions
        assert "2 days in all have more than one file" in str(err.value)
        assert "from 2020-01-01 to 2020-01-02" in str(err.value)

    def test_ch4_error_comes_before_the_cache(self, ct_ch4, tmp_path, monkeypatch):
        cache_dir = tmp_path / "cache"
        monkeypatch.setenv("LAIR_CACHE_DIR", str(cache_dir))
        self._older_release(ct_ch4, "2020-01-02", (1950.0, 1800.0))
        ct_ch4.cache = True
        with pytest.raises(ValueError, match="2020-01-02"):
            _ = ct_ch4.molefractions
        assert not cache_dir.exists()

    def test_ch4_older_release_on_other_days_reads(self, ct_ch4):
        # Two releases are fine while each day has one file: the fixture holds
        # 2020-01-01 and 2020-01-02, this adds 2020-01-03 from an older release
        self._older_release(ct_ch4, "2020-01-03", (1700.0, 1650.0))
        ds = ct_ch4.molefractions
        assert pd.DatetimeIndex(ds.time.values).normalize().unique().tolist() == list(
            pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
        )

    def test_co2_two_files_for_one_day_raise(self, ct_co2):
        day = "2015-06-01"
        newer = ct_co2.molefractions_dir / f"CT2022.molefrac_nam1x1_{day}.nc"
        _molefraction_day(day, (402.0, 397.0), "co2", ch4_time=False).to_netcdf(newer)
        older = ct_co2.molefractions_dir / f"CT2019B.molefrac_nam1x1_{day}.nc"
        with pytest.raises(ValueError, match=day) as err:
            _ = ct_co2.molefractions
        assert str(older) in str(err.value)
        assert str(newer) in str(err.value)

    def test_co2_other_grid_on_the_same_day_is_not_a_second_file(self, ct_co2):
        # The fixture has nam1x1 and glb3x2 files for 2015-06-01, and
        # molefractions reads one grid
        assert len(ct_co2.molefractions.time) == 2


class TestWorkers:
    """``workers`` (-1 by default) opens many files at once (#121)."""

    def test_default_opens_many_files_as_one_at_a_time_does(self, tmp_path):
        # Many files with many variables and attributes: opening them on threads
        # at once crashed the process or raised an HDF error nearly every time,
        # and loading files opened by different worker processes, each with
        # its own lock, crashed it too.
        ct = CarbonTrackerCH4(carbon_tracker_dir=tmp_path, cache=False)
        month = ct.molefractions_dir / "2020" / "01"
        month.mkdir(parents=True)
        attrs = {f"attribute_{k}": f"value {k}" for k in range(10)}
        for day in pd.date_range("2020-01-01", periods=60):
            ds = _molefraction_day(f"{day:%Y-%m-%d}", (1900.0, 1850.0), ch4_time=False)
            for j in range(10):
                ds[f"extra_{j}"] = ds["ch4"].assign_attrs(attrs)
            ds.to_netcdf(month / f"CTCH4_2025.molefrac_glb3x2_{day:%Y-%m-%d}.nc")

        assert ct.workers == -1
        parallel = ct.molefractions.load()
        one_at_a_time = CarbonTrackerCH4(
            carbon_tracker_dir=tmp_path, cache=False, workers=1
        ).molefractions.load()
        xr.testing.assert_identical(parallel, one_at_a_time)
        assert parallel.sizes["time"] == 120

    def test_a_stopped_worker_says_what_to_do(self, ct_ch4, monkeypatch):
        def broken(*args, **kwargs):
            raise BrokenProcessPool("a worker stopped")

        monkeypatch.setattr(xr, "open_mfdataset", broken)
        ct_ch4.workers = -1
        with pytest.raises(RuntimeError, match="__main__.*workers=1"):
            _ = ct_ch4.molefractions


def _read_molefractions_in_a_worker(root):
    """Read ``molefractions`` with the default ``workers`` (module level to pickle)."""
    ct = CarbonTrackerCH4(version="CT-CH4-2023", carbon_tracker_dir=root, cache=False)
    assert ct.workers == -1
    ds = ct.molefractions.load()
    return dict(ds.sizes), float(ds["ch4"].sum())


class TestWorkersInAWorker:
    """A worker process may not start processes, so it opens the files itself (#221)."""

    def test_default_works_in_a_pool_worker(self, ct_ch4, tmp_path):
        # Pool workers are daemonic, as are those of lair.parallel.parallelize.
        # They are spawned: forked from a process that has read netCDF files,
        # a worker can hang in the HDF5 library.
        context = multiprocessing.get_context("spawn")
        with context.Pool(processes=2) as pool:
            results = pool.map(_read_molefractions_in_a_worker, [tmp_path, tmp_path])
        expected = _read_molefractions_in_a_worker(tmp_path)
        assert results == [expected, expected]

    def test_a_daemonic_process_opens_one_at_a_time(self, ct_ch4, monkeypatch, caplog):
        calls = []
        real = xr.open_mfdataset

        def record(*args, **kwargs):
            calls.append(kwargs["parallel"])
            return real(*args, **kwargs)

        monkeypatch.setattr(xr, "open_mfdataset", record)
        monkeypatch.setattr(
            multiprocessing,
            "current_process",
            lambda: SimpleNamespace(daemon=True, name="MainProcess"),
        )
        ct_ch4.workers = -1
        with caplog.at_level("INFO", logger="lair.noaa"):
            _ = ct_ch4.molefractions
        assert calls == [False]
        assert "one at a time" in caplog.text

    def test_a_main_process_still_opens_in_workers(self, ct_ch4, monkeypatch):
        calls = []
        real = xr.open_mfdataset

        def record(*args, **kwargs):
            calls.append(kwargs["parallel"])
            return real(*args, **kwargs)

        monkeypatch.setattr(xr, "open_mfdataset", record)
        ct_ch4.workers = -1
        _ = ct_ch4.molefractions
        assert calls == [True]


class TestCacheFolder:
    """The cache folder is made when the cache is first used, not at import."""

    @pytest.fixture(params=["read-only", "file"])
    def blocked(self, request, tmp_path, monkeypatch):
        """Point ``LAIR_CACHE_DIR`` where no folder can be made, and return it."""
        parent = tmp_path / "blocked"
        if request.param == "file":
            # Works for root too: nothing can be made inside a regular file
            parent.write_text("not a folder")
        else:
            parent.mkdir()
            parent.chmod(0o500)
            try:
                (parent / "probe").mkdir()
            except OSError:
                pass
            else:
                parent.chmod(0o700)
                pytest.skip("cannot make a read-only folder (running as root?)")
        cache_dir = parent / "cache"
        monkeypatch.setenv("LAIR_CACHE_DIR", str(cache_dir))
        yield cache_dir
        if parent.is_dir():
            parent.chmod(0o700)  # let pytest clean up

    @pytest.fixture(params=["ct_ch4", "ct_co2"])
    def ct(self, request):
        return request.getfixturevalue(request.param)

    def test_error_names_the_folder_and_the_variable(self, ct, blocked):
        ct.cache = True
        with pytest.raises(OSError, match="LAIR_CACHE_DIR") as err:
            _ = ct.molefractions
        assert str(blocked) in str(err.value)
        # Same kind of error as the file system raised (PermissionError, ...)
        assert type(err.value) is type(err.value.__cause__)
        assert not blocked.exists()

    def test_folder_that_exists_is_fine(self, tmp_path, monkeypatch):
        # Many processes (e.g. SLURM tasks) make the folder at about the same time
        from lair import config

        monkeypatch.setenv("LAIR_CACHE_DIR", str(tmp_path / "cache"))
        first = config._cache_file("a", "b.pkl")
        assert first.parent.is_dir()
        assert config._cache_file("a", "b.pkl") == first

    def test_variable_is_read_each_time_not_at_import(self, tmp_path, monkeypatch):
        # lair is already imported here: setting the variable now must count
        from lair import config

        for name in ("first", "second"):
            monkeypatch.setenv("LAIR_CACHE_DIR", str(tmp_path / name))
            path = config._cache_file("a", "b.pkl")
            assert path == tmp_path / name / "a" / "b.pkl"
            assert path.parent.is_dir()

    def test_no_cache_needs_no_folder(self, ct, blocked):
        assert ct.cache is False
        assert len(ct.molefractions.time) > 0
        assert not blocked.exists()


class TestDownloadRequests:
    @pytest.fixture
    def calls(self, monkeypatch):
        import lair.noaa as noaa

        calls = []
        monkeypatch.setattr(
            noaa,
            "ftp_download",
            lambda *args, **kwargs: calls.append((args, kwargs)),
        )
        return calls

    def test_default_sub_dirs_and_pattern(self, calls, tmp_path):
        ct = CarbonTrackerCO2("CT2019B", carbon_tracker_dir=tmp_path)
        ct.download(pattern="*2015-06*")
        version = "/products/carbontracker/co2/CT2019B"
        assert calls == [
            (
                (
                    "ftp.gml.noaa.gov",
                    [f"{version}/fluxes", f"{version}/molefractions"],
                    str(tmp_path / "co2" / "CT2019B"),
                ),
                {"prefix": version, "pattern": "*2015-06*"},
            )
        ]

    def test_gml_download_path(self, calls, tmp_path):
        g = GMLData("ch4", "uta", sample_type="pfp", gml_dir=str(tmp_path))
        assert g.download() == g.filepath
        assert calls == [
            (
                (
                    "ftp.gml.noaa.gov",
                    "/data/trace_gases/ch4/pfp/surface/txt/"
                    "ch4_uta_surface-pfp_1_ccgg_event.txt",
                    str(tmp_path / "ch4" / "pfp"),
                ),
                {},
            )
        ]


class TestGMLDataReading:
    def test_event_file_sorted_naive_utc(self, tmp_path):
        g = GMLData("ch4", "xxx", gml_dir=str(tmp_path))
        g.directory.mkdir(parents=True)
        g.filepath.write_text(
            "# header comment\n"
            "datetime value qcflag\n"
            "2020-01-02T07:00:00Z 1910.0 ...\n"
            "2020-01-01T00:00:00Z 1900.0 .X.\n"
        )
        data = g.data
        assert data.index.tz is None
        assert data.index.tolist() == [
            pd.Timestamp("2020-01-01 00:00"),
            pd.Timestamp("2020-01-02 07:00"),
        ]
        assert data["value"].tolist() == [1900.0, 1910.0]

    def test_a_name_with_capitals_reads_the_lower_case_file(self, tmp_path):
        lower = GMLData("ch4", "uta", gml_dir=str(tmp_path))
        lower.directory.mkdir(parents=True)
        lower.filepath.write_text("datetime value\n2020-01-01T00:00:00Z 1900.0\n")
        g = GMLData("CH4", "UTA", gml_dir=str(tmp_path))
        assert (g.specie, g.site) == ("ch4", "uta")
        assert g.filepath == lower.filepath
        assert g.data["value"].tolist() == [1900.0]

    def test_monthly_without_data_fields_raises(self, tmp_path):
        g = GMLData("ch4", "uta", frequency="month", gml_dir=str(tmp_path))
        g.directory.mkdir(parents=True)
        g.filepath.write_text("# no field list here\nUTA 1993 5 1788.16\n")
        with pytest.raises(ValueError, match="data_fields"):
            _ = g.data


def test_open_mfdataset_names_the_netcdf4_engine(monkeypatch):
    # As in inventories: xarray does not try every backend on every file.
    seen = {}

    def spy(files, **kwargs):
        seen.update(kwargs)
        return "opened"

    monkeypatch.setattr(noaa.xr, "open_mfdataset", spy)
    assert noaa._open_mfdataset(["a.nc"]) == "opened"
    assert seen["engine"] == "netcdf4"

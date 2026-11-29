"""
Tests for lair.hrrr.

Requires the `requests`/`formats`/`geo` extras (boto3/numcodecs/cartopy) —
skipped when not installed (run in the pixi environment for full coverage).
S3 URL construction, chunk decoding and the Winds download are tested against
in-memory chunks served by a fake boto3 resource; live HRRR fetches are not.
"""

import datetime as dt

import numpy as np
import pytest

hrrr = pytest.importorskip(
    "lair.hrrr", reason="requires boto3/numcodecs/cartopy", exc_type=ImportError
)


@pytest.fixture
def zarr_id():
    return hrrr.ZarrId(
        run_hour=dt.datetime(2024, 7, 18, 0),
        level_type="sfc",
        var_level="surface",
        var_name="TMP",
        model_type="fcst",
    )


class TestS3Urls:
    def test_group_url(self, zarr_id):
        assert (
            hrrr.create_s3_group_url(zarr_id)
            == "s3://hrrrzarr/sfc/20240718/20240718_00z_fcst.zarr/surface/TMP"
        )

    def test_subgroup_url(self, zarr_id):
        assert (
            hrrr.create_s3_subgroup_url(zarr_id)
            == "s3://hrrrzarr/sfc/20240718/20240718_00z_fcst.zarr/surface/TMP/surface"
        )

    def test_group_url_without_prefix(self, zarr_id):
        url = hrrr.create_s3_group_url(zarr_id, prefix=False)
        assert not url.startswith("s3://")
        assert url.endswith("surface/TMP")

    def test_chunk_url(self, zarr_id):
        assert hrrr.create_s3_chunk_url(zarr_id, "0.0").endswith(
            "surface/TMP/surface/TMP/0.0.0"
        )


def _group_key(run_hour):
    zid = hrrr.ZarrId(run_hour, "sfc", "10m_above_ground", "UGRD", "anl")
    return hrrr.create_s3_group_url(zid, prefix=False).split(".zarr")[0]


class TestS3KeyTimeZones:
    """The archive is keyed by UTC run hour, whatever zone the time is in (#99)."""

    def test_naive_is_utc(self):
        assert (
            _group_key(dt.datetime(2024, 1, 15, 12)) == "sfc/20240115/20240115_12z_anl"
        )

    def test_aware_utc(self):
        t = dt.datetime(2024, 1, 15, 12, tzinfo=dt.UTC)
        assert _group_key(t) == "sfc/20240115/20240115_12z_anl"

    @pytest.mark.parametrize(
        ("local", "key"),
        [
            # MST (-07:00): 05:00 local is 12 UTC
            (dt.datetime(2024, 1, 15, 5), "sfc/20240115/20240115_12z_anl"),
            # MDT (-06:00): 06:00 local is 12 UTC
            (dt.datetime(2024, 7, 15, 6), "sfc/20240715/20240715_12z_anl"),
            # 20:00 MST is 03 UTC the next day: the date in the key moves too
            (dt.datetime(2024, 1, 15, 20), "sfc/20240116/20240116_03z_anl"),
        ],
    )
    def test_aware_local_is_converted(self, local, key):
        from zoneinfo import ZoneInfo

        aware = local.replace(tzinfo=ZoneInfo("America/Denver"))
        assert _group_key(aware) == key

    def test_aware_pandas_timestamp(self):
        import pandas as pd

        t = pd.Timestamp("2024-01-15 05:00", tz="America/Denver")
        assert _group_key(t) == "sfc/20240115/20240115_12z_anl"

    def test_chunk_url_uses_utc(self):
        from zoneinfo import ZoneInfo

        zid = hrrr.ZarrId(
            dt.datetime(2024, 1, 15, 5, tzinfo=ZoneInfo("America/Denver")),
            "sfc",
            "10m_above_ground",
            "UGRD",
            "anl",
        )
        assert hrrr.create_s3_chunk_url(zid, "4.3") == (
            "sfc/20240115/20240115_12z_anl.zarr/10m_above_ground/UGRD/"
            "10m_above_ground/UGRD/4.3"
        )


def test_format_chunk_id_prepends_time(zarr_id):
    # fcst chunks are addressed as "0.<chunk_id>".
    assert zarr_id.format_chunk_id("3") == "0.3"


def test_generate_zarr_ids():
    times = [dt.datetime(2024, 7, 18, 0), dt.datetime(2024, 7, 18, 1)]
    ids = hrrr.generate_zarr_ids(
        times, level_type="sfc", variables=[("surface", "TMP")], model_type="fcst"
    )
    assert isinstance(ids, dict)
    key = ("surface", "TMP")
    assert key in ids
    # One ZarrId per requested time.
    assert len(ids[key]) == 2
    assert all(isinstance(z, hrrr.ZarrId) for z in ids[key])


class TestWindsFrame:
    def test_speed_is_from_components(self):
        import numpy as np
        import pandas as pd

        times = pd.date_range("2024-01-01", periods=2, freq="h")
        out = hrrr.winds_frame([3.0, 0.0], [4.0, 2.0], lon=-111.9, times=times)
        assert list(out.columns) == ["u", "v", "ws", "wd"]
        # rotation to earth-relative preserves the speed
        np.testing.assert_allclose(out["ws"], [5.0, 2.0])
        np.testing.assert_allclose(out["ws"], np.hypot(out["u"], out["v"]))

    def test_rotates_away_from_reference_longitude(self):
        import pandas as pd

        # A grid-north wind at 112 W blows toward 9.03 deg west of earth north,
        # i.e. from 170.97 deg (a flipped rotation gives 189.03).
        out = hrrr.winds_frame(
            [0.0], [10.0], lon=-112.0, times=pd.date_range("2024-01-01", periods=1)
        )
        assert out["u"].iloc[0] == pytest.approx(-1.57, abs=0.005)
        assert out["wd"].iloc[0] == pytest.approx(170.97, abs=0.01)


# --- chunk download/decode, hermetic -----------------------------------------
#
# HRRR zarr chunks are 150 x 150 blosc-compressed float16 grids (float32 for
# surface pressure); forecasts stack one such grid per lead time. The tests
# below build chunks like that in memory and serve them from a fake boto3 S3
# resource, so the decode/indexing path runs without AWS.


def _blosc(arr):
    """Compress an array the way the hrrrzarr chunks are stored."""
    import numcodecs

    return numcodecs.Blosc().encode(arr)


class _FakeS3:
    """Minimal stand-in for ``boto3.resource('s3')``: serves bytes by key."""

    def __init__(self, objects):
        self.objects = objects
        self.requested = []

    def Object(self, bucket, key):
        import io

        self.requested.append((bucket, key))
        body = io.BytesIO(self.objects[key])
        return type("Obj", (), {"get": lambda self: {"Body": body}})()


class _FakeS3Client:
    """
    Minimal stand-in for ``boto3.client('s3')``: serves bytes by key.

    ``delay(key)`` gives seconds to wait before answering, to make requests
    finish out of order.
    """

    def __init__(self, objects, delay=lambda key: 0.0):
        self.objects = objects
        self.delay = delay
        self.requested = []

    def get_object(self, Bucket, Key):
        import io
        import time

        self.requested.append((Bucket, Key))
        time.sleep(self.delay(Key))
        return {"Body": io.BytesIO(self.objects[Key])}


def _anl_id(var_name="UGRD", var_level="10m_above_ground", model_type="anl"):
    return hrrr.ZarrId(
        run_hour=dt.datetime(2024, 1, 1, 6),
        level_type="sfc",
        var_level=var_level,
        var_name=var_name,
        model_type=model_type,
    )


def test_format_chunk_id_analysis_is_unchanged():
    # Analyses have no time dimension, so the chunk id is used as-is
    assert _anl_id().format_chunk_id("4.5") == "4.5"


def test_generate_zarr_ids_fields():
    times = [dt.datetime(2024, 1, 1, h) for h in (0, 1, 2)]
    ids = hrrr.generate_zarr_ids(
        times,
        level_type="sfc",
        variables=[("UGRD", "10m_above_ground"), ("VGRD", "10m_above_ground")],
        model_type="anl",
    )
    assert list(ids) == [("UGRD", "10m_above_ground"), ("VGRD", "10m_above_ground")]
    ugrd = ids[("UGRD", "10m_above_ground")]
    assert [z.run_hour for z in ugrd] == times
    assert {(z.var_name, z.var_level, z.level_type, z.model_type) for z in ugrd} == {
        ("UGRD", "10m_above_ground", "sfc", "anl")
    }


class TestDecompressChunk:
    def test_analysis_is_150x150_float16(self):
        grid = np.arange(150 * 150, dtype="<f2").reshape(150, 150) / 64
        out = hrrr.decompress_chunk(_anl_id(), _blosc(grid))
        assert out.shape == (150, 150)
        assert out.dtype == np.dtype("<f2")
        np.testing.assert_array_equal(out, grid)

    def test_surface_pressure_is_float32(self):
        # float16 can't hold ~85000 Pa to the pascal; PRES is stored as float32
        grid = np.full((150, 150), 85123.0, dtype="<f4")
        zid = _anl_id(var_name="PRES", var_level="surface")
        out = hrrr.decompress_chunk(zid, _blosc(grid))
        assert out.dtype == np.dtype("<f4")
        assert out[0, 0] == 85123.0

    def test_forecast_stacks_lead_times(self):
        grid = np.stack([np.full((150, 150), h, dtype="<f2") for h in range(3)])
        out = hrrr.decompress_chunk(_anl_id(model_type="fcst"), _blosc(grid))
        assert out.shape == (3, 150, 150)
        np.testing.assert_array_equal(out[:, 7, 9], [0, 1, 2])


def _nearest_point(chunk_id="4.5", iy=7, ix=9):
    import xarray as xr

    return xr.Dataset(
        {
            "chunk_id": ((), chunk_id),
            "in_chunk_y": ((), iy),
            "in_chunk_x": ((), ix),
        }
    )


class TestGetValue:
    def test_analysis_value_at_in_chunk_y_x(self):
        grid = np.zeros((150, 150), dtype="<f2")
        grid[7, 9] = 3.5  # row = y, column = x
        grid[9, 7] = -1.0  # what a swapped x/y would read
        zid = _anl_id()
        key = hrrr.create_s3_chunk_url(zid, "4.5")
        s3 = _FakeS3({key: _blosc(grid)})

        value = hrrr.get_value(s3, zid, "4.5", _nearest_point())
        assert value == 3.5
        # Analysis chunks are addressed without the forecast "0." prefix
        assert s3.requested == [
            (
                "hrrrzarr",
                "sfc/20240101/20240101_06z_anl.zarr/10m_above_ground/UGRD/"
                "10m_above_ground/UGRD/4.5",
            )
        ]

    def test_forecast_returns_one_value_per_lead_time(self):
        grid = np.zeros((2, 150, 150), dtype="<f2")
        grid[:, 7, 9] = [1.5, 2.5]
        zid = _anl_id(model_type="fcst")
        key = hrrr.create_s3_chunk_url(zid, "4.5")
        assert key.endswith("/UGRD/0.4.5")
        s3 = _FakeS3({key: _blosc(grid)})
        np.testing.assert_array_equal(
            hrrr.get_value(s3, zid, "4.5", _nearest_point()), [1.5, 2.5]
        )

    def test_retrieve_object_reads_bucket_key(self):
        s3 = _FakeS3({"a/b": b"payload"})
        assert hrrr.retrieve_object(s3, "a/b") == b"payload"
        assert s3.requested == [("hrrrzarr", "a/b")]


def _chunk_index(lon, lat, spacing=3000.0):
    """
    A 5 x 5 chunk-index grid on the HRRR projection centred near (lon, lat).

    Each cell's chunk_id/in_chunk_* encode its (row, col) so the selected cell
    can be identified.
    """
    import cartopy.crs as ccrs
    import xarray as xr

    x0, y0 = hrrr.PROJECTION.transform_point(lon, lat, ccrs.PlateCarree())
    # Offset the grid so the point is not on a cell center; x and y offsets
    # differ so swapping them would pick a different cell
    x = x0 + spacing * (np.arange(5) - 2) + 0.2 * spacing
    y = y0 + spacing * (np.arange(5) - 2) - 0.4 * spacing
    rows, cols = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
    return xr.Dataset(
        {
            "chunk_id": (("y", "x"), np.vectorize(lambda r, c: f"{r}.{c}")(rows, cols)),
            "in_chunk_y": (("y", "x"), rows * 10),
            "in_chunk_x": (("y", "x"), cols * 10),
        },
        coords={"x": x, "y": y},
    )


def test_get_nearest_point_on_hrrr_projection():
    lon, lat = -111.85, 40.77
    index = _chunk_index(lon, lat)
    point = hrrr.get_nearest_point(lon, lat, index)
    # x offset +0.2 cell -> nearest column is the center one (2); y offset
    # -0.4 cell -> nearest row is still 2. A point 1 cell north lands on row 3.
    assert str(point.chunk_id.values) == "2.2"
    north = hrrr.get_nearest_point(lon, lat + 3000.0 / 111e3, index)
    assert str(north.chunk_id.values) == "3.2"


def _lonlat_beyond_east_edge(index, cells, spacing=3000.0):
    """Lon/lat of a point ``cells`` cells east of the index's last column."""
    import cartopy.crs as ccrs

    x = float(index.x.max()) + cells * spacing
    y = float(index.y.mean())
    return ccrs.PlateCarree().transform_point(x, y, hrrr.PROJECTION)


def test_get_nearest_point_within_half_a_cell_of_the_edge():
    index = _chunk_index(-97.5, 38.5)
    lon, lat = _lonlat_beyond_east_edge(index, 0.4)
    point = hrrr.get_nearest_point(lon, lat, index)
    assert str(point.chunk_id.values).endswith(".4")


@pytest.mark.parametrize("cells", [0.6, 50])
def test_get_nearest_point_outside_the_domain_raises(cells):
    index = _chunk_index(-97.5, 38.5)
    lon, lat = _lonlat_beyond_east_edge(index, cells)
    with pytest.raises(ValueError, match=rf"lon={lon}, lat={lat}.*outside"):
        hrrr.get_nearest_point(lon, lat, index)


def test_get_nearest_point_london_raises():
    with pytest.raises(ValueError, match=r"lon=-0\.1, lat=51\.5.*outside"):
        hrrr.get_nearest_point(-0.1, 51.5, _chunk_index(-97.5, 38.5))


def test_winds_end_to_end(monkeypatch):
    """Winds wires chunk index -> nearest point -> chunk download -> frame."""
    import xarray as xr

    # At HRRR's reference longitude (-97.5 deg) grid and earth axes coincide,
    # so the earth-relative winds equal the grid-relative ones
    lon, lat = -97.5, 38.5
    index = _chunk_index(lon, lat)
    times = [dt.datetime(2024, 1, 1, 0), dt.datetime(2024, 1, 1, 1)]
    u_grid, v_grid = [3.0, -2.0], [4.0, 0.5]

    # Center cell: chunk "2.2", in-chunk (y, x) = (20, 20)
    objects = {}
    for var, values in (("UGRD", u_grid), ("VGRD", v_grid)):
        for t, value in zip(times, values, strict=True):
            grid = np.full((150, 150), 99.0, dtype="<f2")
            grid[20, 20] = value
            zid = hrrr.ZarrId(t, "sfc", "10m_above_ground", var, "anl")
            objects[hrrr.create_s3_chunk_url(zid, "2.2")] = _blosc(grid)
    s3 = _FakeS3Client(objects)

    opened = []
    monkeypatch.setattr(hrrr.s3fs, "S3FileSystem", lambda anon: "fs")
    monkeypatch.setattr(hrrr.s3fs, "S3Map", lambda url, s3: url)
    monkeypatch.setattr(
        xr, "open_zarr", lambda store: opened.append(store) or index, raising=True
    )
    monkeypatch.setattr(hrrr.boto3, "client", lambda **kwargs: s3)

    winds = hrrr.Winds(lat=lat, lon=lon, times=times)

    assert opened == ["s3://hrrrzarr/grid/HRRR_chunk_index.zarr"]
    assert len(s3.requested) == 4  # 2 variables x 2 times
    assert list(winds.data.index) == times
    np.testing.assert_allclose(winds.data["u"], u_grid, atol=1e-6)
    np.testing.assert_allclose(winds.data["v"], v_grid, atol=1e-6)
    np.testing.assert_allclose(winds.data["ws"], [5.0, np.hypot(2.0, 0.5)])
    # (3, 4) blows toward the NE, i.e. from 216.87 deg; (-2, 0.5) blows toward
    # the WNW, i.e. from 104.04 deg
    np.testing.assert_allclose(winds.data["wd"], [216.87, 104.04], atol=0.01)


def test_winds_reads_utc_hour_for_aware_times(monkeypatch):
    """Aware times read the analysis of their UTC hour; the index keeps their zone."""
    from zoneinfo import ZoneInfo

    import xarray as xr

    lon, lat = -97.5, 38.5
    index = _chunk_index(lon, lat)
    utc_hours = [dt.datetime(2024, 1, 15, 12), dt.datetime(2024, 1, 15, 13)]
    times = [
        dt.datetime(2024, 1, 15, 5, tzinfo=ZoneInfo("America/Denver")),
        dt.datetime(2024, 1, 15, 6, tzinfo=ZoneInfo("America/Denver")),
    ]

    # The fake archive holds only the 12 and 13 UTC analyses, keyed as on S3
    objects = {}
    for var, values in (("UGRD", [3.0, -2.0]), ("VGRD", [4.0, 0.5])):
        for t, value in zip(utc_hours, values, strict=True):
            grid = np.full((150, 150), 99.0, dtype="<f2")
            grid[20, 20] = value
            zid = hrrr.ZarrId(t, "sfc", "10m_above_ground", var, "anl")
            objects[hrrr.create_s3_chunk_url(zid, "2.2")] = _blosc(grid)
    s3 = _FakeS3Client(objects)

    monkeypatch.setattr(hrrr.s3fs, "S3FileSystem", lambda anon: "fs")
    monkeypatch.setattr(hrrr.s3fs, "S3Map", lambda url, s3: url)
    monkeypatch.setattr(xr, "open_zarr", lambda store: index, raising=True)
    monkeypatch.setattr(hrrr.boto3, "client", lambda **kwargs: s3)

    winds = hrrr.Winds(lat=lat, lon=lon, times=times)

    assert sorted(key for _, key in s3.requested) == sorted(objects)
    assert list(winds.data.index) == times
    assert str(winds.data.index.tz) == "America/Denver"
    np.testing.assert_allclose(winds.data["u"], [3.0, -2.0], atol=1e-6)
    np.testing.assert_allclose(winds.data["v"], [4.0, 0.5], atol=1e-6)


class TestRunHourOnTheHour:
    """A run time off the hour would read the hour before's run (#251)."""

    @pytest.mark.parametrize(
        "t",
        [
            dt.datetime(2024, 1, 15, 13, 45),
            dt.datetime(2024, 1, 15, 13, 0, 30),
            dt.datetime(2024, 1, 15, 13, 0, 0, 1),
        ],
    )
    def test_off_the_hour_raises(self, t):
        with pytest.raises(ValueError, match="not on the hour"):
            hrrr.ZarrId(t, "sfc", "10m_above_ground", "UGRD", "anl")

    def test_aware_on_a_utc_hour_is_accepted(self):
        from zoneinfo import ZoneInfo

        # 18:30 in India (+05:30) is 13:00 UTC
        t = dt.datetime(2024, 1, 15, 18, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
        zid = hrrr.ZarrId(t, "sfc", "10m_above_ground", "UGRD", "anl")
        assert _group_key(zid.run_hour) == "sfc/20240115/20240115_13z_anl"

    def test_aware_off_a_utc_hour_raises(self):
        from zoneinfo import ZoneInfo

        # 13:00 in India is 07:30 UTC
        t = dt.datetime(2024, 1, 15, 13, tzinfo=ZoneInfo("Asia/Kolkata"))
        with pytest.raises(ValueError, match="not on the hour"):
            hrrr.ZarrId(t, "sfc", "10m_above_ground", "UGRD", "anl")

    def test_winds_rejects_minutes(self, monkeypatch):
        import xarray as xr

        s3 = _FakeS3Client({})
        monkeypatch.setattr(hrrr.s3fs, "S3FileSystem", lambda anon: "fs")
        monkeypatch.setattr(hrrr.s3fs, "S3Map", lambda url, s3: url)
        monkeypatch.setattr(
            xr, "open_zarr", lambda store: _chunk_index(-97.5, 38.5), raising=True
        )
        monkeypatch.setattr(hrrr.boto3, "client", lambda **kwargs: s3)

        with pytest.raises(ValueError, match="13:45"):
            hrrr.Winds(lat=38.5, lon=-97.5, times=[dt.datetime(2024, 1, 15, 13, 45)])
        assert s3.requested == []


def test_retrieve_object_with_client():
    s3 = _FakeS3Client({"a/b": b"payload"})
    assert hrrr.retrieve_object(s3, "a/b") == b"payload"
    assert s3.requested == [("hrrrzarr", "a/b")]


@pytest.mark.parametrize("max_workers", [1, 8])
def test_winds_keeps_time_order_on_threads(monkeypatch, max_workers):
    """Downloads on threads finish out of order; the values keep the times' order."""
    import xarray as xr

    lon, lat = -97.5, 38.5
    times = [dt.datetime(2024, 1, 1, h) for h in range(12)]
    objects, delays = {}, {}
    for var, sign in (("UGRD", 1.0), ("VGRD", -1.0)):
        for i, t in enumerate(times):
            grid = np.full((150, 150), 99.0, dtype="<f2")
            grid[20, 20] = sign * i
            zid = hrrr.ZarrId(t, "sfc", "10m_above_ground", var, "anl")
            key = hrrr.create_s3_chunk_url(zid, "2.2")
            objects[key] = _blosc(grid)
            delays[key] = 0.002 * (len(times) - i)  # the first hour answers last
    s3 = _FakeS3Client(objects, delay=delays.__getitem__)

    monkeypatch.setattr(hrrr.s3fs, "S3FileSystem", lambda anon: "fs")
    monkeypatch.setattr(hrrr.s3fs, "S3Map", lambda url, s3: url)
    monkeypatch.setattr(
        xr, "open_zarr", lambda store: _chunk_index(lon, lat), raising=True
    )
    monkeypatch.setattr(hrrr.boto3, "client", lambda **kwargs: s3)

    winds = hrrr.Winds(lat=lat, lon=lon, times=times, max_workers=max_workers)

    assert len(s3.requested) == 2 * len(times)
    assert list(winds.data.index) == times
    np.testing.assert_allclose(winds.data["u"], np.arange(12), atol=1e-6)
    np.testing.assert_allclose(winds.data["v"], -np.arange(12), atol=1e-6)


def test_winds_connection_pool_holds_one_connection_per_thread(monkeypatch):
    """Botocore's pool of 10 would discard connections with 16 threads (#258)."""
    import xarray as xr

    clients = []

    def fake_client(**kwargs):
        clients.append(kwargs)
        return _FakeS3Client({})

    monkeypatch.setattr(hrrr.s3fs, "S3FileSystem", lambda anon: "fs")
    monkeypatch.setattr(hrrr.s3fs, "S3Map", lambda url, s3: url)
    monkeypatch.setattr(
        xr, "open_zarr", lambda store: _chunk_index(-97.5, 38.5), raising=True
    )
    monkeypatch.setattr(hrrr.boto3, "client", fake_client)

    # The run time is off the hour, so Winds stops after making its client.
    times = [dt.datetime(2024, 1, 15, 13, 45)]
    for max_workers in (16, 3):
        with pytest.raises(ValueError, match="13:45"):
            hrrr.Winds(lat=38.5, lon=-97.5, times=times, max_workers=max_workers)

    assert [c["config"].max_pool_connections for c in clients] == [16, 3]


@pytest.mark.parametrize("max_workers", [0, -2])
def test_winds_rejects_fewer_than_one_worker(monkeypatch, max_workers):
    s3fs_calls = []
    monkeypatch.setattr(hrrr.s3fs, "S3FileSystem", lambda anon: s3fs_calls.append(anon))
    with pytest.raises(ValueError, match="max_workers"):
        hrrr.Winds(
            lat=38.5,
            lon=-97.5,
            times=[dt.datetime(2024, 1, 15, 13)],
            max_workers=max_workers,
        )
    assert s3fs_calls == []  # nothing was opened

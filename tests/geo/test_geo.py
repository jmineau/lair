"""
Tests for lair.geo.

Requires the `geo` extra (cartopy/shapely/pyproj/rasterio/rioxarray) — skipped
when not installed (run in the pixi environment for full coverage). The pure
geometry/coordinate helpers are tested here; the plotting and regridding paths
are not.
"""

import numpy as np
import pytest
from xarray import DataArray

# exc_type=ImportError: lair._optional re-raises missing extras as a plain
# ImportError (not ModuleNotFoundError), which importorskip ignores by default.
geo = pytest.importorskip(
    "lair.geo", reason="requires the `geo` extra", exc_type=ImportError
)


@pytest.fixture(autouse=True)
def _agg():
    """Draw on the headless backend and close every figure after each test."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    yield
    plt.close("all")


class TestBboxExtent:
    def test_bbox2extent(self):
        # bbox [W, S, E, N] -> extent [W, E, S, N]
        assert geo.bbox2extent([-112, 40, -111, 41]) == [-112, -111, 40, 41]

    def test_extent2bbox(self):
        assert geo.extent2bbox([-112, -111, 40, 41]) == [-112, 40, -111, 41]

    def test_round_trip(self):
        bbox = [-112, 40, -111, 41]
        assert geo.extent2bbox(geo.bbox2extent(bbox)) == bbox


class TestDMS:
    def test_dms2dd(self):
        assert geo.dms2dd(40, 30, 0) == pytest.approx(40.5)

    def test_dms2dd_seconds(self):
        assert geo.dms2dd(0, 0, 3600) == pytest.approx(1.0)

    def test_dms2dd_negative_degrees(self):
        # The sign of d applies to the whole angle: -40 deg 30' is -40.5, not -39.5.
        assert geo.dms2dd(-40, 30, 0) == pytest.approx(-40.5)
        assert geo.dms2dd(-111, 30, 36) == pytest.approx(-111.51)

    def test_dms2dd_negative_zero_degrees(self):
        # -0 deg 30' (a float -0.0 keeps its sign)
        assert geo.dms2dd(-0.0, 30) == pytest.approx(-0.5)

    def test_dms2dd_strings(self):
        assert geo.dms2dd("40", "30", "0") == pytest.approx(40.5)

    @pytest.mark.parametrize("bad", ["abc", None])
    def test_dms2dd_unparseable_is_nan(self, bad):
        assert np.isnan(geo.dms2dd(40, bad))


class TestWrapLons:
    def test_interval_is_half_open(self):
        # [base, base + period): 180 wraps to -180.
        out = np.asarray(geo.wrap_lons(np.array([-180.0, 180.0])))
        np.testing.assert_allclose(out, [-180.0, -180.0])

    def test_wraps_into_180_range(self):
        out = np.asarray(geo.wrap_lons(np.array([10.0, 190.0, 350.0])))
        np.testing.assert_allclose(out, [10.0, -170.0, -10.0])


class TestDistanceHelpers:
    def test_bearing_due_north(self):
        assert geo.bearing(40, -111, 41, -111) == pytest.approx(0.0)

    def test_haversine_one_degree_latitude(self):
        # ~111 km per degree of latitude.
        assert geo.haversine(40, -111, 41, -111) == pytest.approx(111.19, abs=0.1)

    def test_earth_radius_equator(self):
        assert geo.earth_radius(0.0) == pytest.approx(6378.137, abs=1e-3)

    def test_cosine_weights(self):
        np.testing.assert_allclose(
            geo.cosine_weights(np.array([0.0, 60.0])), [1.0, 0.5]
        )

    def test_bearing_final_bearing_in_range(self):
        b = geo.bearing(40, -111, 41, -110, final=True)
        assert 0.0 <= b < 360.0

    def test_haversine_near_antipodal_is_not_nan(self):
        # Rounding can push the haversine term a just above 1 -> sqrt(1 - a) NaN.
        d = geo.haversine(-87.5, -180.0, 87.5, 0.0)  # exact antipodes
        assert not np.isnan(d)
        assert d == pytest.approx(np.pi * 6371, rel=1e-6)

    def test_haversine_broadcasts_scalar_against_array(self):
        # A fixed point against many points (e.g. distance from a site).
        d = geo.haversine(40, -111, np.array([41.0, 42.0]), np.array([-111.0, -111.0]))
        np.testing.assert_allclose(d, [111.19, 222.39], atol=0.1)

    def test_haversine_in_radians(self):
        # One degree of latitude along a meridian is R * pi / 180 = 111.195 km
        lat1, lat2 = np.deg2rad(40.0), np.deg2rad(41.0)
        d = geo.haversine(lat1, 0.0, lat2, 0.0, deg=False)
        assert d == pytest.approx(6371 * np.pi / 180, rel=1e-12)


# Worked example from https://www.movable-type.co.uk/scripts/latlong.html:
# Land's End (50 03 59N, 005 42 53W) -> John o' Groats (58 38 38N, 003 04 12W)
LANDS_END = (50 + 3 / 60 + 59 / 3600, -(5 + 42 / 60 + 53 / 3600))
JOHN_O_GROATS = (58 + 38 / 60 + 38 / 3600, -(3 + 4 / 60 + 12 / 3600))


class TestBearing:
    """lair#23: verify bearing against published and independent references."""

    @pytest.mark.parametrize(
        "p2, expected",
        [
            ((41, -111), 0.0),  # north
            ((40, -110), 89.678),  # east (not exactly 90: great circle)
            ((39, -111), 180.0),  # south
            ((40, -112), 270.322),  # west
        ],
    )
    def test_cardinal_directions(self, p2, expected):
        assert geo.bearing(40, -111, *p2) == pytest.approx(expected, abs=1e-3)

    def test_movable_type_initial(self):
        # 009 07 11 on the reference page
        b = geo.bearing(*LANDS_END, *JOHN_O_GROATS)
        assert b == pytest.approx(9 + 7 / 60 + 11 / 3600, abs=1 / 3600)

    def test_movable_type_final(self):
        # 011 16 31 on the reference page. The old implementation returned
        # initial + 180 (~189 deg) here.
        b = geo.bearing(*LANDS_END, *JOHN_O_GROATS, final=True)
        assert b == pytest.approx(11 + 16 / 60 + 31 / 3600, abs=1 / 3600)

    def test_final_equals_reverse_of_return_leg(self):
        fwd_final = geo.bearing(35, 45, 35, 135, final=True)
        back_initial = geo.bearing(35, 135, 35, 45)
        assert fwd_final == pytest.approx((back_initial + 180) % 360)

    def test_meridian_initial_equals_final(self):
        assert geo.bearing(40, -111, 45, -111, final=True) == pytest.approx(0.0)

    def test_radians_input_gives_degrees_output(self):
        b = geo.bearing(*np.deg2rad([35, 45, 35, 135]), deg=False)
        assert b == pytest.approx(geo.bearing(35, 45, 35, 135))

    def test_coincident_points(self):
        assert geo.bearing(40, -111, 40, -111) == 0.0

    def test_broadcasts_scalar_against_array(self):
        b = geo.bearing(40, -111, np.array([41.0, 39.0]), np.array([-111.0, -111.0]))
        np.testing.assert_allclose(b, [0.0, 180.0], atol=1e-9)

    def test_matches_pyproj_sphere(self):
        """Initial and final bearings agree with pyproj's geodesic on a sphere."""
        pyproj = pytest.importorskip("pyproj")
        g = pyproj.Geod(a=6371000, b=6371000)
        rng = np.random.default_rng(0)
        lat1, lat2 = rng.uniform(-80, 80, (2, 200))
        lon1, lon2 = rng.uniform(-180, 180, (2, 200))
        az12, az21, _ = g.inv(lon1, lat1, lon2, lat2)
        init = geo.bearing(lat1, lon1, lat2, lon2)
        final = geo.bearing(lat1, lon1, lat2, lon2, final=True)

        # compare on the circle (359.9999 == 0.0000)
        def angdiff(a, b):
            return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)

        assert angdiff(init, az12 % 360).max() < 1e-6
        assert angdiff(final, (az21 + 180) % 360).max() < 1e-6
        assert ((init >= 0) & (init < 360)).all()

    def test_haversine_radius_argument(self):
        # One degree of arc on a unit sphere is 1 degree in radians.
        assert geo.haversine(40, -111, 41, -111, R=1.0) == pytest.approx(
            np.deg2rad(1.0), abs=1e-6
        )

    def test_earth_radius_decreases_to_poles(self):
        r = np.asarray(geo.earth_radius(np.array([0.0, 90.0])))
        assert r[0] == pytest.approx(6378.137, abs=1e-3)  # equatorial
        assert r[1] < r[0]  # polar radius is smaller

    def test_earth_radius_dataarray_has_its_own_attributes(self):
        # The radius used to carry the latitude's attributes, among them
        # units: degrees_north and axis: 'Y' (issue #139).
        lat_attrs = {
            "units": "degrees_north",
            "long_name": "latitude",
            "standard_name": "latitude",
            "axis": "Y",
        }
        lat = DataArray(np.arange(40.0, 45.0), dims="lat", attrs=dict(lat_attrs))
        radius = geo.earth_radius(lat)
        assert radius.attrs == {"long_name": "Earth radius", "units": "km"}
        assert radius.name == "earth_radius"
        assert radius.dims == ("lat",)
        np.testing.assert_allclose(radius.values, geo.earth_radius(lat.values))
        # The latitude is untouched
        assert lat.attrs == lat_attrs
        assert lat.name is None

    def test_earth_radius_of_a_coordinate(self, latlon_grid):
        # A coordinate is named for itself (lat), which a Dataset refuses as the
        # name of a variable on that coordinate.
        lat = latlon_grid["lat"]
        lat_attrs = dict(lat.attrs)
        radius = geo.earth_radius(lat)
        assert radius.attrs == {"long_name": "Earth radius", "units": "km"}
        assert radius.name == "earth_radius"
        assert list(radius.to_dataset()) == ["earth_radius"]
        assert lat.attrs == lat_attrs
        assert lat.name == "lat"


class TestCRS:
    def test_epsg_roundtrip(self):
        crs = geo.CRS(4326)
        assert crs.epsg == 4326

    def test_proj4_and_wkt_are_strings(self):
        crs = geo.CRS(4326)
        # pyproj warns on every conversion to a PROJ string
        with pytest.warns(UserWarning, match="lose important projection"):
            proj4 = crs.proj4
        assert isinstance(proj4, str) and proj4
        assert isinstance(crs.wkt, str) and crs.wkt

    def test_repr_and_str_mention_epsg(self):
        crs = geo.CRS(4326)
        assert "4326" in str(crs)
        assert "4326" in repr(crs)

    @pytest.mark.parametrize(
        "kind", ["int", "EPSG string", "pyproj", "rasterio", "cartopy", "CRS"]
    )
    def test_any_kind_of_crs_gives_the_same_crs(self, kind):
        # EPSG:5070 is NAD83 / Conus Albers, whichever library made it
        import cartopy.crs as ccrs
        import pyproj
        import rasterio

        crs = {
            "int": 5070,
            "EPSG string": "EPSG:5070",
            "pyproj": pyproj.CRS.from_epsg(5070),
            "rasterio": rasterio.CRS.from_epsg(5070),
            "cartopy": ccrs.epsg(5070),
            "CRS": geo.CRS(5070),
        }[kind]
        assert geo.CRS(crs).epsg == 5070

    def test_a_wkt_string_is_read(self):
        wkt = geo.CRS(5070).wkt
        assert geo.CRS(wkt).epsg == 5070

    def test_conversions_return_objects(self):
        crs = geo.CRS(4326)
        assert crs.to_cartopy() is not None
        assert crs.to_rasterio() is not None
        assert crs.to_pyproj() is not None


def test_write_rio_crs_sets_crs():
    grid = geo.generate_regular_grid(-112, -108, 1.0, 40, 44, 1.0)
    assert grid.rio.crs is None
    out = geo.write_rio_crs(grid, 4326)
    assert out.rio.crs is not None


def test_basegrid_copy_is_independent():
    grid = geo.write_rio_crs(
        geo.generate_regular_grid(-112, -110, 1.0, 40, 42, 1.0), 4326
    )
    bgrid = geo.BaseGrid(grid, crs=geo.CRS(4326))
    assert isinstance(bgrid.copy(), geo.BaseGrid)


def test_points_along_line():
    from shapely import LineString

    pts = geo.points_along_line(LineString([(0, 0), (0, 1)]), spacing=0.25)
    # 0, 0.25, 0.5, 0.75, 1.0 -> 5 points along the segment.
    assert len(pts) == 5


def _points_along_line_cases():
    from shapely import LineString, MultiLineString

    curve = [(np.cos(t), np.sin(t)) for t in np.linspace(0, np.pi, 25)]
    lasso = [(0, 0), (1, 0), (1.5, 0.5), (1, 1), (1, 0), (1.2, -0.7)]
    return {
        "straight": (LineString([(0, 0), (0, 1)]), 0.25),
        "diagonal": (LineString([(0, 0), (1, 1)]), 0.3),
        "branch": (MultiLineString([[(0, 0), (2, 0)], [(1, 0), (1, 1.5)]]), 0.4),
        "cross": (MultiLineString([[(-1, 0), (1, 0)], [(0, -1), (0, 1)]]), 0.35),
        "loop": (LineString([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]), 0.3),
        "curve": (LineString(curve), 0.2),
        "disjoint": (MultiLineString([[(0, 0), (1, 0)], [(0, 0.1), (1, 0.1)]]), 0.25),
        "lasso": (LineString(lasso), 0.3),
    }


# Output of the original (state-level BFS) implementation, before the #35
# rewrite. The rewrite must reproduce it exactly, except where float error in
# the old exact distance comparisons skipped a node exactly `spacing` away
# (branch: 1.2 - 0.8 = 0.3999999999999999 < 0.4 put the point at 1.24).
_POINTS_ALONG_LINE_EXPECTED = {
    "straight": [
        (0.0, 0.0),
        (0.0, 0.25),
        (0.0, 0.5),
        (0.0, 0.75),
        (0.0, 1.0),
    ],
    "diagonal": [
        (0.0, 0.0),
        (0.22917, 0.22917),
        (0.45833, 0.45833),
        (0.6875, 0.6875),
        (0.91667, 0.91667),
    ],
    "branch": [
        (0.0, 0.0),
        (0.4, 0.0),
        (0.8, 0.0),
        (1.2, 0.0),
        (1.0, 0.35526),
        (1.6, 0.0),
        (1.0, 0.78947),
        (2.0, 0.0),
        (1.0, 1.22368),
    ],
    "cross": [
        (-1.0, 0.0),
        (-0.62069, 0.0),
        (-0.24138, 0.0),
        (0.13793, 0.0),
        (0.0, -0.34483),
        (0.0, 0.34483),
        (0.51724, 0.0),
        (0.0, -0.72414),
        (0.0, 0.72414),
        (0.89655, 0.0),
    ],
    "loop": [
        (0.0, 0.0),
        (0.32353, 0.0),
        (0.0, 0.32353),
        (0.64706, 0.0),
        (0.0, 0.64706),
        (0.97059, 0.0),
        (0.0, 0.97059),
        (1.0, 0.32353),
        (0.32353, 1.0),
        (1.0, 0.64706),
        (0.64706, 1.0),
        (1.0, 0.97059),
    ],
    "curve": [
        (1.0, 0.0),
        (0.97686, 0.20384),
        (0.91561, 0.39944),
        (0.81412, 0.57769),
        (0.67901, 0.73175),
        (0.51554, 0.85564),
        (0.3296, 0.9419),
        (0.13053, 0.99144),
        (-0.07459, 0.99511),
        (-0.27651, 0.95992),
        (-0.46648, 0.88256),
        (-0.63686, 0.76871),
        (-0.78103, 0.62281),
        (-0.89082, 0.44972),
        (-0.96593, 0.25882),
        (-0.99633, 0.05594),
    ],
    "disjoint": [
        (0.0, 0.0),
        (0.25, 0.0),
        (0.5, 0.0),
        (0.75, 0.0),
        (1.0, 0.0),
    ],
    "lasso": [
        (0.0, 0.0),
        (0.32353, 0.0),
        (0.64706, 0.0),
        (0.97059, 0.0),
        (1.20833, 0.20833),
        (1.08, -0.28),
        (1.0, 0.44118),
        (1.4375, 0.4375),
        (1.168, -0.588),
        (1.0, 0.76471),
    ],
}


class TestPointsAlongLine:
    @pytest.mark.parametrize("case", list(_POINTS_ALONG_LINE_EXPECTED))
    def test_matches_reference(self, case):
        line, spacing = _points_along_line_cases()[case]
        pts = geo.points_along_line(line, spacing=spacing)
        assert [(p.x, p.y) for p in pts] == _POINTS_ALONG_LINE_EXPECTED[case]

    @pytest.mark.parametrize("case", list(_POINTS_ALONG_LINE_EXPECTED))
    def test_points_at_least_spacing_apart(self, case):
        line, spacing = _points_along_line_cases()[case]
        xy = np.array([(p.x, p.y) for p in geo.points_along_line(line, spacing)])
        d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        # Up to float error: distances of exactly `spacing` are allowed
        assert d[np.triu_indices(len(xy), k=1)].min() >= spacing - 1e-12

    @pytest.mark.parametrize("resolution_factor", [None, 0.5, 0.05])
    @pytest.mark.parametrize("decimals", [None, 3, 8])
    def test_step_and_rounding_do_not_move_the_points(
        self, resolution_factor, decimals
    ):
        # 0, 0.25, 0.5, 0.75 and 1 on a unit line, however finely it is walked
        from shapely import LineString

        pts = geo.points_along_line(
            LineString([(0, 0), (1, 0)]),
            spacing=0.25,
            resolution_factor=resolution_factor,
            decimals=decimals,
        )
        assert [p.x for p in pts] == pytest.approx([0, 0.25, 0.5, 0.75, 1.0], abs=1e-3)
        assert [p.y for p in pts] == [0.0] * 5

    def test_rejects_nonpositive_spacing(self):
        from shapely import LineString

        with pytest.raises(ValueError, match="spacing"):
            geo.points_along_line(LineString([(0, 0), (1, 0)]), spacing=0)

    def test_small_spacing_is_even(self):
        # Sub-1e-5 steps used to collapse onto a fixed 5-decimal grid, giving
        # 19 points spaced 5e-5 or 6e-5 (#35)
        from shapely import LineString

        pts = geo.points_along_line(LineString([(0, 0), (0.001, 0)]), spacing=5e-5)
        x = np.array([p.x for p in pts])
        assert len(pts) == 21
        np.testing.assert_allclose(np.diff(np.sort(x)), 5e-5)

    def test_long_line(self):
        # Runtime is near-linear in the number of points; this took tens of
        # minutes with the original state-level BFS (#35)
        from shapely import LineString

        pts = geo.points_along_line(LineString([(0, 0), (1000, 0)]), spacing=1.0)
        assert len(pts) == 1001
        np.testing.assert_allclose([p.x for p in pts], np.arange(1001))


def test_generate_regular_grid_returns_dataarray():
    from xarray import DataArray

    grid = geo.generate_regular_grid(-112, -110, 1.0, 40, 42, 1.0)
    assert isinstance(grid, DataArray)
    assert grid.dims == ("lat", "lon")


class TestGenerateRegularGrid:
    def test_quarter_degree_centres_not_rounded(self):
        grid = geo.generate_regular_grid(0, 1, 0.25, 0, 1, 0.25)
        np.testing.assert_allclose(grid.lon.values, [0.125, 0.375, 0.625, 0.875])
        np.testing.assert_allclose(np.diff(grid.lat.values), 0.25)

    def test_large_spacing_centres_not_rounded(self):
        grid = geo.generate_regular_grid(0, 100, 25, 0, 100, 25)
        np.testing.assert_allclose(grid.lon.values, [12.5, 37.5, 62.5, 87.5])

    def test_offset_origin(self):
        grid = geo.generate_regular_grid(-112.0125, -111.0, 0.1, 40.0, 41.0, 0.1)
        assert grid.lon.values[0] == pytest.approx(-111.9625, abs=1e-12)
        np.testing.assert_allclose(np.diff(grid.lon.values), 0.1)
        assert grid.lat.values.tolist()[:3] == [40.05, 40.15, 40.25]

    def test_cell_count(self):
        # Cells whose center falls inside [min, max)
        grid = geo.generate_regular_grid(-112.2, -111.75, 0.05, 40.45, 40.93, 0.05)
        assert grid.sizes == {"lat": 10, "lon": 9}

    def test_chunks(self):
        pytest.importorskip("dask")
        grid = geo.generate_regular_grid(0, 4, 1, 0, 4, 1, chunks={"lon": 2, "lat": 2})
        assert grid.chunks == ((2, 2), (2, 2))


def test_round_latlon():
    import numpy as np
    import xarray as xr

    da = xr.DataArray(
        np.zeros((2, 2)),
        coords={"lat": [40.001, 41.004], "lon": [-112.002, -111.006]},
        dims=["lat", "lon"],
    )
    out = geo.round_latlon(da, lat_deci=2, lon_deci=2)
    assert out.lat.values.tolist() == [40.0, 41.0]
    assert out.lon.values.tolist() == [-112.0, -111.01]


def test_basegrid_construction():
    grid = geo.generate_regular_grid(-112, -110, 1.0, 40, 42, 1.0)
    bgrid = geo.BaseGrid(grid, crs=geo.CRS(4326))
    assert isinstance(bgrid, geo.BaseGrid)


@pytest.fixture
def latlon_grid():
    """
    A 5x6 regular lat/lon Dataset (1 deg) with rio CRS + cf-recognizable axes.

    This is the shape the clip/regrid/resample helpers expect: 1D lat/lon
    carrying degrees_north/east units, rio spatial dims set, and an EPSG:4326
    CRS. (``latlon_grid.emis`` is the DataArray version.)
    """
    import xarray as xr

    lat = np.arange(40.0, 45.0, 1.0)
    lon = np.arange(-114.0, -108.0, 1.0)
    rng = np.random.default_rng(0)
    ds = xr.Dataset(
        {"emis": (("lat", "lon"), rng.random((len(lat), len(lon))))},
        coords={"lat": lat, "lon": lon},
    )
    ds.lat.attrs["units"] = "degrees_north"
    ds.lon.attrs["units"] = "degrees_east"
    ds = ds.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
    return geo.write_rio_crs(ds, 4326)


class TestClip:
    def test_clip_bbox_is_inclusive(self, latlon_grid):
        clipped = geo.clip(latlon_grid, bbox=(-113, 41, -110, 43), crs=4326)
        assert clipped.sizes == {"lat": 3, "lon": 4}
        # The clipped grid is a strict subset of the original extent.
        assert clipped.lat.min() >= 41 and clipped.lat.max() <= 43

    def test_clip_takes_no_extent(self, latlon_grid):
        extent = (-113, -110, 41, 43)
        with pytest.raises(TypeError, match="extent2bbox"):
            geo.clip(latlon_grid, extent=extent, crs=4326)
        with pytest.raises(TypeError, match="extent2bbox"):
            geo.BaseGrid(latlon_grid.emis, crs=4326).clip(extent=extent)
        # The bridge converts it
        by_bbox = geo.clip(latlon_grid, bbox=geo.extent2bbox(extent), crs=4326)
        assert by_bbox.sizes == {"lat": 3, "lon": 4}

    def test_clip_geom(self, latlon_grid):
        from shapely.geometry import box

        clipped = geo.clip(latlon_grid, geom=box(-113, 41, -110, 43), crs=4326)
        # Cells centered on the polygon's edge are kept, as with a bbox
        assert clipped.sizes == {"lat": 3, "lon": 4}

    @pytest.mark.parametrize("container", ["list", "ndarray", "geoseries"])
    def test_clip_geom_collections(self, latlon_grid, container):
        from shapely.geometry import box

        geoms = [box(-113, 41, -110, 43)]
        if container == "ndarray":
            geoms = np.array(geoms)
        elif container == "geoseries":
            gpd = pytest.importorskip("geopandas")
            geoms = gpd.GeoSeries(geoms)
        clipped = geo.clip(latlon_grid, geom=geoms, crs=4326)
        single = geo.clip(latlon_grid, geom=box(-113, 41, -110, 43), crs=4326)
        assert clipped.sizes == single.sizes

    @pytest.fixture
    def edge_grid(self):
        """4 by 4 cells, centers 40.65 to 40.95 N and -112.15 to -111.85 E."""
        import xarray as xr

        def make(lat_descending=False, lon_descending=False):
            lat = np.array([40.65, 40.75, 40.85, 40.95])
            lon = np.array([-112.15, -112.05, -111.95, -111.85])
            lat = lat[::-1] if lat_descending else lat
            lon = lon[::-1] if lon_descending else lon
            da = xr.DataArray(
                np.arange(16.0).reshape(4, 4),
                coords={"lat": lat, "lon": lon},
                dims=("lat", "lon"),
            )
            da = da.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
            return geo.write_rio_crs(da, 4326)

        return make

    @pytest.mark.parametrize("lat_descending", [False, True])
    @pytest.mark.parametrize("lon_descending", [False, True])
    def test_geom_keeps_cells_centered_on_its_edge(
        self, edge_grid, lat_descending, lon_descending
    ):
        # A polygon whose corners are the outer centers keeps every cell, the
        # same cells as the bbox, whichever way the coordinates run (#222)
        import xarray as xr
        from shapely.geometry import box

        grid = edge_grid(lat_descending, lon_descending)
        by_geom = geo.clip(grid, geom=box(-112.15, 40.65, -111.85, 40.95))
        by_bbox = geo.clip(grid, bbox=(-112.15, 40.65, -111.85, 40.95))
        assert by_geom.sizes == {"lat": 4, "lon": 4}
        assert by_geom.notnull().all()
        xr.testing.assert_equal(by_geom, by_bbox)

    @pytest.mark.parametrize("lat_descending", [False, True])
    def test_geom_edge_cells_on_every_side(self, edge_grid, lat_descending):
        # Each side of the polygon on a row or column of centers keeps it
        from shapely.geometry import box

        grid = edge_grid(lat_descending)
        for poly, lat, lon in [
            (box(-112.05, 40.65, -111.85, 40.95), 4, 3),  # west side on a column
            (box(-112.15, 40.65, -111.95, 40.95), 4, 3),  # east
            (box(-112.15, 40.75, -111.85, 40.95), 3, 4),  # south
            (box(-112.15, 40.65, -111.85, 40.85), 3, 4),  # north
        ]:
            clipped = geo.clip(grid, geom=poly)
            assert clipped.sizes == {"lat": lat, "lon": lon}

    @pytest.mark.parametrize("lat_descending", [False, True])
    def test_geom_cell_on_a_hole_edge(self, edge_grid, lat_descending):
        # The edge rule holds for a hole: a center on its edge is kept, one
        # inside it is not
        from shapely.geometry import box

        grid = edge_grid(lat_descending)
        outer = box(-112.3, 40.5, -111.7, 41.1)
        hole = box(-112.05, 40.75, -111.95, 40.85)  # its corners are centers
        clipped = geo.clip(grid, geom=outer.difference(hole))
        assert clipped.sizes == {"lat": 4, "lon": 4}
        assert clipped.notnull().all()
        inside = box(-112.06, 40.74, -111.94, 40.86)  # no center on its edge
        clipped = geo.clip(grid, geom=outer.difference(inside))
        assert int(clipped.isnull().sum()) == 4

    def test_geom_takes_no_keyword_arguments(self, edge_grid):
        from shapely.geometry import box

        with pytest.raises(TypeError, match="all_touched"):
            geo.clip(
                edge_grid(), geom=box(-112.2, 40.6, -111.8, 41.0), all_touched=True
            )

    def test_geom_outside_the_data_raises(self, edge_grid):
        from rioxarray.exceptions import NoDataInBounds
        from shapely.geometry import box

        with pytest.raises(NoDataInBounds):
            geo.clip(edge_grid(), geom=box(0, 0, 1, 1))

    def test_geom_on_a_dataset_masks_only_the_grid_variables(self, edge_grid):
        # A variable without latitude and longitude stays as it is, as with rio.clip
        import xarray as xr
        from shapely.geometry import box

        grid = edge_grid().expand_dims(time=[0, 1]).rename("v")
        ds = grid.to_dataset().assign(k=("time", [1.0, 2.0]))
        ds = geo.write_rio_crs(ds.rio.set_spatial_dims(x_dim="lon", y_dim="lat"), 4326)
        clipped = geo.clip(ds, geom=box(-112.05, 40.65, -111.85, 40.85))
        assert clipped["k"].dims == ("time",)
        assert clipped["v"].sizes == {"time": 2, "lat": 3, "lon": 3}
        xr.testing.assert_equal(
            clipped["v"], geo.clip(grid, geom=box(-112.05, 40.65, -111.85, 40.85))
        )

    def test_geom_in_another_crs(self, edge_grid):
        import pyproj
        import shapely
        from shapely.geometry import box

        to_utm = pyproj.Transformer.from_crs(
            "EPSG:4326", "EPSG:32612", always_xy=True
        ).transform
        # Inside the middle four cells (0.1 degrees wide), nowhere near an edge
        poly = shapely.transform(
            box(-112.09, 40.71, -111.91, 40.89),
            lambda xy: np.column_stack(to_utm(xy[:, 0], xy[:, 1])),
        )
        clipped = geo.clip(edge_grid(), geom=poly, crs="EPSG:32612")
        assert clipped.sizes == {"lat": 2, "lon": 2}

    @pytest.fixture
    def lcc_grid(self):
        """A 1 km Lambert conformal grid over Utah (issue #248)."""
        import xarray as xr

        lcc = (
            "+proj=lcc +lat_1=33 +lat_2=45 +lat_0=40 +lon_0=-97 +x_0=0 +y_0=0 "
            "+ellps=WGS84 +units=m +no_defs"
        )
        x = np.arange(-1_500_000, -900_000, 1000.0)
        y = np.arange(-450_000, 350_000, 1000.0)
        da = xr.DataArray(
            np.ones((y.size, x.size)), coords={"y": y, "x": x}, dims=("y", "x")
        )
        return geo.write_rio_crs(da.rio.set_spatial_dims(x_dim="x", y_dim="y"), lcc)

    def test_geom_edges_follow_the_curve_in_a_projected_grid(self, lcc_grid):
        """A lon/lat box keeps the cells whose centers are in it, not a chord."""
        import pyproj
        import shapely

        west, south, east, north = -114.05, 37.0, -109.05, 42.0
        clipped = geo.clip(
            lcc_grid, geom=shapely.box(west, south, east, north), crs="EPSG:4326"
        ).reindex_like(lcc_grid)

        # The truth: each cell center in lon/lat, tested against the box
        to_lonlat = pyproj.Transformer.from_crs(
            lcc_grid.rio.crs, "EPSG:4326", always_xy=True
        )
        xx, yy = np.meshgrid(lcc_grid["x"].values, lcc_grid["y"].values)
        lon, lat = to_lonlat.transform(xx, yy)
        inside = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)

        # On main, 1672 cells (of 236186) differ
        assert int((clipped.notnull().values != inside).sum()) == 0

    def test_geom_in_the_data_crs_is_not_densified(self, lcc_grid):
        """Edges are straight in the data's own CRS: the polygon is used as given."""
        import shapely

        box = shapely.box(-1_200_000, -100_000, -1_100_000, 100_000)
        clipped = geo.clip(lcc_grid, geom=box, crs=lcc_grid.rio.crs)
        assert clipped.sizes == {"y": 201, "x": 101}
        assert clipped.notnull().all()

    def test_geom_on_a_one_cell_grid_in_another_crs(self):
        """A grid one cell wide both ways has no cell size to densify to."""
        import shapely
        import xarray as xr

        da = xr.DataArray(
            np.ones((1, 1)),
            coords={"lat": [40.75], "lon": [-112.05]},
            dims=("lat", "lon"),
        )
        da = geo.write_rio_crs(da.rio.set_spatial_dims(x_dim="lon", y_dim="lat"), 4326)
        # UTM 12N coordinates of about (-112.05, 40.75)
        box = shapely.box(400_000, 4_500_000, 430_000, 4_530_000)
        clipped = geo.clip(da, geom=box, crs="EPSG:32612")
        assert clipped.sizes == {"lat": 1, "lon": 1}

    def test_bbox_keeps_the_same_cells_as_the_box_as_a_geom(self, edge_grid, lcc_grid):
        # A bbox used to keep every cell it overlapped, a geom only the cells
        # whose centers are in it (#292)
        import shapely
        import xarray as xr
        from rioxarray.exceptions import NoDataInBounds

        grid = edge_grid()
        bb = (-112.12, 40.68, -111.92, 40.88)  # cuts through the edge cells
        by_bbox = geo.clip(grid, bbox=bb)
        assert by_bbox.sizes == {"lat": 2, "lon": 2}  # 3 by 3 on main
        xr.testing.assert_equal(by_bbox, geo.clip(grid, geom=shapely.box(*bb)))
        with pytest.raises(NoDataInBounds):  # holds no cell center
            geo.clip(grid, bbox=(-112.14, 40.76, -112.06, 40.84))

        bb = (-114.05, 37.0, -109.05, 42.0)  # curved on the Lambert grid
        xr.testing.assert_equal(
            geo.clip(lcc_grid, bbox=bb), geo.clip(lcc_grid, geom=shapely.box(*bb))
        )

    def test_bbox_takes_no_keyword_arguments(self, latlon_grid):
        with pytest.raises(TypeError, match="no keyword arguments"):
            geo.clip(latlon_grid, bbox=(-113, 41, -110, 43), auto_expand=True)

    def test_requires_exactly_one_selector(self, latlon_grid):
        import shapely

        with pytest.raises(ValueError, match="Exactly one"):
            geo.clip(
                latlon_grid,
                bbox=(-113, 41, -110, 43),
                geom=shapely.box(-113, 41, -110, 43),
            )
        with pytest.raises(ValueError, match="Exactly one"):
            geo.clip(latlon_grid)


class TestGridcellArea:
    def test_areas_positive_and_shaped(self, latlon_grid):
        area = geo.gridcell_area(latlon_grid)
        assert area.sizes == {"lat": 5, "lon": 6}
        assert float(area.min()) > 0

    def test_area_decreases_toward_poles(self, latlon_grid):
        area = geo.gridcell_area(latlon_grid)
        # Cell area shrinks with latitude (cos weighting).
        assert float(area.isel(lat=0).mean()) > float(area.isel(lat=-1).mean())

    def test_radius_array(self, latlon_grid):
        # An array R (e.g. per-latitude radius) must not be truth-tested, and
        # each row takes its own radius.
        R = geo.earth_radius(latlon_grid["lat"])
        area = geo.gridcell_area(latlon_grid, R=R)
        for i, r in enumerate(np.asarray(R)):
            row = geo.gridcell_area(latlon_grid, R=float(r)).isel(lat=i)
            np.testing.assert_allclose(area.isel(lat=i), row)

    def test_radius_scalar(self, latlon_grid):
        a1 = geo.gridcell_area(latlon_grid, R=1.0)
        a2 = geo.gridcell_area(latlon_grid, R=2.0)
        np.testing.assert_allclose(a2, 4 * a1)

    @pytest.mark.parametrize("descending_y", [False, True])
    def test_metre_grid(self, descending_y):
        # A 3 x 4 grid of 2 km x 1 km cells in UTM 12N; north-up rasters store
        # y descending, which must not give negative areas.
        import xarray as xr

        x = 4e5 + 2000.0 * np.arange(4)
        y = 4.5e6 + 1000.0 * np.arange(3)
        if descending_y:
            y = y[::-1]
        ds = xr.Dataset(
            {"v": (("y", "x"), np.ones((3, 4)))}, coords={"y": y, "x": x}
        ).rio.set_spatial_dims(x_dim="x", y_dim="y")
        ds = geo.write_rio_crs(ds, 32612)
        area = geo.gridcell_area(ds)
        assert area.dims == ("y", "x")
        np.testing.assert_allclose(area.values, 2.0)
        assert area.attrs == {"units": "km2"}

    def test_attributes_are_only_units(self, latlon_grid):
        # The earth radius carried the latitude's attributes in, among them
        # axis: 'Y', which marks a coordinate (issue #136).
        assert geo.gridcell_area(latlon_grid).attrs == {"units": "km2"}
        assert geo.gridcell_area(latlon_grid.emis).attrs == {"units": "km2"}
        radius = geo.earth_radius(latlon_grid["lat"])
        assert geo.gridcell_area(latlon_grid, R=radius).attrs == {"units": "km2"}

    def test_from_latlon(self, latlon_grid):
        area = geo.gridcell_area_from_latlon(latlon_grid.lat, latlon_grid.lon)
        assert isinstance(area, np.ndarray)
        np.testing.assert_allclose(area, geo.gridcell_area(latlon_grid).values)


class TestResampleRegrid:
    def test_resample_centres_not_rounded(self, latlon_grid):
        pytest.importorskip("xesmf")
        # 0.25 deg cells starting at the 39.5 edge are centred on 39.625, not 39.62
        fine = geo.resample(latlon_grid, 0.25)
        assert fine.lat.values[0] == pytest.approx(39.625, abs=1e-12)
        np.testing.assert_allclose(np.diff(fine.lat.values), 0.25)

    def test_resample_coarsens(self, latlon_grid):
        pytest.importorskip("xesmf")
        coarse = geo.resample(latlon_grid, 2.0)
        # Coarser resolution -> fewer cells than the 1-degree input.
        assert coarse.sizes["lat"] < latlon_grid.sizes["lat"]
        assert coarse.sizes["lon"] < latlon_grid.sizes["lon"]
        assert coarse.rio.crs is not None

    @staticmethod
    def _fine_flux():
        """A random flux on a 0.1 degree grid, 3.0 degrees north-south and 4.0 east-west."""
        import xarray as xr

        lat = np.round(np.arange(39.05, 42.0, 0.1), 2)
        lon = np.round(np.arange(-113.95, -110.0, 0.1), 2)
        rng = np.random.default_rng(0)
        ds = xr.Dataset(
            {"flux": (("lat", "lon"), rng.random((lat.size, lon.size)))},
            coords={"lat": lat, "lon": lon},
        )
        ds.lat.attrs["units"] = "degrees_north"
        ds.lon.attrs["units"] = "degrees_east"
        ds = ds.rio.set_spatial_dims(x_dim="lon", y_dim="lat")
        return geo.write_rio_crs(ds, 4326)

    @staticmethod
    def _total(ds):
        """Flux times area, summed: the quantity a conservative regrid keeps."""
        return float((ds.flux * geo.gridcell_area(ds)).sum())

    @pytest.mark.parametrize(
        "resolution, shape",
        [
            (0.5, (6, 8)),  # divides both widths: no extra cell
            (0.2, (15, 20)),
            (0.3, (10, 14)),  # 4.0 / 0.3: a 14th cell, 110.1 W to 109.8 W
            (0.7, (5, 6)),
            ((0.3, 0.7), (5, 14)),  # (x_res, y_res)
        ],
    )
    def test_resample_covers_the_source(self, resolution, shape):
        pytest.importorskip("xesmf")
        out = geo.resample(self._fine_flux(), resolution, regrid_method="conservative")
        assert (out.sizes["lat"], out.sizes["lon"]) == shape
        dx, dy = (
            resolution if isinstance(resolution, tuple) else (resolution, resolution)
        )
        # The cells start at the source's edge and the last one ends at or past it
        assert out.lon.values[0] - dx / 2 == pytest.approx(-114.0)
        assert out.lat.values[0] - dy / 2 == pytest.approx(39.0)
        assert out.lon.values[-1] + dx / 2 >= -110.0 - 1e-9
        assert out.lat.values[-1] + dy / 2 >= 42.0 - 1e-9
        assert out.lon.values[-1] - dx / 2 < -110.0
        assert out.lat.values[-1] - dy / 2 < 42.0

    @pytest.mark.parametrize("resolution", [0.5, 0.2, 0.3, 0.7, (0.3, 0.7)])
    def test_conservative_resample_keeps_the_total(self, resolution):
        pytest.importorskip("xesmf")
        # 0.3 over 4.0 degrees lost the last 0.1 degree strip: 2.4% of the total
        flux = self._fine_flux()
        out = geo.resample(flux, resolution, regrid_method="conservative")
        assert self._total(out) == pytest.approx(self._total(flux), rel=1e-3)

    def test_last_cell_holds_the_part_inside(self):
        # The last longitude cell is a third inside the source: a third of the flux
        pytest.importorskip("xesmf")
        flux = self._fine_flux()
        flux["flux"][:] = 1.0
        out = geo.resample(flux, 0.3, regrid_method="conservative")
        np.testing.assert_allclose(out.flux.isel(lon=slice(None, -1)), 1.0, atol=1e-3)
        np.testing.assert_allclose(out.flux.isel(lon=-1), 1 / 3, atol=1e-3)

    def test_bilinear_keeps_the_cells_with_a_center_inside(self):
        # A point method would put a zero in a last cell centered outside the source
        pytest.importorskip("xesmf")
        flux = self._fine_flux()
        out = geo.resample(flux, 0.3)
        assert (out.sizes["lat"], out.sizes["lon"]) == (10, 13)
        assert out.lon.values[-1] < -110.0

    @staticmethod
    def _larger_grid():
        """0.5 degree cells reaching a degree past the source on every side."""
        out = geo.generate_regular_grid(-115.0, -109.0, 0.5, 38.0, 43.0, 0.5)
        out.lat.attrs["units"] = "degrees_north"
        out.lon.attrs["units"] = "degrees_east"
        return out

    # nearest_s2d is left out: it gives every cell its nearest source cell, however far
    @pytest.mark.parametrize("method", ["bilinear", "patch"])
    def test_regrid_outside_the_source_is_nan(self, method):
        # xesmf leaves an unmapped cell at 0 unless told otherwise (#180)
        pytest.importorskip("xesmf")
        flux = self._fine_flux()
        flux["flux"][:] = 280.0
        out = geo.regrid(flux, self._larger_grid(), method=method).flux
        outside = (out.lat < 39) | (out.lat > 42) | (out.lon < -114) | (out.lon > -110)
        assert out.where(outside).isnull().all()
        np.testing.assert_allclose(out.where(~outside, drop=True), 280.0)

    def test_conservative_regrid_outside_the_source_is_nan(self):
        # Cells wholly outside are NaN; cells overlapping the source are kept, so
        # the total does not change. ESMF draws cell edges as great circles, so the
        # row sharing the source's southern edge overlaps it by a sliver (values
        # near 1e-4 of the flux) and is left out of the check.
        pytest.importorskip("xesmf")
        flux = self._fine_flux()
        out = geo.regrid(flux, self._larger_grid(), method="conservative")
        outside = (out.lat < 39) | (out.lat > 42) | (out.lon < -114) | (out.lon > -110)
        apart = (out.lat < 38.5) | (out.lat > 42) | (out.lon < -114) | (out.lon > -110)
        assert out.flux.where(apart).isnull().all()
        assert out.flux.where(~outside).notnull().sum() == (~outside).sum()
        assert self._total(out) == pytest.approx(self._total(flux), rel=1e-3)

    def test_bilinear_resample_to_finer_has_no_zeros(self):
        # The outer ring of a finer grid is outside the source's outermost
        # centers: bilinear cannot reach it, which gave 280 K a ring of 0 K (#180)
        pytest.importorskip("xesmf")
        flux = self._fine_flux()
        flux["flux"][:] = 280.0
        out = geo.resample(flux, 0.05).flux
        assert not (out == 0).any()
        assert out.isel(lat=0).isnull().all() and out.isel(lon=-1).isnull().all()
        np.testing.assert_allclose(out.isel(lat=slice(1, -1), lon=slice(1, -1)), 280.0)

    @staticmethod
    def _longitudes(lon0, width):
        """A 280 K field on 10 degree cells from ``lon0`` over ``width`` degrees of longitude."""
        import xarray as xr

        lon = lon0 + 5 + 10.0 * np.arange(int(width // 10))
        lat = np.arange(-85.0, 90, 10.0)
        field = xr.DataArray(
            np.full((lat.size, lon.size), 280.0),
            dims=("lat", "lon"),
            coords={"lat": lat, "lon": lon},
        )
        return geo.write_rio_crs(
            field.rio.set_spatial_dims(x_dim="lon", y_dim="lat"), 4326
        )

    @pytest.mark.parametrize("lon0", [-180.0, 0.0])
    def test_bilinear_resample_of_a_global_field_wraps(self, lon0):
        # Without periodic=True the columns next to the dateline (or the 0/360
        # seam) were NaN: the source does reach across it
        pytest.importorskip("xesmf")
        out = geo.resample(self._longitudes(lon0, 360), 5.0)
        assert out.sizes["lon"] == 72
        np.testing.assert_allclose(out.isel(lat=slice(1, -1)), 280.0)

    def test_bilinear_resample_of_a_field_with_a_gap_is_not_periodic(self):
        # 350 degrees of longitude leave a gap of one cell: the edge columns of
        # the output stay NaN, as outside any source
        pytest.importorskip("xesmf")
        out = geo.resample(self._longitudes(-180.0, 350), 5.0)
        assert out.isel(lon=0).isnull().all() and out.isel(lon=-1).isnull().all()
        np.testing.assert_allclose(out.isel(lat=slice(1, -1), lon=slice(1, -1)), 280.0)

    @pytest.mark.parametrize("method", ["conservative", "conservative_normed"])
    def test_conservative_resample_of_a_global_field(self, method):
        # xesmf ignores periodic for these: no NaN, the total is kept
        pytest.importorskip("xesmf")
        field = self._longitudes(-180.0, 360)
        out = geo.resample(field, 5.0, regrid_method=method)
        np.testing.assert_allclose(out, 280.0)

    def test_regrid_to_target_grid(self, latlon_grid):
        pytest.importorskip("xesmf")
        out_grid = geo.generate_regular_grid(-114, -108, 2.0, 40, 45, 2.0)
        out_grid.lat.attrs["units"] = "degrees_north"
        out_grid.lon.attrs["units"] = "degrees_east"
        regridded = geo.regrid(latlon_grid, out_grid)
        assert regridded.sizes["lat"] == out_grid.sizes["lat"]
        assert regridded.sizes["lon"] == out_grid.sizes["lon"]


class TestDataArrayInput:
    """
    DataArray in -> DataArray out for the cf-bounds helpers (#34).

    cf_xarray's bounds helpers are Dataset-only, so these used to raise
    AttributeError on a DataArray.
    """

    @pytest.fixture
    def da(self, latlon_grid):
        da = latlon_grid.emis
        da.attrs["units"] = "kg m-2 s-1"
        return da

    def test_gridcell_area(self, latlon_grid, da):
        area = geo.gridcell_area(da)
        np.testing.assert_allclose(area, geo.gridcell_area(latlon_grid))

    def test_gridcell_area_metre_grid(self):
        import xarray as xr

        x = 4e5 + 2000.0 * np.arange(4)
        y = 4.5e6 + 1000.0 * np.arange(3)
        da = xr.DataArray(
            np.ones((3, 4)), coords={"y": y, "x": x}, dims=("y", "x"), name="v"
        )
        da = geo.write_rio_crs(da.rio.set_spatial_dims(x_dim="x", y_dim="y"), 32612)
        np.testing.assert_allclose(geo.gridcell_area(da).values, 2.0)

    def test_resample(self, latlon_grid, da):
        pytest.importorskip("xesmf")
        out = geo.resample(da, 2.0)
        assert isinstance(out, DataArray)
        assert out.name == "emis"
        assert out.attrs["units"] == "kg m-2 s-1"
        assert out.rio.crs is not None
        np.testing.assert_allclose(out, geo.resample(latlon_grid, 2.0).emis)

    def test_resample_unnamed(self, da):
        pytest.importorskip("xesmf")
        out = geo.resample(da.rename(None), 2.0)
        assert isinstance(out, DataArray)
        assert out.name is None

    def test_regrid(self, latlon_grid, da):
        pytest.importorskip("xesmf")
        out_grid = geo.generate_regular_grid(-114, -108, 2.0, 40, 45, 2.0)
        out_grid.lat.attrs["units"] = "degrees_north"
        out_grid.lon.attrs["units"] = "degrees_east"
        out = geo.regrid(da, out_grid)
        assert isinstance(out, DataArray)
        assert out.name == "emis"
        np.testing.assert_allclose(out, geo.regrid(latlon_grid, out_grid).emis)

    def test_basegrid(self, da):
        pytest.importorskip("xesmf")
        bgrid = geo.BaseGrid(da, crs=4326)
        coarse = bgrid.resample(2.0)
        assert isinstance(coarse.data, DataArray)
        assert coarse.data.sizes["lat"] < da.sizes["lat"]
        assert float(bgrid.gridcell_area.min()) > 0


def _geod_cell_area(lat1, lat2, lon1, lon2, n=400):
    """A lat-lon cell's area [km2] from pyproj's geodesics, its parallels densified."""
    pyproj = pytest.importorskip("pyproj")
    lons = np.linspace(lon1, lon2, n)
    poly_lon = np.r_[lons, lons[::-1]]
    poly_lat = np.r_[np.full(n, lat1), np.full(n, lat2)]
    area, _ = pyproj.Geod(ellps="WGS84").polygon_area_perimeter(poly_lon, poly_lat)
    return abs(area) / 1e6


class TestGridcellAreaEllipsoid:
    """Areas on the WGS84 ellipsoid, not on a sphere of the latitude's radius (#144)."""

    def test_cell_near_salt_lake_city(self):
        # 0.1-degree cell 40.70-40.80 N, 111.90-111.80 W. The latitude's radius
        # on a sphere gave 93.611 km2, EPA's own grid_cell_area (a sphere of
        # about 6371 km) is 93.667, the ellipsoid 93.783.
        area = geo.gridcell_area_from_latlon([40.65, 40.75, 40.85], [-111.95, -111.85])
        assert area[1, 1] == pytest.approx(93.7834690077, rel=1e-10)
        assert area[1, 1] == pytest.approx(
            _geod_cell_area(40.7, 40.8, -111.9, -111.8), rel=1e-9
        )

    @pytest.mark.parametrize("lat", [0.5, 30.5, 40.5, 60.5, 80.5, 89.5])
    def test_one_degree_cells_match_geodesic_areas(self, lat):
        area = geo.gridcell_area_from_latlon([lat - 1, lat], [0.5, 1.5])[1, 0]
        expected = _geod_cell_area(lat - 0.5, lat + 0.5, 1.0, 2.0)
        assert area == pytest.approx(expected, rel=1e-8)

    def test_global_grid_sums_to_the_ellipsoid_area(self):
        # The surface area of the WGS84 ellipsoid: 510,065,621.724 km2
        area = geo.gridcell_area_from_latlon(
            np.arange(-89.5, 90.0), np.arange(-179.5, 180.0)
        )
        assert area.sum() == pytest.approx(510_065_621.724, rel=1e-11)

    def test_centers_on_the_poles(self):
        # The cells at the poles are half as tall: their edges stop at 90
        area = geo.gridcell_area_from_latlon(np.arange(-90.0, 91.0), [0.5, 1.5])
        assert area[0, 0] == pytest.approx(area[-1, 0])
        assert area[0, 0] == pytest.approx(
            _geod_cell_area(89.5, 90.0, 1.0, 2.0), rel=1e-6
        )
        # One 1-degree column from pole to pole: 1/360 of the ellipsoid
        assert area[:, 0].sum() == pytest.approx(510_065_621.724 / 360, rel=1e-11)

    def test_sphere_with_R(self):
        R = 6371.0
        area = geo.gridcell_area_from_latlon(
            [40.65, 40.75, 40.85], [-111.95, -111.85], R=R
        )
        expected = (
            R**2
            * np.deg2rad(0.1)
            * (np.sin(np.deg2rad(40.8)) - np.sin(np.deg2rad(40.7)))
        )
        assert area[1, 1] == pytest.approx(expected, rel=1e-12)

    def test_descending_lat_gives_the_same_areas(self, latlon_grid):
        area = geo.gridcell_area(latlon_grid)
        flipped = geo.gridcell_area(latlon_grid.isel(lat=slice(None, None, -1)))
        np.testing.assert_allclose(flipped.values[::-1], area.values)

    def test_coordinates_are_the_grid_s(self, latlon_grid):
        area = geo.gridcell_area(latlon_grid)
        assert area.dims == ("lat", "lon")
        assert set(area.coords) == {"lat", "lon", "spatial_ref"}

    def test_two_dimensional_lat_lon_raises(self, latlon_grid):
        import xarray as xr

        lon2d, lat2d = np.meshgrid(latlon_grid.lon.values, latlon_grid.lat.values)
        grid = xr.Dataset(
            coords={
                "lat": (("y", "x"), lat2d, {"units": "degrees_north"}),
                "lon": (("y", "x"), lon2d, {"units": "degrees_east"}),
                "y": np.arange(lat2d.shape[0]),
                "x": np.arange(lat2d.shape[1]),
            }
        ).rio.set_spatial_dims(x_dim="x", y_dim="y")
        grid = geo.write_rio_crs(grid, 4326)
        with pytest.raises(ValueError, match="1-D lat and lon"):
            geo.gridcell_area(grid)


class TestGridcellAreaCRS:
    """Any geographic CRS is lat/lon, not only EPSG:4326 (#34)."""

    @pytest.mark.parametrize("crs", ["OGC:CRS84", 4269])
    def test_geographic_crs(self, latlon_grid, crs):
        area = geo.gridcell_area(geo.write_rio_crs(latlon_grid, crs))
        np.testing.assert_allclose(area, geo.gridcell_area(latlon_grid))

    def test_no_crs_is_value_error(self, latlon_grid):
        grid = latlon_grid.drop_vars("spatial_ref")
        assert grid.rio.crs is None
        with pytest.raises(ValueError, match="no CRS"):
            geo.gridcell_area(grid)

    def test_non_metre_projected_crs(self, latlon_grid):
        # Utah Central in US survey feet: projected, but not meters
        grid = geo.write_rio_crs(latlon_grid, 3566)
        with pytest.raises(ValueError, match="Only lat-lon and meter grids"):
            geo.gridcell_area(grid)


class TestBaseGridOperations:
    def test_clip_reads_bbox_in_degrees_on_a_projected_grid(self):
        # The same lon/lat box keeps the same cells with geo.clip and
        # BaseGrid.clip; before #292 BaseGrid read it in meters (no data)
        import pyproj

        lcc = "+proj=lcc +lat_1=33 +lat_2=45 +lat_0=40 +lon_0=-97 +ellps=WGS84 +units=m"
        to_lcc = pyproj.Transformer.from_crs(4326, lcc, always_xy=True)
        x0, y0 = to_lcc.transform(-111.9, 40.75)
        steps = 1000 * np.arange(-10, 10) + 500
        p = geo.write_rio_crs(
            DataArray(
                np.ones((20, 20)),
                dims=("y", "x"),
                coords={"x": x0 + steps, "y": y0 + steps},
            ),
            lcc,
        )
        bb = (-111.95, 40.70, -111.85, 40.80)
        grid = geo.BaseGrid(p, lcc)
        expected = dict(geo.clip(p, bbox=bb).sizes)
        assert dict(grid.clip(bbox=bb).data.sizes) == expected
        # bounds in the data's own meters still work with crs=
        x_bounds = (x0 - 3000, y0 - 3000, x0 + 3000, y0 + 3000)
        assert grid.clip(bbox=x_bounds, crs=grid.crs).data.sizes["x"] == 6

    def test_clip_returns_new_grid(self, latlon_grid):
        bgrid = geo.BaseGrid(latlon_grid, crs=4326)
        clipped = bgrid.clip(bbox=(-113, 41, -110, 43))
        assert clipped is not bgrid
        assert clipped.data.sizes == {"lat": 3, "lon": 4}
        # Original is untouched (not inplace).
        assert bgrid.data.sizes == {"lat": 5, "lon": 6}

    def test_clip_inplace(self, latlon_grid):
        bgrid = geo.BaseGrid(latlon_grid, crs=4326)
        same = bgrid.clip(bbox=(-113, 41, -110, 43), inplace=True)
        assert same is bgrid
        assert bgrid.data.sizes == {"lat": 3, "lon": 4}

    def test_resample(self, latlon_grid):
        pytest.importorskip("xesmf")
        bgrid = geo.BaseGrid(latlon_grid, crs=4326)
        coarse = bgrid.resample(2.0)
        assert coarse.data.sizes["lat"] < latlon_grid.sizes["lat"]

    def test_regrid_to_target(self, latlon_grid):
        pytest.importorskip("xesmf")
        out_grid = geo.generate_regular_grid(-114, -108, 2.0, 40, 45, 2.0)
        out_grid.lat.attrs["units"] = "degrees_north"
        out_grid.lon.attrs["units"] = "degrees_east"
        bgrid = geo.BaseGrid(latlon_grid, crs=4326)
        regridded = bgrid.regrid(out_grid)
        assert regridded.data.sizes["lat"] == out_grid.sizes["lat"]

    def test_regrid_inplace(self, latlon_grid):
        pytest.importorskip("xesmf")
        out_grid = geo.generate_regular_grid(-114, -108, 2.0, 40, 45, 2.0)
        out_grid.lat.attrs["units"] = "degrees_north"
        out_grid.lon.attrs["units"] = "degrees_east"
        bgrid = geo.BaseGrid(latlon_grid, crs=4326)
        assert bgrid.regrid(out_grid, inplace=True) is bgrid
        assert bgrid.data.sizes["lat"] == out_grid.sizes["lat"]

    def test_resample_inplace(self, latlon_grid):
        pytest.importorskip("xesmf")
        bgrid = geo.BaseGrid(latlon_grid, crs=4326)
        assert bgrid.resample(2.0, inplace=True) is bgrid
        assert bgrid.data.sizes["lat"] < latlon_grid.sizes["lat"]

    @pytest.mark.parametrize("inplace", [False, True])
    def test_reproject_a_constant_field_stays_constant(self, inplace):
        pytest.importorskip("xesmf")
        # UTM 12N cells of 1 km around Salt Lake City, a field of 3: a bilinear
        # regrid onto lat/lon cannot make any other value where it has a source
        import xarray as xr
        from pyproj import Transformer

        x = 4.1e5 + 1000.0 * np.arange(10)
        y = 4.51e6 + 1000.0 * np.arange(10)
        lon, lat = Transformer.from_crs(32612, 4326, always_xy=True).transform(
            *np.meshgrid(x, y)
        )
        ds = xr.Dataset(
            {"v": (("y", "x"), np.full((10, 10), 3.0))},
            coords={
                "y": y,
                "x": x,
                "lat": (("y", "x"), lat, {"units": "degrees_north"}),
                "lon": (("y", "x"), lon, {"units": "degrees_east"}),
            },
        ).rio.set_spatial_dims(x_dim="x", y_dim="y")
        bgrid = geo.BaseGrid(geo.write_rio_crs(ds, 32612), crs=32612)
        out = bgrid.reproject(0.02, inplace=inplace)
        assert (out is bgrid) == inplace
        assert out.crs.epsg == 4326
        assert {"lat", "lon"} <= set(out.data.dims)
        # The cell at the middle of the source patch is 3 (cells beyond the
        # patch have no source to take a value from)
        middle = out.data["v"].sel(
            lat=lat[4:6, 4:6].mean(), lon=lon[4:6, 4:6].mean(), method="nearest"
        )
        assert float(middle) == pytest.approx(3.0)
        # Any other cell has no source: 0 or NaN, whichever regrid gives there
        values = out.data["v"].values
        has_source = np.isfinite(values) & ~np.isclose(values, 0.0)
        np.testing.assert_allclose(values[has_source], 3.0)

    def test_gridcell_area_property(self, latlon_grid):
        bgrid = geo.BaseGrid(latlon_grid, crs=4326)
        assert float(bgrid.gridcell_area.min()) > 0

    @pytest.mark.parametrize("crs", [4326, "OGC:CRS84", "EPSG:4269"])
    def test_reproject_rejects_latlon(self, latlon_grid, crs):
        # Any geographic source CRS is already lat/lon
        bgrid = geo.BaseGrid(latlon_grid, crs=crs)
        with pytest.raises(ValueError, match="already in lat lon"):
            bgrid.reproject(2.0)


class TestOperationsLeaveTheInput:
    """
    clip, regrid, resample and reproject return a new grid, leaving the input as it was.

    They copy the grid shallowly and give the copy new data, so none of them may
    write into the data the input still holds.
    """

    @staticmethod
    def _utm_grid():
        import xarray as xr
        from pyproj import Transformer

        x = 4.1e5 + 1000.0 * np.arange(10)
        y = 4.51e6 + 1000.0 * np.arange(10)
        lon, lat = Transformer.from_crs(32612, 4326, always_xy=True).transform(
            *np.meshgrid(x, y)
        )
        ds = xr.Dataset(
            {"v": (("y", "x"), np.full((10, 10), 3.0), {"units": "kg"})},
            coords={
                "y": y,
                "x": x,
                "lat": (("y", "x"), lat, {"units": "degrees_north"}),
                "lon": (("y", "x"), lon, {"units": "degrees_east"}),
            },
        ).rio.set_spatial_dims(x_dim="x", y_dim="y")
        return geo.BaseGrid(geo.write_rio_crs(ds, 32612), crs=32612)

    @staticmethod
    def _call(name, bgrid, **kwargs):
        if name == "clip":
            return bgrid.clip(bbox=(-113, 41, -110, 43), **kwargs)
        if name == "regrid":
            out_grid = geo.generate_regular_grid(-114, -108, 2.0, 40, 45, 2.0)
            out_grid.lat.attrs["units"] = "degrees_north"
            out_grid.lon.attrs["units"] = "degrees_east"
            return bgrid.regrid(out_grid, **kwargs)
        if name == "resample":
            return bgrid.resample(2.0, **kwargs)
        return bgrid.reproject(0.02, **kwargs)

    @pytest.mark.parametrize("name", ["regrid", "resample", "reproject"])
    @pytest.mark.parametrize("inplace", [False, True])
    def test_the_result_is_on_lat_lon(self, name, inplace):
        # the data is written on EPSG:4326, so the grid's crs says so (#282)
        pytest.importorskip("xesmf")
        bgrid = self._utm_grid()
        if name == "resample":  # _call's 2 degrees is wider than this 10 km patch
            out = bgrid.resample(0.02, inplace=inplace)
        else:
            out = self._call(name, bgrid, inplace=inplace)
        assert (out is bgrid) == inplace
        assert out.crs.epsg == out.data.rio.crs.to_epsg() == 4326

    @pytest.mark.parametrize("name", ["clip", "regrid", "resample", "reproject"])
    def test_the_input_is_not_changed(self, name, latlon_grid):
        import xarray as xr

        if name != "clip":
            pytest.importorskip("xesmf")
        bgrid = self._utm_grid() if name == "reproject" else None
        bgrid = bgrid or geo.BaseGrid(latlon_grid, crs=4326)
        data, crs = bgrid.data, bgrid.crs
        before = data.copy(deep=True)

        out = self._call(name, bgrid)

        assert out is not bgrid
        assert bgrid.data is data and bgrid.crs is crs
        xr.testing.assert_identical(bgrid.data, before)  # values, attrs, coords
        assert bgrid.crs.epsg == (32612 if name == "reproject" else 4326)
        assert out.data is not data


class TestTickHelpers:
    """Smoke-exercise the cartopy lat/lon tick formatters on a headless axis."""

    @staticmethod
    def _geo_ax(extent):
        import matplotlib

        matplotlib.use("Agg")
        import cartopy.crs as ccrs
        import matplotlib.pyplot as plt

        ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})[1]
        # Give cartopy a concrete extent so tick computation is deterministic.
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        return ax

    def test_add_latlon_ticks(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        geo.add_latlon_ticks(ax, extent=[-113, -110, 39, 42])

    @pytest.mark.parametrize("dpi", [100, 300])
    def test_tick_count_ignores_dpi(self, dpi):
        ax = self._geo_ax([-113, -110, 39, 42])
        ax.figure.set_dpi(dpi)
        geo.add_latlon_ticks(ax, extent=[-113, -110, 39, 42])
        # Same as at the default 100 dpi
        ref = self._geo_ax([-113, -110, 39, 42])
        geo.add_latlon_ticks(ref, extent=[-113, -110, 39, 42])
        assert len(ax.get_xticks()) == len(ref.get_xticks())
        assert len(ax.get_yticks()) == len(ref.get_yticks())

    def test_label_size_and_rotation(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        geo.add_lat_ticks(ax, ylims=[39, 42], labelsize=7)
        geo.add_lon_ticks(ax, xlims=[-113, -110], rotation=45, labelsize=9)
        assert {t.get_fontsize() for t in ax.get_yticklabels()} == {7}
        xlabels = ax.get_xticklabels()
        assert {t.get_fontsize() for t in xlabels} == {9}
        assert {t.get_rotation() for t in xlabels} == {45}

    def test_add_lat_and_lon_ticks(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        geo.add_lat_ticks(ax, ylims=[39, 42])
        geo.add_lon_ticks(ax, xlims=[-113, -110])


class TestPlotting:
    @pytest.mark.parametrize("crs", [None, 4326, "EPSG:4326", 5070])
    def test_plot_grid_crs_inputs(self, latlon_grid, crs):
        ax = geo.plot_grid(latlon_grid, crs=crs)
        assert ax is not None

    def test_plot_grid_draws_on_the_axes_it_is_given(self, latlon_grid):
        import cartopy.crs as ccrs
        import matplotlib.pyplot as plt

        ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})[1]
        assert geo.plot_grid(latlon_grid, ax=ax) is ax

    def test_plot_grid_accepts_crs_wrapper(self, latlon_grid):
        assert geo.plot_grid(latlon_grid, crs=geo.CRS(5070)) is not None

    def test_plot_grid_extent_is_lonlat(self, latlon_grid):
        # extent is lon/lat even when the map is projected
        import cartopy.crs as ccrs

        extent = [-113, -110, 41, 43]
        ax = geo.plot_grid(latlon_grid, extent=extent, crs=ccrs.LambertConformal())
        x0, x1, y0, y1 = ax.get_extent(crs=ccrs.PlateCarree())
        # The projected view encloses the requested lon/lat box (not meters)
        assert -115 < x0 <= -113 and -110 <= x1 < -108
        assert 39 < y0 <= 41 and 43 <= y1 < 45


class TestAddLocatorMap:
    # The locator map is an inset of the main axes. Nothing here draws, so
    # cartopy downloads no Natural Earth file.

    MAIN_EXTENT = [-113, -110, 39, 42]

    @pytest.fixture
    def main_ax(self):
        # A main map at a known place in the figure, with no aspect adjustment,
        # so its position in the figure is the one given here
        import cartopy.crs as ccrs
        import matplotlib.pyplot as plt

        fig = plt.figure()
        ax = fig.add_axes((0.1, 0.2, 0.5, 0.4), projection=ccrs.PlateCarree())
        ax.set_aspect("auto")
        return ax

    @staticmethod
    def _bounds(inset):
        # Where the inset sits, in figure fractions
        return inset.get_axes_locator()(inset, None).bounds

    def test_is_an_inset_of_the_axes_it_is_given(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(main_ax, self.MAIN_EXTENT, ccrs.PlateCarree())
        assert inset in main_ax.child_axes
        assert inset.get_figure() is main_ax.get_figure()

    def test_defaults_are_the_western_us_in_the_upper_right(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(main_ax, self.MAIN_EXTENT, ccrs.PlateCarree())
        # bounds (0.7, 0.7, 0.29, 0.29) of an axes at (0.1, 0.2) of size (0.5, 0.4)
        np.testing.assert_allclose(
            self._bounds(inset), (0.45, 0.48, 0.145, 0.116), atol=1e-12
        )
        assert inset.get_zorder() == 8
        assert isinstance(inset.projection, ccrs.AlbersEqualArea)
        assert inset.projection.proj4_params["lon_0"] == -111
        x0, x1, y0, y1 = inset.get_extent(crs=ccrs.PlateCarree())
        # The Albers view encloses the lon/lat box (-125, -105, 30, 50), and not by much
        assert -129.5 < x0 <= -125 and -105 <= x1 < -103
        assert 29 < y0 <= 30 and 50 <= y1 < 51

    def test_bounds_are_fractions_of_the_main_axes(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(
            main_ax, self.MAIN_EXTENT, ccrs.PlateCarree(), bounds=(0.0, 0.5, 0.25, 0.4)
        )
        np.testing.assert_allclose(
            self._bounds(inset), (0.1, 0.4, 0.125, 0.16), atol=1e-12
        )
        # ... so moving the main axes moves the inset with it
        main_ax.set_position((0.3, 0.1, 0.4, 0.2))
        np.testing.assert_allclose(
            self._bounds(inset), (0.3, 0.2, 0.1, 0.08), atol=1e-12
        )

    def test_locator_extent_is_lonlat_in_any_projection(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(
            main_ax,
            self.MAIN_EXTENT,
            ccrs.PlateCarree(),
            locator_extent=[-117, -106, 35, 43],
            locator_crs=ccrs.PlateCarree(),
        )
        np.testing.assert_allclose(
            inset.get_extent(crs=ccrs.PlateCarree()), [-117, -106, 35, 43]
        )
        assert isinstance(inset.projection, ccrs.PlateCarree)

    def test_features_are_natural_earth_50m(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(main_ax, self.MAIN_EXTENT, ccrs.PlateCarree())
        # the last artist is the outline of the main map
        features = [(a._feature.name, a._feature.scale) for a in inset.collections[:3]]
        assert features == [
            ("ocean", "50m"),
            ("land", "50m"),
            ("admin_1_states_provinces_lakes", "50m"),
        ]

    def test_outlines_the_main_extent_in_the_color_given(self, main_ax):
        import cartopy.crs as ccrs

        main_crs = ccrs.LambertConformal()
        extent = [-1.0e5, 1.0e5, -2.0e5, 2.0e5]
        inset = geo.add_locator_map(
            main_ax, extent, main_crs, color="blue", linewidth=3
        )
        box_artist = inset.collections[-1]
        # An outline: blue edge, no fill
        np.testing.assert_allclose(box_artist.get_edgecolor(), [[0, 0, 1, 1]])
        face = np.asarray(box_artist.get_facecolor())
        assert face.size == 0 or np.all(face[:, 3] == 0)
        assert box_artist.get_linewidth() == [3]
        # The box is the main extent, in the main map's CRS
        feature = box_artist._feature
        assert feature.crs == main_crs
        assert next(iter(feature.geometries())).bounds == (-1.0e5, -2.0e5, 1.0e5, 2.0e5)

    def test_fill_fills_the_box_with_the_color(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(
            main_ax, self.MAIN_EXTENT, ccrs.PlateCarree(), color="blue", fill=True
        )
        box_artist = inset.collections[-1]
        np.testing.assert_allclose(box_artist.get_facecolor(), [[0, 0, 1, 1]])
        np.testing.assert_allclose(box_artist.get_edgecolor(), [[0, 0, 1, 1]])

    def test_box_is_not_filled_by_default(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(
            main_ax, self.MAIN_EXTENT, ccrs.PlateCarree(), color="blue"
        )
        face = np.asarray(inset.collections[-1].get_facecolor())
        assert face.size == 0 or np.all(face[:, 3] == 0)

    def test_scale_sets_the_scale_of_all_three_features(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(
            main_ax, self.MAIN_EXTENT, ccrs.PlateCarree(), scale="110m"
        )
        features = [(a._feature.name, a._feature.scale) for a in inset.collections[:3]]
        assert features == [
            ("ocean", "110m"),
            ("land", "110m"),
            ("admin_1_states_provinces_lakes", "110m"),
        ]

    def test_default_outline_is_red(self, main_ax):
        import cartopy.crs as ccrs

        inset = geo.add_locator_map(main_ax, self.MAIN_EXTENT, ccrs.PlateCarree())
        box_artist = inset.collections[-1]
        np.testing.assert_allclose(box_artist.get_edgecolor(), [[1, 0, 0, 1]])
        assert box_artist.get_linewidth() == [2]


class TestOneCellWide:
    """A grid one cell wide keeps the size of its cells (#244)."""

    @pytest.fixture
    def grid(self):
        lat = np.round(np.arange(40.05, 41, 0.1), 2)
        lon = np.round(np.arange(-112.45, -111.5, 0.1), 2)
        data = DataArray(
            np.ones((lat.size, lon.size)),
            coords={"lat": lat, "lon": lon},
            dims=("lat", "lon"),
        ).rio.set_spatial_dims(x_dim="lon", y_dim="lat")
        data.lat.attrs["units"] = "degrees_north"
        data.lon.attrs["units"] = "degrees_east"
        return geo.write_rio_crs(data, "EPSG:4326")

    @pytest.fixture
    def row(self, grid):
        shapely = pytest.importorskip("shapely")
        return geo.clip(grid, geom=shapely.box(-112.3, 40.5, -111.7, 40.6))

    def test_area_of_a_row_clipped_by_polygon(self, grid, row):
        assert dict(row.sizes) == {"lat": 1, "lon": 6}
        expected = geo.gridcell_area(grid).sel(lat=row.lat, lon=row.lon)
        np.testing.assert_allclose(geo.gridcell_area(row), expected)

    def test_resample_of_a_row_keeps_the_total(self, row):
        pytest.importorskip("xesmf")
        total = float((row * geo.gridcell_area(row)).sum())
        for resolution in (0.2, 0.05):
            out = geo.resample(row, resolution, regrid_method="conservative")
            out_total = float((out * geo.gridcell_area(out)).sum())
            assert out_total == pytest.approx(total, rel=1e-3)

    @pytest.mark.parametrize("method", ["bilinear", "patch"])
    @pytest.mark.parametrize(
        "box", [(-112.3, 40.5, -111.7, 40.6), (-112.2, 40.3, -112.1, 40.9)]
    )
    def test_interpolating_a_row_or_column_raises(self, grid, method, box):
        # ESMF failed with only "rc = 6" (#361)
        shapely = pytest.importorskip("shapely")
        pytest.importorskip("xesmf")
        line = geo.clip(grid, geom=shapely.box(*box))
        assert 1 in line.shape
        with pytest.raises(ValueError, match="at least two cells along each axis"):
            geo.resample(line, 0.05, regrid_method=method)

    def test_without_a_cell_size_raises(self):
        with pytest.raises(ValueError, match="one cell wide along 'lat'"):
            geo.gridcell_area_from_latlon([40.65], [-111.95, -111.85])


class TestGridNames:
    """Grids on other names than lat/lon give the same results, on their own names (#285)."""

    NAMES = [("x", "y"), ("longitude", "latitude")]

    @staticmethod
    def _flux(x="lon", y="lat"):
        """A random flux on 0.1 degree cells, its longitude named x and latitude y."""
        lat = np.round(np.arange(40.05, 41, 0.1), 2)
        lon = np.round(np.arange(-112.45, -111.5, 0.1), 2)
        rng = np.random.default_rng(0)
        data = DataArray(
            rng.random((lat.size, lon.size)),
            coords={y: lat, x: lon},
            dims=(y, x),
            name="flux",
        )
        return geo.write_rio_crs(data, 4326)

    @staticmethod
    def _assert_same(out, ref, x, y):
        """``out`` is ``ref`` with lon/lat renamed to x/y, values and all."""
        assert out.dims == tuple({"lat": y, "lon": x}[d] for d in ref.dims)
        np.testing.assert_array_equal(out.values, ref.values)
        np.testing.assert_array_equal(out[x].values, ref.lon.values)
        np.testing.assert_array_equal(out[y].values, ref.lat.values)

    def test_write_rio_crs_finds_lat_lon_by_name(self):
        flux = self._flux()
        assert (flux.rio.x_dim, flux.rio.y_dim) == ("lon", "lat")

    @pytest.mark.parametrize("x, y", NAMES)
    def test_gridcell_area(self, x, y):
        ref = geo.gridcell_area(self._flux())
        self._assert_same(geo.gridcell_area(self._flux(x, y)), ref, x, y)

    def test_gridcell_area_of_a_north_up_geotiff(self):
        # rioxarray opens an EPSG:4326 GeoTIFF on y/x, latitude descending
        tif = self._flux("x", "y").isel(y=slice(None, None, -1))
        ref = self._flux().isel(lat=slice(None, None, -1))
        self._assert_same(geo.gridcell_area(tif), geo.gridcell_area(ref), "x", "y")

    @pytest.mark.parametrize("method", ["bilinear", "conservative"])
    @pytest.mark.parametrize("x, y", NAMES)
    def test_resample(self, x, y, method):
        pytest.importorskip("xesmf")
        ref = geo.resample(self._flux(), 0.05, regrid_method=method)
        out = geo.resample(self._flux(x, y), 0.05, regrid_method=method)
        self._assert_same(out, ref, x, y)
        assert (out.rio.x_dim, out.rio.y_dim) == (x, y)
        assert out.rio.transform() == ref.rio.transform()

    @pytest.mark.parametrize("x, y", NAMES)
    def test_regrid_takes_the_output_grids_names(self, x, y):
        pytest.importorskip("xesmf")
        grid = (-112.5, -111.5, 0.05, 40.0, 41.0, 0.05)
        ref = geo.regrid(
            self._flux(), geo.generate_regular_grid(*grid), method="conservative"
        )
        out = geo.regrid(
            self._flux(x, y),
            geo.generate_regular_grid(*grid, x_label=x, y_label=y),
            method="conservative",
        )
        self._assert_same(out, ref, x, y)

    def test_resample_of_a_row_one_cell_wide(self):
        pytest.importorskip("xesmf")
        shapely = pytest.importorskip("shapely")
        box = shapely.box(-112.3, 40.5, -111.7, 40.6)
        ref = geo.clip(self._flux(), geom=box)
        row = geo.clip(self._flux("x", "y"), geom=box)
        out = geo.resample(row, 0.05, regrid_method="conservative")
        self._assert_same(
            out, geo.resample(ref, 0.05, regrid_method="conservative"), "x", "y"
        )

    @pytest.mark.parametrize("x, y", NAMES)
    def test_plot_grid(self, x, y):
        assert geo.plot_grid(self._flux(x, y)) is not None

    def test_regrid_of_a_projected_grid_without_lon_lat_raises(self):
        pytest.importorskip("xesmf")
        x = 4.1e5 + 1000.0 * np.arange(3)
        y = 4.51e6 + 1000.0 * np.arange(3)
        utm = geo.write_rio_crs(
            DataArray(np.ones((3, 3)), coords={"y": y, "x": x}, dims=("y", "x")),
            32612,
        )
        with pytest.raises(ValueError, match="2-D lon and lat"):
            geo.regrid(utm, geo.generate_regular_grid(-112, -111, 0.1, 40, 41, 0.1))

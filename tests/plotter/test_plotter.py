"""
Tests for lair.plotter.

Plotting functions run on a headless (Agg) backend against synthetic data;
tests check what is drawn (line data, fill bounds, labels, legend entries,
arrow components). NCL_cmap runs with pandas.read_csv stubbed to a local
table, so no network is needed.
"""

import matplotlib

matplotlib.use("Agg")  # headless backend; no display required

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

plotter = pytest.importorskip("lair.plotter")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestColormapsAndFormatters:
    def test_log10formatter(self):
        assert plotter.log10formatter(2, None) == r"$10^{2}$"
        assert plotter.log10formatter(2.5, None, deci=1) == r"$10^{2.5}$"

    def test_truncate_colormap_from_name(self):
        cmap = plotter.truncate_colormap("viridis", 0.2, 0.8)
        assert isinstance(cmap, matplotlib.colors.LinearSegmentedColormap)

    def test_truncate_colormap_from_object(self):
        base = plt.get_cmap("plasma")
        cmap = plotter.truncate_colormap(base, 0.1, 0.9)
        assert isinstance(cmap, matplotlib.colors.LinearSegmentedColormap)

    def test_truncate_colormap_spans_the_requested_range(self):
        base = plt.get_cmap("viridis")
        cmap = plotter.truncate_colormap(base, 0.2, 0.8, n=61)
        np.testing.assert_allclose(cmap(0.0), base(0.2), atol=1e-6)
        np.testing.assert_allclose(cmap(1.0), base(0.8), atol=1e-6)
        assert cmap.name == "trunc(viridis,0.20,0.80)"

    def test_ncl_cmap_reads_table_from_ncl_site(self, monkeypatch):
        import io

        # NCL .rgb tables: an ncolors line, a '# r g b' header, then 0-255 rows
        table = "ncolors= 3\n# r g b\n255 0 0\n0 255 0\n0 0 255\n"
        read_csv = pd.read_csv
        urls = []

        def fake_read_csv(path, **kwargs):
            urls.append(path)
            return read_csv(io.StringIO(table), **kwargs)

        monkeypatch.setattr(pd, "read_csv", fake_read_csv)
        cmap = plotter.NCL_cmap("BlueRed")
        assert urls == [
            "https://www.ncl.ucar.edu/Document/Graphics/ColorTables/Files/BlueRed.rgb"
        ]
        assert cmap.name == "BlueRed"
        assert cmap.N == 100
        np.testing.assert_allclose(cmap(0.0), (1, 0, 0, 1))
        np.testing.assert_allclose(cmap(0.5), (0, 1, 0, 1), atol=0.02)
        np.testing.assert_allclose(cmap(1.0), (0, 0, 1, 1))

    def test_terrain_cmap(self):
        assert isinstance(
            plotter.terrain_cmap(), matplotlib.colors.LinearSegmentedColormap
        )


class TestPolarHelpers:
    def test_create_polar_ax(self):
        ax = plotter.create_polar_ax()
        assert ax.name == "polar"

    @pytest.mark.parametrize("angle, ha", [(45.0, "left"), (270.0, "right")])
    def test_format_radial_axis(self, angle, ha):
        ax = plotter.create_polar_ax()
        ax.set_ylim(0, 8)
        plotter.format_radial_axis(ax, "WS [m/s]", angle)
        assert ax.get_rlabel_position() == pytest.approx(angle)
        (label,) = [t for t in ax.texts if t.get_text() == "WS [m/s]"]
        theta, r = label.get_position()
        assert theta == pytest.approx(np.deg2rad(angle))
        assert r == pytest.approx(max(ax.get_yticks()))
        assert label.get_ha() == ha

    def test_format_radial_axis_keeps_default_angle(self):
        ax = plotter.create_polar_ax()
        before = ax.get_rlabel_position()
        plotter.format_radial_axis(ax, "WS", None)
        assert ax.get_rlabel_position() == pytest.approx(before)


class TestDiurnalPlotValues:
    """diurnalPlot draws the hourly statistics of the data it is given."""

    @staticmethod
    def _two_days():
        # Day 1 = hour of day, day 2 = hour + 2 -> mean = median = hour + 1,
        # std (ddof=1) = sqrt(2) at every hour
        idx = pd.date_range("2024-01-01", periods=48, freq="h")
        return pd.DataFrame({"CH4": idx.hour + 2.0 * (idx.day - 1)}, index=idx)

    @staticmethod
    def _lines(ax):
        return {line.get_color(): line for line in ax.get_lines()}

    def test_mean_median_and_std_band(self):
        ax = plotter.diurnalPlot(self._two_days(), "CH4", units="ppm", tz="MST")
        lines = self._lines(ax)
        hours = np.arange(24)
        np.testing.assert_allclose(lines["black"].get_ydata(), hours + 1)  # mean
        np.testing.assert_allclose(lines["blue"].get_ydata(), hours + 1)  # median
        # x is the time of day (on a dummy date)
        x = pd.DatetimeIndex(lines["black"].get_xdata())
        assert list(x.hour) == list(hours)

        (band,) = ax.collections
        y = band.get_paths()[0].vertices[:, 1]
        assert y.min() == pytest.approx(1 - np.sqrt(2))
        assert y.max() == pytest.approx(24 + np.sqrt(2))

        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ["median", r"mean $\pm$1$\sigma$"]
        assert ax.get_ylabel() == "CH4 [ppm]"
        assert ax.get_xlabel() == "Time [MST]"

    @pytest.mark.parametrize(
        ("index_tz", "label"),
        [
            (None, "Time [UTC]"),  # a naive index is UTC
            ("UTC", "Time [UTC]"),
            ("America/Denver", "Time [America/Denver]"),
        ],
    )
    def test_the_label_names_the_zone_of_the_index(self, index_tz, label):
        df = self._two_days()
        df.index = df.index.tz_localize("UTC").tz_convert(index_tz)
        assert plotter.diurnalPlot(df, "CH4").get_xlabel() == label

    def test_count_is_plotted_when_asked_for(self):
        ax = plotter.diurnalPlot(
            self._two_days(), "CH4", stats=["count"], colors={"count": "red"}
        )
        (line,) = ax.get_lines()
        np.testing.assert_array_equal(line.get_ydata(), np.full(24, 2))
        assert ax.get_ylabel() == "CH4"  # no units given

    def test_min_count_blanks_sparse_hours(self):
        df = self._two_days()
        df = df[~((df.index.hour == 5) & (df.index.day == 2))]  # hour 5: 1 value
        ax = plotter.diurnalPlot(df, "CH4", stats=["mean"], min_count=2)
        y = ax.get_lines()[0].get_ydata()
        assert np.isnan(y[5])
        assert np.isfinite(np.delete(y, 5)).all()


class TestPlots:
    def test_diurnal_plot(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2, 0.3, 240)},
            index=pd.date_range("2024-01-01", periods=240, freq="h"),
        )
        # The default freq must parse (uppercase '1H' does not)
        ax = plotter.diurnalPlot(df, "CH4")
        assert ax.has_data()

    def test_diurnal_plot_does_not_mutate_stats(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2, 0.3, 48)},
            index=pd.date_range("2024-01-01", periods=48, freq="h"),
        )
        stats = ["mean"]
        plotter.diurnalPlot(df, "CH4", stats=stats)
        assert stats == ["mean"]
        # Repeated default calls must not start plotting 'count'
        plotter.diurnalPlot(df, "CH4")
        ax = plotter.diurnalPlot(df, "CH4")
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "count" not in labels

    def test_diurnal_plot_accepts_str_stats_and_color(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2, 0.3, 48)},
            index=pd.date_range("2024-01-01", periods=48, freq="h"),
        )
        ax = plotter.diurnalPlot(df, "CH4", stats="median", colors="red")
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ["median"]

    def test_seasonal_plot(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2, 0.2, 36)},
            index=pd.date_range("2022-01-31", periods=36, freq="ME"),
        )
        ax = plotter.seasonalPlot(df, "CH4")
        assert ax is not None

    def test_seasonal_plot_label_has_the_units_it_is_given_and_no_default(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2000, 20, 36)},
            index=pd.date_range("2022-01-31", periods=36, freq="ME"),
        )
        assert plotter.seasonalPlot(df, "CH4").get_ylabel() == "CH4"
        assert plotter.seasonalPlot(df, "CH4", "ppb").get_ylabel() == "CH4 [ppb]"

    def test_seasonal_plot_djf_at_january_year(self):
        # Constant within each DJF so the line value identifies the season-year
        idx = pd.date_range("2023-01-31", "2024-12-31", freq="ME")
        djf_year = idx.year + (idx.month == 12)
        df = pd.DataFrame({"CH4": djf_year.astype(float)}, index=idx)
        ax = plotter.seasonalPlot(df, "CH4")
        lines = {line.get_label(): line for line in ax.get_lines()}
        x, y = lines["DJF"].get_data()
        assert list(x) == [2023, 2024, 2025]
        assert list(y) == [2023.0, 2024.0, 2025.0]

    def test_polar_plot(self, rng):
        df = pd.DataFrame(
            {
                "ws": rng.uniform(0, 10, 500),
                "wd": rng.uniform(0, 360, 500),
                "CH4": rng.normal(2, 0.3, 500),
            }
        )
        ax = plotter.polarPlot(df, "CH4")
        assert ax.name == "polar"
        assert ax.colorbar.ax.get_ylabel() == "Mean CH4"  # no default units
        ax = plotter.polarPlot(df, "CH4", units="ppb")
        assert ax.colorbar.ax.get_ylabel() == "Mean CH4 [ppb]"

    @pytest.mark.parametrize("min_bin", [1, 3])
    def test_polar_plot_min_bin_is_inclusive(self, rng, monkeypatch, min_bin):
        # min_bin is the minimum count a bin needs to be plotted: bins with
        # exactly min_bin observations are kept.
        import lair.air

        df = pd.DataFrame(
            {
                "ws": rng.uniform(0, 10, 500),
                "wd": rng.uniform(0, 360, 500),
                "CH4": rng.normal(2, 0.3, 500),
            }
        )
        captured = {}
        circularize = lair.air.circularize_radial_data

        def spy(agg):
            captured["agg"] = agg
            return circularize(agg)

        monkeypatch.setattr(lair.air, "circularize_radial_data", spy)
        plotter.polarPlot(df, "CH4", min_bin=min_bin)

        counts = (
            lair.air.bin_polar(df, xbins=30)
            .groupby(["radian_bin", "x_bin"], observed=True)["CH4"]
            .count()
        )
        assert (counts == min_bin).any()  # the boundary case is exercised
        n_plotted = int(captured["agg"].notna().to_numpy().sum())
        assert n_plotted == int((counts >= min_bin).sum())

    def test_polar_freq(self, rng):
        df = pd.DataFrame(
            {"ws": rng.uniform(0, 10, 500), "wd": rng.uniform(0, 360, 500)}
        )
        ax = plotter.polarFreq(df)
        assert ax.name == "polar"

    @pytest.mark.parametrize("plot", ["polarPlot", "polarFreq"])
    def test_polar_plots_draw_on_the_given_ax(self, rng, plot):
        df = pd.DataFrame(
            {
                "ws": rng.uniform(0, 10, 500),
                "wd": rng.uniform(0, 360, 500),
                "CH4": rng.normal(2, 0.3, 500),
            }
        )
        fig, given = plt.subplots(subplot_kw={"projection": "polar"})
        plt.figure()  # the given axis is not on the current figure
        args = (df, "CH4") if plot == "polarPlot" else (df,)
        ax = getattr(plotter, plot)(*args, ax=given)
        assert ax is given and ax.has_data()
        assert ax.get_theta_offset() == pytest.approx(np.pi / 2)  # North up
        assert ax.get_theta_direction() == -1  # clockwise
        assert len(fig.axes) == 2  # its colorbar is on its own figure

    @staticmethod
    def _spy_grid(monkeypatch):
        """Capture the (direction, speed) grid each polar plot contours."""
        import lair.air

        captured = {}
        circularize = lair.air.circularize_radial_data

        def spy(agg):
            captured["agg"] = agg
            return circularize(agg)

        monkeypatch.setattr(lair.air, "circularize_radial_data", spy)
        return captured

    @staticmethod
    def _spy_contourf(monkeypatch):
        """Capture the (theta, r, c) arrays each polar plot passes to contourf."""
        from matplotlib.projections.polar import PolarAxes

        captured = {}
        contourf = PolarAxes.contourf

        def spy(self, theta, r, c, *args, **kwargs):
            captured.update(theta=theta, r=r, c=c)
            return contourf(self, theta, r, c, *args, **kwargs)

        monkeypatch.setattr(PolarAxes, "contourf", spy)
        return captured

    #: The 16 direction sectors (N, NNE, ..., NNW) in radians
    _sectors = np.deg2rad(np.arange(16) * 22.5)

    # Speed edges 0-1-2-3-4: the (1, 2] bin is empty. Directions only N and E.
    _sparse = {
        "ws": [0.5, 0.0, 0.5, 2.5, 2.5, 4.0],
        "wd": [90.0, 90.0, 0.0, 0.0, 90.0, 0.0],
        "CH4": [2.0, 6.0, 1.0, 3.0, 4.0, 5.0],
    }

    @pytest.mark.filterwarnings("error::FutureWarning")
    def test_polar_plot_grid_keeps_empty_speed_bins(self, monkeypatch):
        # pandas 3 defaults to groupby(observed=True), which dropped the empty
        # speed bin from the grid; the plotted grid must not depend on pandas
        captured = self._spy_grid(monkeypatch)
        df = pd.DataFrame(self._sparse)
        before = df.copy()
        plotter.polarPlot(df, "CH4", xbins=[0, 1, 2, 3, 4])
        pd.testing.assert_frame_equal(df, before)  # caller's frame untouched
        agg = captured["agg"]
        np.testing.assert_allclose(agg.index.to_numpy(dtype=float), self._sectors)
        assert agg.columns.tolist() == [1, 2, 3, 4]
        expected = np.full((16, 4), np.nan)
        expected[0] = [1.0, np.nan, 3.0, 5.0]  # N
        expected[4] = [4.0, np.nan, 4.0, np.nan]  # E
        np.testing.assert_array_equal(agg.to_numpy(dtype=float), expected)

    @pytest.mark.filterwarnings("error::FutureWarning")
    def test_polar_freq_grid_keeps_empty_speed_bins(self, monkeypatch):
        captured = self._spy_grid(monkeypatch)
        df = pd.DataFrame(self._sparse)
        before = df.copy()
        plotter.polarFreq(df, xbins=[0, 1, 2, 3, 4])
        pd.testing.assert_frame_equal(df, before)  # no 'count' etc. added
        agg = captured["agg"]
        np.testing.assert_allclose(agg.index.to_numpy(dtype=float), self._sectors)
        assert agg.columns.tolist() == [1, 2, 3, 4]
        expected = np.zeros((16, 4))
        expected[0] = [1, 0, 1, 1]  # N
        expected[4] = [2, 0, 1, 0]  # E
        # The grid is in percent of the 6 samples by the time it is circularized
        np.testing.assert_allclose(agg.to_numpy(dtype=float), expected / 6 * 100)

    @pytest.mark.parametrize("plot", ["polarPlot", "polarFreq"])
    def test_polar_grid_wraps_at_north_with_empty_sectors(self, monkeypatch, plot):
        # Data only at N and E: the 14 empty sectors must stay in the grid, or
        # the wrap-around row lands at 180 deg instead of closing at 360 (#58)
        captured = self._spy_contourf(monkeypatch)
        df = pd.DataFrame(self._sparse)
        if plot == "polarPlot":
            plotter.polarPlot(df, "CH4", xbins=[0, 1, 2, 3, 4])
        else:
            plotter.polarFreq(df, xbins=[0, 1, 2, 3, 4])
        theta, c = captured["theta"], captured["c"]
        assert theta.shape == (17, 4)  # 16 sectors + the closing row
        np.testing.assert_allclose(theta[:, 0], np.append(self._sectors, 2 * np.pi))
        np.testing.assert_array_equal(c[-1], c[0])  # closes back onto N
        assert np.isfinite(c[[0, 4]]).any(axis=1).all()  # N and E have data
        assert np.isnan(np.delete(c[:-1], [0, 4], axis=0)).all()  # others empty

    def test_polar_freq_percent_of_all_samples(self, monkeypatch):
        # The closing row repeats N; the percentages must count N once, so the
        # 16 sectors add up to 100 (#178). Here 3 of the 6 samples are from N.
        captured = self._spy_contourf(monkeypatch)
        plotter.polarFreq(pd.DataFrame(self._sparse), xbins=[0, 1, 2, 3, 4])
        c = captured["c"]
        assert np.nansum(c[:-1]) == pytest.approx(100.0)
        np.testing.assert_allclose(c[0], [100 / 6, np.nan, 100 / 6, 100 / 6])  # N
        np.testing.assert_allclose(c[4], [200 / 6, np.nan, 100 / 6, np.nan])  # E

    def test_windvector_plot(self, rng):
        df = pd.DataFrame(
            {"wd": rng.uniform(0, 360, 24), "ws": rng.uniform(0, 10, 24)},
            index=pd.date_range("2024-01-01", periods=24, freq="h"),
        )
        ax = plotter.windvectorPlot(df)
        assert ax.has_data()

    def test_windvector_components(self):
        # From the north at 4 m/s blows toward -v; from the west at 2 m/s
        # toward +u. Arrows sit at (time, speed).
        idx = pd.date_range("2024-01-01", periods=2, freq="h")
        df = pd.DataFrame({"wd": [0.0, 270.0], "ws": [4.0, 2.0]}, index=idx)
        (q,) = plotter.windvectorPlot(df).collections
        np.testing.assert_allclose(q.U, [0.0, 2.0], atol=1e-12)
        np.testing.assert_allclose(q.V, [-4.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(q.Y, [4.0, 2.0])

    def test_windvector_unit_length(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="h")
        df = pd.DataFrame({"wd": [0.0, 135.0, 270.0], "ws": [4.0, 7.0, 2.0]}, index=idx)
        (q,) = plotter.windvectorPlot(df, unit_length=True).collections
        np.testing.assert_allclose(np.hypot(q.U, q.V), 1.0)
        np.testing.assert_allclose(q.V[0], -1.0, atol=1e-12)  # direction kept


class TestTickHelpers:
    """Smoke-exercise the cartopy lat/lon tick formatters on a headless axis."""

    @staticmethod
    def _geo_ax(extent):
        import matplotlib

        matplotlib.use("Agg")
        ccrs = pytest.importorskip("cartopy.crs")
        import matplotlib.pyplot as plt

        ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})[1]
        # Give cartopy a concrete extent so tick computation is deterministic.
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        return ax

    def test_add_latlon_ticks(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        plotter.add_latlon_ticks(ax, extent=[-113, -110, 39, 42])

    @pytest.mark.parametrize("dpi", [100, 300])
    def test_tick_count_ignores_dpi(self, dpi):
        ax = self._geo_ax([-113, -110, 39, 42])
        ax.figure.set_dpi(dpi)
        plotter.add_latlon_ticks(ax, extent=[-113, -110, 39, 42])
        # Same as at the default 100 dpi
        ref = self._geo_ax([-113, -110, 39, 42])
        plotter.add_latlon_ticks(ref, extent=[-113, -110, 39, 42])
        assert len(ax.get_xticks()) == len(ref.get_xticks())
        assert len(ax.get_yticks()) == len(ref.get_yticks())

    def test_label_size_and_rotation(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        plotter.add_lat_ticks(ax, ylims=[39, 42], labelsize=7)
        plotter.add_lon_ticks(ax, xlims=[-113, -110], rotation=45, labelsize=9)
        assert {t.get_fontsize() for t in ax.get_yticklabels()} == {7}
        xlabels = ax.get_xticklabels()
        assert {t.get_fontsize() for t in xlabels} == {9}
        assert {t.get_rotation() for t in xlabels} == {45}

    def test_add_lat_and_lon_ticks(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        plotter.add_lat_ticks(ax, ylims=[39, 42])
        plotter.add_lon_ticks(ax, xlims=[-113, -110])


class TestAddLocatorMap:
    # The locator map is an inset of the main axes. Nothing here draws, so
    # cartopy downloads no Natural Earth file.

    MAIN_EXTENT = [-113, -110, 39, 42]

    @pytest.fixture
    def main_ax(self):
        # A main map at a known place in the figure, with no aspect adjustment,
        # so its position in the figure is the one given here
        ccrs = pytest.importorskip("cartopy.crs")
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
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(main_ax, self.MAIN_EXTENT, ccrs.PlateCarree())
        assert inset in main_ax.child_axes
        assert inset.get_figure() is main_ax.get_figure()

    def test_defaults_are_the_area_around_the_main_extent_in_the_upper_right(
        self, main_ax
    ):
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(main_ax, self.MAIN_EXTENT, ccrs.PlateCarree())
        # bounds (0.7, 0.7, 0.29, 0.29) of an axes at (0.1, 0.2) of size (0.5, 0.4)
        np.testing.assert_allclose(
            self._bounds(inset), (0.45, 0.48, 0.145, 0.116), atol=1e-12
        )
        assert inset.get_zorder() == 8
        assert isinstance(inset.projection, ccrs.AlbersEqualArea)
        # Centered on the main extent (-111.5, 40.5), five times its size
        assert inset.projection.proj4_params["lon_0"] == -111.5
        x0, x1, y0, y1 = inset.get_extent(crs=ccrs.PlateCarree())
        # The Albers view is about the lon/lat box (-119, -104, 33, 48)
        assert -122 < x0 <= -119 and -104 <= x1 < -101
        assert 32 < y0 <= 33.001 and 47.5 <= y1 < 49

    def test_the_default_extent_is_in_degrees_whatever_the_main_crs(self, main_ax):
        ccrs = pytest.importorskip("cartopy.crs")

        # The main extent in meters of an Albers map, around (-111.5, 40.5)
        crs = ccrs.AlbersEqualArea(central_longitude=-111.5, central_latitude=40.5)
        inset = plotter.add_locator_map(
            main_ax, [-150_000, 150_000, -100_000, 100_000], crs
        )
        assert inset.projection.proj4_params["lon_0"] == pytest.approx(-111.5)
        x0, x1, y0, y1 = inset.get_extent(crs=ccrs.PlateCarree())
        assert -122 < x0 < -118 and -105 < x1 < -101
        assert 35 < y0 < 37 and 44 < y1 < 46

    def test_the_default_extent_stops_at_the_edge_of_the_globe(self, main_ax):
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(
            main_ax,
            [-170, -10, -60, 60],
            ccrs.PlateCarree(),
            locator_crs=ccrs.PlateCarree(),
        )
        np.testing.assert_allclose(
            inset.get_extent(crs=ccrs.PlateCarree()), (-180, 180, -90, 90)
        )

    def test_bounds_are_fractions_of_the_main_axes(self, main_ax):
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(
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
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(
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
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(main_ax, self.MAIN_EXTENT, ccrs.PlateCarree())
        # the last artist is the outline of the main map
        features = [(a._feature.name, a._feature.scale) for a in inset.collections[:3]]
        assert features == [
            ("ocean", "50m"),
            ("land", "50m"),
            ("admin_1_states_provinces_lakes", "50m"),
        ]

    def test_outlines_the_main_extent_in_the_color_given(self, main_ax):
        ccrs = pytest.importorskip("cartopy.crs")

        main_crs = ccrs.LambertConformal()
        extent = [-1.0e5, 1.0e5, -2.0e5, 2.0e5]
        inset = plotter.add_locator_map(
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
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(
            main_ax, self.MAIN_EXTENT, ccrs.PlateCarree(), color="blue", fill=True
        )
        box_artist = inset.collections[-1]
        np.testing.assert_allclose(box_artist.get_facecolor(), [[0, 0, 1, 1]])
        np.testing.assert_allclose(box_artist.get_edgecolor(), [[0, 0, 1, 1]])

    def test_box_is_not_filled_by_default(self, main_ax):
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(
            main_ax, self.MAIN_EXTENT, ccrs.PlateCarree(), color="blue"
        )
        face = np.asarray(inset.collections[-1].get_facecolor())
        assert face.size == 0 or np.all(face[:, 3] == 0)

    def test_scale_sets_the_scale_of_all_three_features(self, main_ax):
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(
            main_ax, self.MAIN_EXTENT, ccrs.PlateCarree(), scale="110m"
        )
        features = [(a._feature.name, a._feature.scale) for a in inset.collections[:3]]
        assert features == [
            ("ocean", "110m"),
            ("land", "110m"),
            ("admin_1_states_provinces_lakes", "110m"),
        ]

    def test_default_outline_is_red(self, main_ax):
        ccrs = pytest.importorskip("cartopy.crs")

        inset = plotter.add_locator_map(main_ax, self.MAIN_EXTENT, ccrs.PlateCarree())
        box_artist = inset.collections[-1]
        np.testing.assert_allclose(box_artist.get_edgecolor(), [[1, 0, 0, 1]])
        assert box_artist.get_linewidth() == [2]

"""
Tests for the polar and wind plots in lair.air.

They run on a headless (Agg) backend against synthetic data and check what is
drawn: the contoured grid, labels and arrow components.
"""

import matplotlib

matplotlib.use("Agg")  # headless backend; no display required

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lair import air


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestPolarHelpers:
    def test_create_polar_ax(self):
        ax = air.create_polar_ax()
        assert ax.name == "polar"

    @pytest.mark.parametrize("angle, ha", [(45.0, "left"), (270.0, "right")])
    def test_format_radial_axis(self, angle, ha):
        ax = air.create_polar_ax()
        ax.set_ylim(0, 8)
        air.format_radial_axis(ax, "WS [m/s]", angle)
        assert ax.get_rlabel_position() == pytest.approx(angle)
        (label,) = [t for t in ax.texts if t.get_text() == "WS [m/s]"]
        theta, r = label.get_position()
        assert theta == pytest.approx(np.deg2rad(angle))
        assert r == pytest.approx(max(ax.get_yticks()))
        assert label.get_ha() == ha

    def test_format_radial_axis_keeps_default_angle(self):
        ax = air.create_polar_ax()
        before = ax.get_rlabel_position()
        air.format_radial_axis(ax, "WS", None)
        assert ax.get_rlabel_position() == pytest.approx(before)


class TestPlots:
    def test_polar_plot(self, rng):
        df = pd.DataFrame(
            {
                "ws": rng.uniform(0, 10, 500),
                "wd": rng.uniform(0, 360, 500),
                "CH4": rng.normal(2, 0.3, 500),
            }
        )
        ax = air.polarPlot(df, "CH4")
        assert ax.name == "polar"
        assert ax.colorbar.ax.get_ylabel() == "Mean CH4"  # no default units
        ax = air.polarPlot(df, "CH4", units="ppb")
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
        air.polarPlot(df, "CH4", min_bin=min_bin)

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
        ax = air.polarFreq(df)
        assert ax.name == "polar"

    @pytest.mark.parametrize("plot", ["polarPlot", "polarFreq"])
    def test_polar_plots_keep_their_colorbar_on_the_axes(self, rng, plot):
        df = pd.DataFrame(
            {
                "ws": rng.uniform(0, 10, 500),
                "wd": rng.uniform(0, 360, 500),
                "CH4": rng.normal(2, 0.3, 500),
            }
        )
        args = (df, "CH4") if plot == "polarPlot" else (df,)
        ax = getattr(air, plot)(*args, xbins=[0, 2, 4, 6, 8, 10])
        assert ax.colorbar.ax in ax.get_figure().axes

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
        ax = getattr(air, plot)(*args, ax=given)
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
        air.polarPlot(df, "CH4", xbins=[0, 1, 2, 3, 4])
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
        air.polarFreq(df, xbins=[0, 1, 2, 3, 4])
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
            air.polarPlot(df, "CH4", xbins=[0, 1, 2, 3, 4])
        else:
            air.polarFreq(df, xbins=[0, 1, 2, 3, 4])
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
        air.polarFreq(pd.DataFrame(self._sparse), xbins=[0, 1, 2, 3, 4])
        c = captured["c"]
        assert np.nansum(c[:-1]) == pytest.approx(100.0)
        np.testing.assert_allclose(c[0], [100 / 6, np.nan, 100 / 6, 100 / 6])  # N
        np.testing.assert_allclose(c[4], [200 / 6, np.nan, 100 / 6, np.nan])  # E

    def test_windvector_plot(self, rng):
        df = pd.DataFrame(
            {"wd": rng.uniform(0, 360, 24), "ws": rng.uniform(0, 10, 24)},
            index=pd.date_range("2024-01-01", periods=24, freq="h"),
        )
        ax = air.windvectorPlot(df)
        assert ax.has_data()

    def test_windvector_components(self):
        # From the north at 4 m/s blows toward -v; from the west at 2 m/s
        # toward +u. Arrows sit at (time, speed).
        idx = pd.date_range("2024-01-01", periods=2, freq="h")
        df = pd.DataFrame({"wd": [0.0, 270.0], "ws": [4.0, 2.0]}, index=idx)
        (q,) = air.windvectorPlot(df).collections
        np.testing.assert_allclose(q.U, [0.0, 2.0], atol=1e-12)
        np.testing.assert_allclose(q.V, [-4.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(q.Y, [4.0, 2.0])

    def test_windvector_unit_length(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="h")
        df = pd.DataFrame({"wd": [0.0, 135.0, 270.0], "ws": [4.0, 7.0, 2.0]}, index=idx)
        (q,) = air.windvectorPlot(df, unit_length=True).collections
        np.testing.assert_allclose(np.hypot(q.U, q.V), 1.0)
        np.testing.assert_allclose(q.V[0], -1.0, atol=1e-12)  # direction kept

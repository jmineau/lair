"""
Tests for the plots in lair.clock (diurnalPlot, seasonalPlot).

They run on a headless (Agg) backend against synthetic data and check what is
drawn: line data, fill bounds, labels and legend entries.
"""

import matplotlib

matplotlib.use("Agg")  # headless backend; no display required

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lair import clock


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def rng():
    return np.random.default_rng(0)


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
        ax = clock.diurnalPlot(self._two_days(), "CH4", units="ppm", tz="MST")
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
        assert clock.diurnalPlot(df, "CH4").get_xlabel() == label

    def test_count_is_plotted_when_asked_for(self):
        ax = clock.diurnalPlot(
            self._two_days(), "CH4", stats=["count"], colors={"count": "red"}
        )
        (line,) = ax.get_lines()
        np.testing.assert_array_equal(line.get_ydata(), np.full(24, 2))
        assert ax.get_ylabel() == "CH4"  # no units given

    def test_min_count_blanks_sparse_hours(self):
        df = self._two_days()
        df = df[~((df.index.hour == 5) & (df.index.day == 2))]  # hour 5: 1 value
        ax = clock.diurnalPlot(df, "CH4", stats=["mean"], min_count=2)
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
        ax = clock.diurnalPlot(df, "CH4")
        assert ax.has_data()

    def test_diurnal_plot_does_not_mutate_stats(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2, 0.3, 48)},
            index=pd.date_range("2024-01-01", periods=48, freq="h"),
        )
        stats = ["mean"]
        clock.diurnalPlot(df, "CH4", stats=stats)
        assert stats == ["mean"]
        # Repeated default calls must not start plotting 'count'
        clock.diurnalPlot(df, "CH4")
        ax = clock.diurnalPlot(df, "CH4")
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "count" not in labels

    def test_diurnal_plot_accepts_str_stats_and_color(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2, 0.3, 48)},
            index=pd.date_range("2024-01-01", periods=48, freq="h"),
        )
        ax = clock.diurnalPlot(df, "CH4", stats="median", colors="red")
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels == ["median"]

    def test_seasonal_plot(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2, 0.2, 36)},
            index=pd.date_range("2022-01-31", periods=36, freq="ME"),
        )
        ax = clock.seasonalPlot(df, "CH4")
        assert ax is not None

    def test_seasonal_plot_ticks_whole_season_years(self, rng):
        # Three years of daily data used to give ticks at 2020.5, 2021.0, ... (#485)
        index = pd.date_range("2021-01-01", "2023-12-31", freq="D")
        df = pd.DataFrame({"CH4": rng.normal(2, 0.2, len(index))}, index=index)
        ax = clock.seasonalPlot(df, "CH4")
        ax.get_figure().canvas.draw()
        ticks = [
            t for t in ax.get_xticks() if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]
        ]
        assert ticks
        assert all(float(t).is_integer() for t in ticks)

    def test_seasonal_plot_label_has_the_units_it_is_given_and_no_default(self, rng):
        df = pd.DataFrame(
            {"CH4": rng.normal(2000, 20, 36)},
            index=pd.date_range("2022-01-31", periods=36, freq="ME"),
        )
        assert clock.seasonalPlot(df, "CH4").get_ylabel() == "CH4"
        assert clock.seasonalPlot(df, "CH4", "ppb").get_ylabel() == "CH4 [ppb]"

    def test_seasonal_plot_djf_at_january_year(self):
        # Constant within each DJF so the line value identifies the season-year
        idx = pd.date_range("2023-01-31", "2024-12-31", freq="ME")
        djf_year = idx.year + (idx.month == 12)
        df = pd.DataFrame({"CH4": djf_year.astype(float)}, index=idx)
        ax = clock.seasonalPlot(df, "CH4")
        lines = {line.get_label(): line for line in ax.get_lines()}
        x, y = lines["DJF"].get_data()
        assert list(x) == [2023, 2024, 2025]
        assert list(y) == [2023.0, 2024.0, 2025.0]

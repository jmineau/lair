"""
Tests for lair.ticks.

The lat/lon tick helpers need cartopy (the `geo` extra) and skip without it.
"""

import pytest

from lair import ticks


@pytest.fixture(autouse=True)
def _agg():
    """Draw on the headless backend and close every figure after each test."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    yield
    plt.close("all")


class TestLog10Formatter:
    def test_log10formatter(self):
        assert ticks.log10formatter(2, None) == r"$10^{2}$"
        assert ticks.log10formatter(2.5, None, deci=1) == r"$10^{2.5}$"


class TestTickHelpers:
    """Smoke-exercise the cartopy lat/lon tick formatters on a headless axis."""

    @staticmethod
    def _geo_ax(extent, *, figsize=None, rows=1, cols=1):
        pytest.importorskip("cartopy", reason="requires the `geo` extra")
        import matplotlib

        matplotlib.use("Agg")
        import cartopy.crs as ccrs
        import matplotlib.pyplot as plt

        _, axes = plt.subplots(
            rows,
            cols,
            figsize=figsize,
            squeeze=False,
            gridspec_kw={"hspace": 0, "wspace": 0},
            subplot_kw={"projection": ccrs.PlateCarree()},
        )
        ax = axes[0, 0]
        # Give cartopy a concrete extent so tick computation is deterministic.
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        return ax

    def test_add_latlon_ticks(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        ticks.add_latlon_ticks(ax, extent=[-113, -110, 39, 42])

    @pytest.mark.parametrize(("rows", "cols"), [(1, 3), (3, 1)])
    def test_same_size_maps_have_the_same_ticks(self, rows, cols):
        extent = [-125.0, -100.0, 30.0, 50.0]
        single = self._geo_ax(extent, figsize=(4, 3.5))
        panel = self._geo_ax(
            extent, figsize=(4 * cols, 3.5 * rows), rows=rows, cols=cols
        )

        ticks.add_latlon_ticks(single, extent)
        ticks.add_latlon_ticks(panel, extent)

        assert list(panel.get_xticks()) == list(single.get_xticks())
        assert list(panel.get_yticks()) == list(single.get_yticks())

    @pytest.mark.parametrize("dpi", [100, 300])
    def test_tick_count_ignores_dpi(self, dpi):
        ax = self._geo_ax([-113, -110, 39, 42])
        ax.figure.set_dpi(dpi)
        ticks.add_latlon_ticks(ax, extent=[-113, -110, 39, 42])
        # Same as at the default 100 dpi
        ref = self._geo_ax([-113, -110, 39, 42])
        ticks.add_latlon_ticks(ref, extent=[-113, -110, 39, 42])
        assert len(ax.get_xticks()) == len(ref.get_xticks())
        assert len(ax.get_yticks()) == len(ref.get_yticks())

    def test_label_size_and_rotation(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        ticks.add_lat_ticks(ax, ylims=[39, 42], labelsize=7)
        ticks.add_lon_ticks(ax, xlims=[-113, -110], rotation=45, labelsize=9)
        assert {t.get_fontsize() for t in ax.get_yticklabels()} == {7}
        xlabels = ax.get_xticklabels()
        assert {t.get_fontsize() for t in xlabels} == {9}
        assert {t.get_rotation() for t in xlabels} == {45}

    def test_add_lat_and_lon_ticks(self):
        ax = self._geo_ax([-113, -110, 39, 42])
        ticks.add_lat_ticks(ax, ylims=[39, 42])
        ticks.add_lon_ticks(ax, xlims=[-113, -110])

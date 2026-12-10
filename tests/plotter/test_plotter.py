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

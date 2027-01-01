"""
Tests for lair.colors.

NCL_cmap reads in-memory tables instead of downloading from the NCL site.
"""

import io
import urllib.request
from urllib.response import addinfourl

import matplotlib

matplotlib.use("Agg")  # headless backend; no display required

import matplotlib.pyplot as plt
import numpy as np
import pytest

colors = pytest.importorskip("lair.colors")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def serve_ncl_table(monkeypatch):
    def serve(table):
        urls = []

        def fetch(request):
            url = (
                request.full_url
                if isinstance(request, urllib.request.Request)
                else request
            )
            urls.append(url)
            return addinfourl(io.BytesIO(table.encode()), {}, url, 200)

        monkeypatch.setattr(urllib.request, "urlopen", fetch)
        return urls

    return serve


class TestColormaps:
    def test_truncate_colormap_from_name(self):
        cmap = colors.truncate_colormap("viridis", 0.2, 0.8)
        assert isinstance(cmap, matplotlib.colors.LinearSegmentedColormap)

    def test_truncate_colormap_from_object(self):
        base = plt.get_cmap("plasma")
        cmap = colors.truncate_colormap(base, 0.1, 0.9)
        assert isinstance(cmap, matplotlib.colors.LinearSegmentedColormap)

    def test_truncate_colormap_spans_the_requested_range(self):
        base = plt.get_cmap("viridis")
        cmap = colors.truncate_colormap(base, 0.2, 0.8, n=61)
        np.testing.assert_allclose(cmap(0.0), base(0.2), atol=1e-6)
        np.testing.assert_allclose(cmap(1.0), base(0.8), atol=1e-6)
        assert cmap.name == "trunc(viridis,0.20,0.80)"

    def test_ncl_cmap_reads_table_from_ncl_site(self, serve_ncl_table):
        # An 8-bit table with a header and a midpoint color.
        urls = serve_ncl_table("ncolors= 3\n# r g b\n255 0 0\n0 255 0\n0 0 255\n")
        cmap = colors.NCL_cmap("BlueRed")
        assert urls == [
            "https://www.ncl.ucar.edu/Document/Graphics/ColorTables/Files/BlueRed.rgb"
        ]
        assert cmap.name == "BlueRed"
        assert cmap.N == 100
        np.testing.assert_allclose(cmap(0.0), (1, 0, 0, 1))
        np.testing.assert_allclose(cmap(0.5), (0, 1, 0, 1), atol=0.02)
        np.testing.assert_allclose(cmap(1.0), (0, 0, 1, 1))

    @pytest.mark.parametrize(
        ("table", "first", "last"),
        [
            (
                "ncolors=2\n# r g b\n0.25 0.5 0.75\n0 0.5 1\n",
                (0.25, 0.5, 0.75),
                (0, 0.5, 1),
            ),
            ("0 0 0\n255 255 255\n", (0, 0, 0), (1, 1, 1)),
            (
                "# descriptive header\n\nncolors=2\n"
                "255 0 0 red\n# comment among colors\n0 0 255 # blue\n",
                (1, 0, 0),
                (0, 0, 1),
            ),
        ],
    )
    def test_ncl_cmap_reads_color_rows_and_preserves_scale(
        self, serve_ncl_table, table, first, last
    ):
        serve_ncl_table(table)
        cmap = colors.NCL_cmap("sample")
        np.testing.assert_allclose(cmap(0.0)[:3], first)
        np.testing.assert_allclose(cmap(1.0)[:3], last)

    def test_ncl_cmap_without_colors(self, serve_ncl_table):
        serve_ncl_table("# no RGB rows in this table\nncolors=0\n")
        with pytest.raises(ValueError, match="No RGB entries.*empty_table"):
            colors.NCL_cmap("empty_table")

    def test_terrain_cmap(self):
        assert isinstance(
            colors.terrain_cmap(), matplotlib.colors.LinearSegmentedColormap
        )

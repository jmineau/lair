"""
Tests for lair.plotter.

NCL_cmap runs with pandas.read_csv stubbed to a local table, so no network is
needed.
"""

import numpy as np
import pandas as pd
import pytest

plotter = pytest.importorskip("lair.plotter")


class TestColormapsAndFormatters:
    def test_log10formatter(self):
        assert plotter.log10formatter(2, None) == r"$10^{2}$"
        assert plotter.log10formatter(2.5, None, deci=1) == r"$10^{2.5}$"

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

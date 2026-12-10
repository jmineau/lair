"""Tests for lair.ticks."""

from lair import ticks


class TestLog10Formatter:
    def test_log10formatter(self):
        assert ticks.log10formatter(2, None) == r"$10^{2}$"
        assert ticks.log10formatter(2.5, None, deci=1) == r"$10^{2.5}$"

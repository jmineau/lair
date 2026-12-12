"""Tests for lair.pollutants."""

import pytest

from lair.pollutants import POLLUTANTS, Pollutant, get_pollutant, molecular_weight


class TestGetPollutant:
    def test_case_insensitive(self):
        assert get_pollutant("ch4") is POLLUTANTS["CH4"]
        assert get_pollutant("NOX").name == "NOx"
        assert get_pollutant(" pm2.5 ").name == "PM2.5"

    def test_aliases(self):
        assert get_pollutant("PM25") is POLLUTANTS["PM2.5"]

    def test_unknown_lists_known(self):
        with pytest.raises(KeyError, match="Known"):
            get_pollutant("XYZ")


class TestLabel:
    def test_latex_with_units(self):
        assert get_pollutant("CH4").label() == r"$\mathrm{CH_4}$ [ppb]"
        assert (
            get_pollutant("PM2.5").label() == r"$\mathrm{PM_{2.5}}$ [$\mu$g m$^{-3}$]"
        )

    def test_plain(self):
        assert get_pollutant("PM2.5").label(latex=False) == "PM2.5 [ug/m3]"
        assert get_pollutant("O3").label(units=False, latex=False) == "O3"


class TestUnits:
    def test_ch4_is_in_the_units_of_lair_ch4_readers(self):
        # the table says what CarbonTrackerCH4 returns
        ch4 = get_pollutant("CH4")
        assert ch4.units == "ppb"
        assert ch4.expected_range == (1700, 5000)


class TestRegistry:
    @pytest.mark.parametrize("pollutant", list(POLLUTANTS.values()), ids=str)
    def test_entries_are_consistent(self, pollutant: Pollutant):
        lo, hi = pollutant.expected_range
        assert lo < hi
        assert pollutant.latex.startswith("$")
        assert POLLUTANTS[pollutant.name] is pollutant

    def test_frozen(self):
        with pytest.raises(AttributeError):
            get_pollutant("CO2").units = "ppb"  # type: ignore[misc]


class TestMolarMass:
    def test_gases(self):
        pytest.importorskip("molmass")
        assert get_pollutant("CH4").molar_mass.to("g/mol").magnitude == pytest.approx(
            16.04, abs=0.01
        )
        # NOx is on an NO2 basis, as in molecular_weight
        assert get_pollutant("NOx").molar_mass == get_pollutant("NO2").molar_mass

    def test_aerosol_has_none(self):
        with pytest.raises(ValueError, match="no chemical formula"):
            _ = get_pollutant("PM2.5").molar_mass


class TestMolecularWeight:
    @pytest.fixture(autouse=True)
    def _needs_molmass(self):
        pytest.importorskip("molmass")

    @pytest.mark.parametrize(
        "name, g_per_mol",
        [
            ("CO2", 44.00955),
            ("CH4", 16.042504),
            ("N2O", 44.012811),  # not a known pollutant: read as a formula
            ("C", 12.01074),  # Vulcan's carbon
            ("NOx", 46.005513),  # NO2 basis
        ],
    )
    def test_value_unchanged(self, name, g_per_mol):
        assert molecular_weight(name).magnitude == pytest.approx(g_per_mol, rel=1e-8)

    def test_known_name_ignores_case(self):
        assert molecular_weight("ch4") == get_pollutant("CH4").molar_mass
        assert molecular_weight("nox") == get_pollutant("NO2").molar_mass

    def test_known_names_are_the_pollutants_molar_mass(self):
        for name, p in POLLUTANTS.items():
            if p.formula is not None:
                assert molecular_weight(name) == p.molar_mass

    def test_unknown_formula_is_read_by_molmass(self):
        assert molecular_weight("SF6").magnitude == pytest.approx(
            146.05521898, rel=1e-8
        )

    @pytest.mark.parametrize(
        "name", ["BC", "bc", "PM1", "PM2.5", "PM25", "PM4", "PM10"]
    )
    def test_aerosol_raises(self, name):
        shown = get_pollutant(name).name
        with pytest.raises(ValueError, match=f"{shown} has no chemical formula"):
            molecular_weight(name)

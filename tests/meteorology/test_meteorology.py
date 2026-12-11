"""
Tests for lair.meteorology.

Contract: plain SI in, plain SI out. pint Quantity inputs are converted to SI
magnitudes first, so every function returns plain numbers / arrays, never a
Quantity.
"""

import numpy as np
import pint
import pytest
import xarray as xr

from lair import meteorology as met
from lair import units

# Same values as lair.constants (SI)
RD, G = 287.05, 9.81


class TestVirtualTemperature:
    def test_dry_air_unchanged(self):
        # With zero specific humidity, Tv == T.
        assert met.virt_T(288.0, 0.0) == pytest.approx(288.0)

    def test_moist_air_is_warmer(self):
        assert met.virt_T(300.0, 0.01) == pytest.approx(300.0 * (1 + 0.61 * 0.01))
        assert met.virt_T(300.0, 0.01) > 300.0


class TestPoisson:
    def test_potential_temp_at_reference_equals_temp(self):
        # At p == p0 the exponent term is 1, so theta == T.
        assert met.poisson(280.0, 1e5) == pytest.approx(280.0)

    def test_potential_temp_above_surface_is_warmer(self):
        # Lower pressure aloft -> potential temperature exceeds temperature.
        assert met.poisson(280.0, 8e4) > 280.0

    def test_inverse_round_trips(self):
        theta = met.poisson(295.0, 7e4)
        assert met.inv_poisson(7e4, theta) == pytest.approx(295.0)


class TestSaturationVaporPressure:
    def test_increases_with_temperature(self):
        assert met.sat_vapor_pres(300.0) > met.sat_vapor_pres(280.0)

    def test_known_value(self):
        # 2.53e11 * exp(-5420 / 300)
        expected = 2.53e11 * np.exp(-5420 / 300.0)
        assert met.sat_vapor_pres(300.0) == pytest.approx(expected)

    def test_ice_below_liquid_at_subfreezing(self):
        # Over ice the saturation vapor pressure is lower than over water.
        assert met.sat_vapor_pres_ice(260.0) < met.sat_vapor_pres(260.0)

    def test_ice_known_values(self):
        # Petty: e_si = 3.41e12 Pa * exp(-6130 / T). ~611 Pa at the triple
        # point (same as over liquid) and ~103 Pa at -20 C
        assert met.sat_vapor_pres_ice(273.15) == pytest.approx(611.0, rel=0.01)
        assert met.sat_vapor_pres_ice(273.15) == pytest.approx(
            met.sat_vapor_pres(273.15), rel=0.01
        )
        assert met.sat_vapor_pres_ice(253.15) == pytest.approx(103.0, rel=0.02)

    def test_T_from_e_inverts_sat_vapor_pres(self):
        e = met.sat_vapor_pres(295.0)
        assert met.T_from_e(e) == pytest.approx(295.0)


class TestMixingRatio:
    def test_exact_form(self):
        # w = epsilon * e / (p - e), epsilon = Rd / Rv = 287.05 / 461.5.
        # By hand: 0.621993 * 2000 / 83000 = 0.0149878 kg/kg (the e/p
        # approximation would give 0.0146351, 2.4% low)
        w = met.mixing_ratio(2000.0, 85000.0)
        assert isinstance(w, float)
        assert w == pytest.approx(0.0149878, rel=1e-5)
        assert w == pytest.approx(287.05 / 461.5 * 2000.0 / 83000.0)

    def test_dry_air_is_zero(self):
        assert met.mixing_ratio(0.0, 85000.0) == 0.0


# One state of dry air (R = 287.05): 1 kg at 1e5 Pa and 300 K fills 0.86115 m3
# (287.05 * 300 / 1e5 by hand), a density of 1.1612379 kg/m3.
DRY_AIR = {
    "p": 1e5,
    "T": 300.0,
    "V": 0.86115,
    "m": 1.0,
    "alpha": 0.86115,
    "rho": 1.1612379,
    "R": 287.05,
}
# One mole of any ideal gas at 273.15 K and 101325 Pa fills 22.413969545 L
# (CODATA 2018 molar volume), N_A = 6.02214076e23 molecules.
MOLE = {"p": 101325.0, "T": 273.15, "V": 0.022413969545, "n": 1.0, "N": 6.02214076e23}
UNKNOWN = {
    "density": "rho",
    "temp": "T",
    "temperature": "T",
    "mass": "m",
    "volume": "V",
    "pressure": "p",
    "moles": "n",
    "number": "N",
}


class TestIdealGasLaw:
    @pytest.mark.parametrize(
        "state, solve_for, given",
        [
            (DRY_AIR, "density", "pTR"),
            (DRY_AIR, "temp", ("p", "rho", "R")),
            (DRY_AIR, "mass", "pVRT"),
            (DRY_AIR, "volume", "pmRT"),
            (DRY_AIR, "pressure", ("rho", "R", "T")),
            (DRY_AIR, "pressure", ("alpha", "R", "T")),
            (DRY_AIR, "pressure", "mVRT"),
            (DRY_AIR, "temperature", ("p", "alpha", "R")),
            (DRY_AIR, "temperature", "pVmR"),
            (MOLE, "moles", "pVT"),
            (MOLE, "number", "pVT"),
            (MOLE, "volume", "pnT"),
            (MOLE, "volume", "pNT"),
            (MOLE, "pressure", "VnT"),
            (MOLE, "pressure", "VNT"),
            (MOLE, "temperature", "pVn"),
            (MOLE, "temperature", "pVN"),
        ],
    )
    def test_solves_for_each_variable(self, state, solve_for, given):
        inputs = {k: state[k] for k in given}
        want = state[UNKNOWN[solve_for]]
        assert met.ideal_gas_law(solve_for, **inputs) == pytest.approx(want, rel=1e-6)
        # Array inputs must not be tested for truthiness
        arrays = {k: np.array([v, v]) for k, v in inputs.items()}
        np.testing.assert_allclose(
            met.ideal_gas_law(solve_for, **arrays), [want, want], rtol=1e-6
        )

    def test_r_defaults_to_dry_air(self):
        rho = met.ideal_gas_law("density", p=1e5, T=300.0)
        assert rho == pytest.approx(DRY_AIR["rho"], rel=1e-6)
        T = met.ideal_gas_law("temp", p=1e5, rho=DRY_AIR["rho"])
        assert pytest.approx(300.0, rel=1e-6) == T

    def test_invalid_solve_for_raises(self):
        with pytest.raises(ValueError):
            met.ideal_gas_law("entropy", p=1e5, T=300.0)

    def test_zero_moles_is_a_value_not_missing(self):
        # n = 0 is valid input (zero pressure), not "n not given"
        p = met.ideal_gas_law("pressure", V=1.0, n=0.0, T=300.0)
        assert p == pytest.approx(0.0)


class TestHypsometric:
    def test_thickness_positive_for_decreasing_pressure(self):
        # Solve for layer thickness given Tv and bounding pressures.
        deltaz = met.hypsometric(Tv=288.0, p1=1e5, p2=9e4)
        assert deltaz == pytest.approx(
            287.05 * 288.0 * np.log(1e5 / 9e4) / 9.81, rel=1e-6
        )

    def test_tv_from_heights_with_surface_at_zero(self):
        # Z1 = 0 m is a valid height, not a missing value
        dz = 287.05 * 288.0 * np.log(1e5 / 9e4) / 9.81
        Tv = met.hypsometric(p1=1e5, p2=9e4, Z1=0.0, Z2=dz)
        assert Tv == pytest.approx(288.0, rel=1e-6)

    def test_thickness_is_plain_metres(self):
        # By hand: 287.05 * 280 * ln(1e5 / 9e4) / 9.81 = 863.226 m
        deltaz = met.hypsometric(Tv=280.0, p1=1e5, p2=9e4)
        assert isinstance(deltaz, float)
        assert deltaz == pytest.approx(863.2259, rel=1e-6)

    def test_top_height_from_bottom_height(self):
        # Plain floats: Z1 adds to the thickness in meters
        Z2 = met.hypsometric(Tv=280.0, p1=1e5, p2=9e4, Z1=1289.0)
        assert isinstance(Z2, float)
        assert pytest.approx(1289.0 + 863.2259, rel=1e-6) == Z2

    def test_bottom_height_from_top_height(self):
        Z1 = met.hypsometric(Tv=280.0, p1=1e5, p2=9e4, Z2=2152.2259)
        assert pytest.approx(1289.0, rel=1e-6) == Z1

    def test_pressure_from_thickness(self):
        p2 = met.hypsometric(Tv=280.0, p1=1e5, deltaz=863.2259)
        p1 = met.hypsometric(Tv=280.0, p2=9e4, deltaz=863.2259)
        assert p2 == pytest.approx(9e4, rel=1e-6)
        assert p1 == pytest.approx(1e5, rel=1e-6)

    def test_array_inputs(self):
        Tv = np.array([280.0, 290.0])
        deltaz = met.hypsometric(Tv=Tv, p1=1e5, p2=9e4)
        assert not isinstance(deltaz, pint.Quantity)
        np.testing.assert_allclose(deltaz, RD * Tv * np.log(1e5 / 9e4) / G)

    def test_invalid_combination_raises(self):
        # Over-specified inputs (heights *and* a full pressure/temperature set)
        # fall through every solvable branch to the explicit guard.
        with pytest.raises(ValueError):
            met.hypsometric(Tv=288.0, p1=1e5, p2=9e4, Z1=100.0, Z2=1000.0)


class TestPlainSIOutputs:
    """Plain SI in gives plain SI out with sensible magnitudes (issue #41)."""

    def test_pressure_from_moles_is_pascals(self):
        # By hand: 1 mol * 8.314463 J/mol/K * 300 K / 1 m3 = 2494.34 Pa
        p = met.ideal_gas_law("p", n=1.0, V=1.0, T=300.0)
        assert isinstance(p, float)
        assert p == pytest.approx(2494.3388, rel=1e-6)

    def test_potential_temperature_is_kelvin(self):
        # By hand: 273.15 * (1e5 / 85000) ** (287.05 / 1005) = 286.128 K
        theta = met.poisson(273.15, 85000.0)
        assert isinstance(theta, float)
        assert theta == pytest.approx(286.1282, rel=1e-6)

    def test_xarray_in_xarray_out(self):
        T = xr.DataArray([270.0, 280.0], dims="height")
        theta = met.poisson(T, xr.DataArray([85000.0, 80000.0], dims="height"))
        assert isinstance(theta, xr.DataArray)
        assert not isinstance(theta.data, pint.Quantity)


class TestQuantityInputs:
    """pint Quantities are converted to SI magnitudes; outputs are plain."""

    def test_hypsometric_converts_to_si(self):
        deltaz = met.hypsometric(
            Tv=280.0 * units("K"), p1=1000.0 * units("hPa"), p2=900.0 * units("hPa")
        )
        assert isinstance(deltaz, float)
        assert deltaz == pytest.approx(863.2259, rel=1e-6)

    def test_offset_units_convert(self):
        # 0 degC -> 273.15 K, 850 hPa -> 85000 Pa
        theta = met.poisson(
            units.Quantity(0.0, "degC"), 850.0 * units("hPa"), p0=1e5 * units("Pa")
        )
        assert theta == pytest.approx(286.1282, rel=1e-6)

    def test_heights_in_km(self):
        Z2 = met.hypsometric(Tv=280.0, p1=1e5, p2=9e4, Z1=1.289 * units("km"))
        assert pytest.approx(1289.0 + 863.2259, rel=1e-6) == Z2

    def test_ideal_gas_law_with_constant_quantity(self):
        from lair.constants import Rd

        rho = met.ideal_gas_law("rho", p=850.0 * units("hPa"), T=270.0, R=Rd)
        assert isinstance(rho, float)
        assert rho == pytest.approx(85000.0 / (RD * 270.0))

    def test_units_attribute_converts_to_si(self):
        # A file read with xarray carries its unit as an attribute: 850 hPa, not 850 Pa
        T = xr.DataArray([275.0], dims="level", attrs={"units": "K"})
        p = xr.DataArray([850.0], dims="level", attrs={"units": "hPa"})
        theta = met.poisson(T, p)
        assert not isinstance(theta.data, pint.Quantity)
        np.testing.assert_allclose(theta.values, 275.0 * (1e5 / 85000.0) ** (RD / 1005))
        assert p.attrs["units"] == "hPa"  # the input is left as it was

    def test_coordinates_with_units_stay_plain(self):
        # A file read with xarray: the coordinates carry units too (#460)
        ds = xr.Dataset(
            {
                "t": (
                    ("level", "latitude"),
                    [[275.0, 276.0], [265.0, 266.0]],
                    {"units": "K"},
                )
            },
            coords={
                "level": ("level", [850, 700], {"units": "millibars"}),
                "latitude": ("latitude", [40.0, 41.0], {"units": "degrees_north"}),
            },
        )
        theta = met.poisson(ds.t, ds.level)  # the pressure is a coordinate
        expected = ds.t.values * (1e5 / (ds.level.values[:, None] * 100.0)) ** (
            RD / 1005
        )
        np.testing.assert_allclose(theta.values, expected)
        assert theta.sel(latitude=40.0).shape == (2,)  # plain indexes
        # The same pressure in Pa, on the same coordinate without units
        p = xr.DataArray([85000.0, 70000.0], dims="level", coords={"level": [850, 700]})
        np.testing.assert_allclose(met.poisson(ds.t, p).values, expected)

    def test_hand_converted_dataarray_is_refused(self):
        # Arithmetic keeps the attributes degC and hPa (#459); xarray before
        # 2025.11 drops them, so the stale attributes are set here
        t = xr.DataArray([2.0], dims="level", attrs={"units": "degC"})
        p = xr.DataArray([850.0], dims="level", attrs={"units": "hPa"})
        t_k = (t + 273.15).assign_attrs(units="degC")
        p_pa = (p * 100).assign_attrs(units="hPa")
        with pytest.raises(ValueError, match="T runs from 548"):
            met.poisson(t_k, p_pa)
        with pytest.raises(ValueError, match="p runs from 8.5e\\+06"):
            met.poisson(t, p_pa)

    def test_hand_converted_dataarray_with_new_units_is_read(self):
        t = xr.DataArray([2.0], dims="level", attrs={"units": "degC"})
        p = xr.DataArray([850.0], dims="level", attrs={"units": "hPa"})
        theta = met.poisson((t + 273.15).assign_attrs(units="K"), p)
        np.testing.assert_allclose(
            theta.values, 275.15 * (1e5 / 85000.0) ** (RD / 1005)
        )

    @pytest.mark.parametrize(
        ("kwargs", "name"),
        [
            ({"T": 275.15, "p": units.Quantity(850.0, "mb")}, "p"),  # millibarn
            ({"T": 275.15, "p": 85000.0, "p0": units.Quantity(1.0, "m")}, "p0"),
        ],
    )
    def test_unit_of_the_wrong_kind_is_refused(self, kwargs, name):
        with pytest.raises(pint.DimensionalityError, match=f"argument {name}"):
            met.poisson(**kwargs)

    def test_deg_c_is_caught_by_the_range(self):
        # pint reads "deg C" as degree * delta_degree_Celsius: a temperature
        # by dimension, 0.035 K by value
        with pytest.raises(ValueError, match="T runs from 0.0349"):
            met.poisson(units.Quantity(2.0, "deg C"), 85000.0)

    def test_attribute_of_the_wrong_kind_is_refused(self):
        T = xr.DataArray([275.15], dims="level", attrs={"units": "K"})
        p = xr.DataArray([850.0], dims="level", attrs={"units": "mb"})
        with pytest.raises(pint.DimensionalityError, match="millibarn.*argument p"):
            met.poisson(T, p)

    def test_length_taken_as_a_temperature_is_refused(self):
        with pytest.raises(pint.DimensionalityError, match="argument Tv"):
            met.hypsometric(Tv=280 * units.m, p1=1e5, p2=8.5e4)

    def test_quantified_dataarray(self):
        p = xr.DataArray([850.0, 800.0], dims="height").pint.quantify("hPa")
        T = xr.DataArray([-3.15, 6.85], dims="height").pint.quantify("degC")
        theta = met.poisson(T, p)
        assert isinstance(theta, xr.DataArray)
        assert not isinstance(theta.data, pint.Quantity)
        np.testing.assert_allclose(
            theta.values,
            [270.0, 280.0] * (1e5 / np.array([85000.0, 80000.0])) ** (RD / 1005),
        )

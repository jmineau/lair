"""
Meteorological calculations.

Inspired by AOS 330 at UW-Madison with Grant Petty.

Units contract: **plain SI in, plain SI out.** Inputs are floats, numpy arrays
or xarray DataArrays in SI units (K, Pa, m, kg, mol, m^3, J/kg/K, ...), and the
results are the same kinds of plain numbers in SI units (e.g. ``hypsometric``
returns meters, ``ideal_gas_law("p", ...)`` returns Pa). The physical constants
are used as plain SI floats internally.

pint Quantities (and pint-quantified xarray DataArrays) are accepted for
convenience, and so is an xarray DataArray that names its unit in a ``units``
attribute, as a file read with xarray does: they are converted to SI magnitudes
on the way in (so ``850 * units("hPa")`` becomes ``85000.0`` and ``0 degC``
becomes ``273.15``), and the result is still a plain SI number, never a
Quantity. Attach units to the result yourself if you want them.

Arithmetic keeps an xarray attribute, so a DataArray you converted by hand
(``t + 273.15``) still says ``degC`` and would be converted twice. To catch it,
a temperature (``T``, ``Tv``) outside 150 to 350 K, or a pressure (``p``,
``p0``, ``p1``, ``p2``, ``e``) outside 0 to 110000 Pa, after conversion raises
a ``ValueError`` that names the argument. Drop the stale attribute, or set it to
the unit the values have now.

A unit of the wrong kind for its argument is refused with a pint
``DimensionalityError`` that names the argument: ``"mb"`` is millibarn to pint
(an area), not millibar (write ``"mbar"`` or ``"hPa"``), and a length is not a
temperature.

.. note::
    It would be nice to wrap these functions with `pint` end to end, but numpy
    and xarray inputs make that awkward.
    See https://github.com/xarray-contrib/pint-xarray/pull/143
"""

import functools
import inspect
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

import numpy as np
import pint
import xarray as xr

from lair import constants, units

#: Scalars, numpy arrays or xarray DataArrays in SI units, as inputs and results
Numeric = Any

# Physical constants as plain SI floats
_Rstar = float(constants.Rstar.m_as("J / K / mol"))
_Rd = float(constants.Rd.m_as("J / kg / K"))
_kb = float(constants.kb.m_as("J / K"))
_cp = float(constants.cp.m_as("J / kg / K"))
_g = float(constants.g.m_as("m / s**2"))
_epsilon = float(constants.epsilon.m_as("dimensionless"))

# The SI unit each argument must have the dimension of (a unit of another kind,
# such as "mb" read by pint as millibarn, is refused), and the range Earth allows
# some of them in that unit: a value outside it was converted wrongly, usually
# twice (a DataArray converted by hand that still carries its old ``units``
# attribute)
_UNITS = {
    **dict.fromkeys(("T", "Tv", "theta"), "K"),
    **dict.fromkeys(("p", "p0", "p1", "p2", "e"), "Pa"),
    **dict.fromkeys(("Z1", "Z2", "deltaz"), "m"),
    "V": "m**3",
    "m": "kg",
    "n": "mol",
    "rho": "kg / m**3",
    "alpha": "m**3 / kg",
    "R": "J / kg / K",
    "q": "dimensionless",
}
_RANGES = {
    **dict.fromkeys(("T", "Tv"), (150.0, 350.0)),
    **dict.fromkeys(("p", "p0", "p1", "p2", "e"), (0.0, 110_000.0)),
}

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _magnitude(q: Any, name: str) -> Any:
    """Return the magnitude of pint Quantity ``q`` in SI, refusing a unit of the wrong kind for ``name``."""
    if name not in _UNITS:
        return q.to_base_units().magnitude
    try:
        return q.m_as(_UNITS[name])
    except pint.DimensionalityError as err:
        raise pint.DimensionalityError(
            err.units1, err.units2, err.dim1, err.dim2, f" (argument {name})"
        ) from None


def _to_si(x: Any, name: str) -> Any:
    """Return ``x``, the argument ``name``, as a plain SI magnitude if it carries pint units or a ``units`` attribute."""
    # pint's stubs type pint.Quantity as a TypeVar; at runtime it is the class
    # every registry's Quantity subclasses
    # pyrefly: ignore[invalid-argument]
    if isinstance(x, pint.Quantity):
        return _magnitude(x, name)
    # pyrefly: ignore[invalid-argument]
    if isinstance(x, xr.DataArray) and "units" in x.attrs:
        # Only the data: ``quantify()`` would also turn a coordinate with a
        # ``units`` attribute into a pint index, which the result then carries
        q = units.Quantity(x.data, x.attrs["units"])
        return x.copy(data=_magnitude(q, name)).drop_attrs(deep=False)
    # pyrefly: ignore[invalid-argument]
    if isinstance(x, xr.DataArray) and isinstance(x.data, pint.Quantity):
        return x.copy(data=_magnitude(x.data, name))
    return x


def _check_range(name: str, value: Any) -> None:
    """Raise if ``value``, already in SI, lies outside Earth's range for ``name``."""
    low, high = _RANGES[name]
    unit = _UNITS[name]
    a = np.asarray(value, dtype=float)
    if np.any((a < low) | (a > high)):  # NaN passes
        raise ValueError(
            f"{name} runs from {np.nanmin(a):g} to {np.nanmax(a):g} {unit} in SI, "
            f"outside Earth's range ({low:g} to {high:g} {unit}). If it was "
            "converted by hand, its `units` attribute is stale: drop it or set it "
            "to the unit the values have now (`.assign_attrs(units=...)`)."
        )


def _si_inputs(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Convert any pint Quantity arguments of ``func`` to SI, checking their kind and range."""
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        bound = signature.bind(*args, **kwargs)
        si = {name: _to_si(value, name) for name, value in bound.arguments.items()}
        for name, value in si.items():
            if name in _RANGES:
                _check_range(name, value)
        # Same arguments, only their units stripped
        # pyrefly: ignore[invalid-param-spec]
        return func(**si)

    return wrapper


#############
# Functions #
#############


@_si_inputs
def ideal_gas_law(
    solve_for: str,
    p: Numeric = None,
    V: Numeric = None,
    T: Numeric = None,
    m: Numeric = None,
    n: Numeric = None,
    N: Numeric = None,
    rho: Numeric = None,
    alpha: Numeric = None,
    R: Numeric = _Rd,
) -> Numeric:
    """
    Solve the ideal gas law for one variable.

    The solver uses one of these forms of the law, where R* is the universal
    gas constant and kb Boltzmann's constant::

        pV = nR * T
        pV = mRT
        pV = NkbT
        p = ρRT
        pα = RT

    Give the inputs one form needs to solve for the variable directly, with no
    intermediate step. Inputs and the result are in SI (pint Quantities are
    converted to SI first; see the module docstring).

    Parameters
    ----------
    solve_for : str
        The variable to solve for: ``'p'`` (or ``'pressure'``, ``'pres'``),
        ``'V'`` (``'volume'``, ``'vol'``), ``'T'`` (``'temperature'``,
        ``'temp'``), ``'rho'`` (``'density'``), ``'m'`` (``'mass'``), ``'n'``
        (``'moles'``) or ``'N'`` (``'number'``).
    p : Numeric, optional
        Pressure (Pa).
    V : Numeric, optional
        Volume (m^3).
    T : Numeric, optional
        Temperature (K).
    m : Numeric, optional
        Mass (kg).
    n : Numeric, optional
        Amount of substance (mol).
    N : Numeric, optional
        Number of molecules.
    rho : Numeric, optional
        Density (kg/m^3).
    alpha : Numeric, optional
        Specific volume (m^3/kg).
    R : Numeric, optional
        Specific gas constant (J/kg/K). Default is dry air, ``Rd``
        (287.05 J/kg/K).

    Returns
    -------
    Numeric
        The variable asked for, in SI.

    Raises
    ------
    ValueError
        If ``solve_for`` is not one of the names above.

    See Also
    --------
    hypsometric : Thickness of a layer between two pressures.

    Examples
    --------
    The density of dry air at sea level in the standard atmosphere:

    >>> from lair.meteorology import ideal_gas_law
    >>> round(float(ideal_gas_law("rho", p=101325.0, T=288.15, R=287.05)), 3)
    1.225

    ``R`` is dry air's when it is not given:

    >>> round(float(ideal_gas_law("rho", p=101325.0, T=288.15)), 3)
    1.225
    """
    # Compare against None (not truthiness) so array inputs and zero values
    # (e.g. n=0) work
    if solve_for in ["pressure", "pres", "p"]:
        if V is None:
            if rho is None:
                rho = 1 / alpha
            x = rho * R * T
        else:
            if n is not None:
                x = n * _Rstar * T / V
            elif m is not None:
                x = m * R * T / V
            else:
                x = N * _kb * T / V
    elif solve_for in ["volume", "vol", "V"]:
        if n is not None:
            x = n * _Rstar * T / p
        elif m is not None:
            x = m * R * T / p
        else:
            x = N * _kb * T / p
    elif solve_for in ["temperature", "temp", "T"]:
        if V is None:
            if rho is None:
                rho = 1 / alpha
            x = p / (rho * R)
        else:
            if n is not None:
                x = p * V / (n * _Rstar)
            elif m is not None:
                x = p * V / (m * R)
            else:
                x = p * V / (N * _kb)
    elif solve_for in ["density", "rho"]:
        x = p / (R * T)
    elif solve_for in ["mass", "m"]:
        x = p * V / (R * T)
    elif solve_for in ["moles", "n"]:
        x = p * V / (_Rstar * T)
    elif solve_for in ["number", "N"]:
        x = p * V / (_kb * T)
    else:
        raise ValueError("Invalid solve_for")

    return x


@_si_inputs
def hypsometric(
    Tv: Numeric = None,
    p1: Numeric = None,
    p2: Numeric = None,
    Z1: Numeric = None,
    Z2: Numeric = None,
    deltaz: Numeric = None,
) -> Numeric:
    """
    Solve the hypsometric equation for one variable.

    The equation is ``Z2 - Z1 = Rd * Tv * ln(p1 / p2) / g``. Give all but one
    of its variables (``deltaz`` stands for ``Z2 - Z1``) and the missing one is
    returned: the thickness when neither height nor ``deltaz`` is given. Inputs
    and the result are in SI (pint Quantities are converted to SI first; see
    the module docstring).

    Parameters
    ----------
    Tv : Numeric, optional
        Mean virtual temperature of the layer (K).
    p1 : Numeric, optional
        Pressure at the bottom of the layer (Pa).
    p2 : Numeric, optional
        Pressure at the top of the layer (Pa).
    Z1 : Numeric, optional
        Geopotential height of the bottom of the layer (m).
    Z2 : Numeric, optional
        Geopotential height of the top of the layer (m).
    deltaz : Numeric, optional
        Thickness of the layer (m).

    Returns
    -------
    Numeric
        The missing variable, in SI.

    Raises
    ------
    ValueError
        If the inputs do not determine one variable.

    See Also
    --------
    virt_T : The virtual temperature ``Tv``.

    Examples
    --------
    The thickness of the 1000 to 850 hPa layer at a mean virtual temperature
    of 280 K, and the pressure 1300 m above the 1000 hPa level:

    >>> from lair.meteorology import hypsometric
    >>> round(float(hypsometric(Tv=280.0, p1=100000.0, p2=85000.0)), 1)
    1331.5
    >>> round(float(hypsometric(Tv=280.0, p1=100000.0, deltaz=1300.0)))
    85328
    """
    # Compare against None (not truthiness) so a surface height of 0 m and
    # array inputs work
    if deltaz is not None or (Z1 is not None and Z2 is not None):
        if deltaz is None:
            deltaz = Z2 - Z1

        if Tv is None:
            return deltaz * _g / (_Rd * np.log(p1 / p2))
        elif p1 is None:
            return p2 * np.exp(deltaz * _g / (_Rd * Tv))
        elif p2 is None:
            return p1 * np.exp(-deltaz * _g / (_Rd * Tv))

    elif Z1 is None and Z2 is None:
        return _Rd * Tv * np.log(p1 / p2) / _g
    elif Z1 is None:
        return Z2 - _Rd * Tv * np.log(p1 / p2) / _g
    elif Z2 is None:
        return Z1 + _Rd * Tv * np.log(p1 / p2) / _g

    raise ValueError("Invalid input combination")


@_si_inputs
def virt_T(T: Numeric, q: Numeric) -> Numeric:
    """
    Calculate the virtual temperature.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    q : float
        Specific humidity in kg/kg.

    Returns
    -------
    float
        Virtual temperature in Kelvin.

    See Also
    --------
    hypsometric : Uses the mean virtual temperature of a layer.

    Examples
    --------
    >>> from lair.meteorology import virt_T
    >>> round(float(virt_T(293.15, 0.01)), 2)
    294.94
    """
    return T * (1 + 0.61 * q)


@_si_inputs
def poisson(T: Numeric, p: Numeric, p0: Numeric = 1e5) -> Numeric:
    """
    Calculate the potential temperature (Poisson's equation).

    Parameters
    ----------
    T : float
        Temperature in Kelvin.
    p : float
        Pressure in Pascals.
    p0 : float, optional
        Reference pressure in Pascals. Default is 1000 hPa.

    Returns
    -------
    float
        Potential temperature in Kelvin.

    See Also
    --------
    inv_poisson : The temperature from the potential temperature.

    Examples
    --------
    Air at 0 degrees Celsius and 850 hPa, in SI or as pint quantities (the
    result is in kelvin either way):

    >>> from lair import units
    >>> from lair.meteorology import poisson
    >>> round(float(poisson(T=273.15, p=85000.0)), 2)
    286.13
    >>> round(float(poisson(T=0 * units.degC, p=850 * units.hPa)), 2)
    286.13
    """
    return T * (p0 / p) ** (_Rd / _cp)


@_si_inputs
def inv_poisson(p: Numeric, theta: Numeric, p0: Numeric = 1e5) -> Numeric:
    """
    Calculate the temperature from the potential temperature.

    This is Poisson's equation solved for the temperature.

    Parameters
    ----------
    p : float
        Pressure in Pascals.
    theta : float
        Potential temperature in Kelvin.
    p0 : float, optional
        Reference pressure in Pascals. Default is 1000 hPa.

    Returns
    -------
    float
        Temperature in Kelvin.

    See Also
    --------
    poisson : The potential temperature from the temperature.

    Examples
    --------
    >>> from lair.meteorology import inv_poisson
    >>> round(float(inv_poisson(p=85000.0, theta=286.67)), 2)
    273.67
    """
    return theta * (p / p0) ** (_Rd / _cp)


@_si_inputs
def sat_vapor_pres(T: Numeric) -> Numeric:
    """
    Calculate the saturation vapor pressure.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.

    Returns
    -------
    float
        Saturation vapor pressure in Pascals.

    See Also
    --------
    T_from_e : Its inverse, the temperature at a vapor pressure.
    sat_vapor_pres_ice : The same over ice.
    mixing_ratio : The mixing ratio at a vapor pressure.

    Examples
    --------
    >>> from lair.meteorology import sat_vapor_pres
    >>> round(float(sat_vapor_pres(293.15)), 1)
    2363.3
    """
    return 2.53e11 * np.exp(-5420 / T)


@_si_inputs
def sat_vapor_pres_ice(T: Numeric) -> Numeric:
    """
    Calculate the saturation vapor pressure over ice.

    Parameters
    ----------
    T : float
        Temperature in Kelvin.

    Returns
    -------
    float
        Saturation vapor pressure over ice in Pascals.

    See Also
    --------
    sat_vapor_pres : The same over liquid water.

    Examples
    --------
    At the triple point, 273.16 K, it is about 611 Pa, as over liquid water
    (the two fits differ by about 1 Pa there):

    >>> from lair.meteorology import sat_vapor_pres, sat_vapor_pres_ice
    >>> round(float(sat_vapor_pres_ice(273.16)), 1)
    612.0
    >>> round(float(sat_vapor_pres(273.16)), 1)
    610.8
    """
    # Petty: e_si = 3.41e12 Pa exp(-6130 K / T); ~611 Pa at the triple point
    return 3.41e12 * np.exp(-6130 / T)


@_si_inputs
def mixing_ratio(e: Numeric, p: Numeric) -> Numeric:
    """
    Calculate the mixing ratio.

    w = ε e / (p - e), with ε = Rd / Rv (exact; the common approximation
    ε e / p is about 1-3% low near the surface).

    Parameters
    ----------
    e : float
        Vapor pressure in Pascals.
    p : float
        Pressure in Pascals.

    Returns
    -------
    float
        Mixing ratio in kg/kg.

    See Also
    --------
    sat_vapor_pres : The vapor pressure at saturation.

    Examples
    --------
    The saturation mixing ratio at 20 degrees Celsius and sea-level pressure:

    >>> from lair.meteorology import mixing_ratio, sat_vapor_pres
    >>> round(float(mixing_ratio(sat_vapor_pres(293.15), 101325.0)), 5)
    0.01485
    """
    return _epsilon * e / (p - e)


@_si_inputs
def T_from_e(e: Numeric) -> Numeric:  # Pa
    """
    Calculate the temperature from vapor pressure.

    Parameters
    ----------
    e : float
        Vapor pressure in Pascals.

    Returns
    -------
    float
        Temperature in Kelvin.

    See Also
    --------
    sat_vapor_pres : Its inverse.

    Examples
    --------
    The temperature at which the saturation vapor pressure is 1500 Pa (the dew
    point of air with that vapor pressure):

    >>> from lair.meteorology import T_from_e
    >>> round(float(T_from_e(1500.0)), 2)
    286.11
    """
    return -5420 / np.log(e / 2.53e11)  # K

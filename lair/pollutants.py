r"""
Metadata for common trace gases and aerosols: names, LaTeX labels, units.

A small registry of :class:`Pollutant` records for labeling plots and sanity
checking values. It knows nothing about any instrument or archive; how a
data source names its columns (e.g. UATAQ's ``CO2d_ppm_cal``) belongs with
that data source. :func:`molecular_weight` gives the molar mass of any name or
chemical formula.

Examples
--------
>>> from lair.pollutants import get_pollutant
>>> ch4 = get_pollutant("ch4")
>>> print(ch4.label())
$\mathrm{CH_4}$ [ppb]
>>> ax.set_ylabel(get_pollutant("PM25").label())  # doctest: +SKIP
"""

from dataclasses import dataclass

import pint

from lair import units as ureg
from lair._optional import import_optional_dependency

_UG_M3 = r"$\mu$g m$^{-3}$"
_NG_M3 = r"ng m$^{-3}$"


@dataclass(frozen=True)
class Pollutant:
    r"""
    Metadata for one pollutant.

    Each field is also an attribute of the same name.

    Parameters
    ----------
    name : str
        Canonical short name, e.g. ``'CH4'``, ``'NOx'``, ``'PM2.5'``.
    long_name : str
        Plain-language name, e.g. ``'methane'``.
    latex : str
        Matplotlib mathtext for the name, e.g. ``r'$\mathrm{CH_4}$'``.
    units : str
        Usual units for ambient values, as plain text (``'ppm'``, ``'ppb'``,
        ``'ug/m3'``, ``'ng/m3'``). Gases are dry-air mole fractions.
    latex_units : str
        ``units`` as matplotlib mathtext.
    expected_range : tuple[float, float]
        Loose bounds on surface ambient values anywhere in the world, in
        ``units``: from clean background (and daytime CO2 drawdown over
        vegetation) up to polluted megacities, wildfire smoke and dust events.
        Meant for plot limits and quick sanity checks, not as QC thresholds.
    formula : str | None
        Chemical formula used for the molar mass; None for aerosols. NOx is
        given as NO2, the usual reporting basis for NOx mass.

    See Also
    --------
    get_pollutant : Look one up by name, whatever its case.
    POLLUTANTS : The registry.

    Examples
    --------
    >>> from lair.pollutants import get_pollutant
    >>> ch4 = get_pollutant("CH4")
    >>> ch4.long_name, ch4.units, ch4.expected_range
    ('methane', 'ppb', (1700, 5000))
    """

    name: str
    long_name: str
    latex: str
    units: str
    latex_units: str
    expected_range: tuple[float, float]
    formula: str | None = None

    @property
    def molar_mass(self) -> pint.Quantity:
        """
        Molar mass in g/mol. Needs the optional ``molmass`` dependency.

        Raises
        ------
        ValueError
            If the pollutant has no chemical formula (an aerosol).

        See Also
        --------
        molecular_weight : The same number, for any name or formula.
        lair.units : The registry whose ``mass_flux`` context takes it as ``mw``.

        Examples
        --------
        >>> from lair.pollutants import get_pollutant
        >>> print(f"{get_pollutant('CH4').molar_mass:~P.3f}")  # doctest: +SKIP
        16.043 g/mol
        >>> get_pollutant("PM2.5").molar_mass
        Traceback (most recent call last):
            ...
        ValueError: PM2.5 has no chemical formula.
        """
        if self.formula is None:
            raise ValueError(f"{self.name} has no chemical formula.")
        molmass = import_optional_dependency("molmass")
        return molmass.Formula(self.formula).mass * ureg("g/mol")

    def label(self, units: bool = True, latex: bool = True) -> str:
        r"""
        Build an axis label, e.g. ``'$\mathrm{CH_4}$ [ppb]'``.

        Parameters
        ----------
        units : bool
            Append the units in brackets. Default True.
        latex : bool
            Use the mathtext forms. Default True; False gives ``'CH4 [ppb]'``.

        Returns
        -------
        str
            The label.

        See Also
        --------
        get_pollutant : Look one up by name.

        Examples
        --------
        >>> from lair.pollutants import get_pollutant
        >>> pm = get_pollutant("pm25")
        >>> pm.label(latex=False)
        'PM2.5 [ug/m3]'
        >>> pm.label(units=False, latex=False)
        'PM2.5'
        """
        name = self.latex if latex else self.name
        if not units:
            return name
        return f"{name} [{self.latex_units if latex else self.units}]"


def _gas(
    name: str,
    long_name: str,
    latex: str,
    units: str,
    expected_range: tuple[float, float],
    formula: str | None = None,
) -> Pollutant:
    """Make a gas: its units need no mathtext, and its formula defaults to its name."""
    return Pollutant(
        name, long_name, latex, units, units, expected_range, formula or name
    )


#: Registry of known pollutants, keyed by canonical name.
POLLUTANTS: dict[str, Pollutant] = {
    p.name: p
    for p in [
        _gas("CO2", "carbon dioxide", r"$\mathrm{CO_2}$", "ppm", (350, 1000)),
        _gas("CH4", "methane", r"$\mathrm{CH_4}$", "ppb", (1700, 5000)),
        _gas("CO", "carbon monoxide", r"$\mathrm{CO}$", "ppb", (0, 5000)),
        _gas("H2O", "water vapor", r"$\mathrm{H_2O}$", "ppm", (0, 40000)),
        _gas("O3", "ozone", r"$\mathrm{O_3}$", "ppb", (0, 200)),
        _gas("NO", "nitric oxide", r"$\mathrm{NO}$", "ppb", (0, 500)),
        _gas("NO2", "nitrogen dioxide", r"$\mathrm{NO_2}$", "ppb", (0, 200)),
        _gas("NOx", "nitrogen oxides", r"$\mathrm{NO_x}$", "ppb", (0, 700), "NO2"),
        Pollutant("PM1", "PM1", r"$\mathrm{PM_{1}}$", "ug/m3", _UG_M3, (0, 300)),
        Pollutant("PM2.5", "PM2.5", r"$\mathrm{PM_{2.5}}$", "ug/m3", _UG_M3, (0, 500)),
        Pollutant("PM4", "PM4", r"$\mathrm{PM_{4}}$", "ug/m3", _UG_M3, (0, 700)),
        Pollutant("PM10", "PM10", r"$\mathrm{PM_{10}}$", "ug/m3", _UG_M3, (0, 1000)),
        Pollutant("BC", "black carbon", r"$\mathrm{BC}$", "ng/m3", _NG_M3, (0, 30000)),
    ]
}

# Spellings that don't survive upper-casing to a canonical name
_ALIASES = {"PM25": "PM2.5", "PM2_5": "PM2.5"}
_LOOKUP = {name.upper(): name for name in POLLUTANTS} | _ALIASES


def get_pollutant(name: str) -> Pollutant:
    """
    Look up a pollutant by name, case-insensitively.

    Parameters
    ----------
    name : str
        The pollutant, e.g. ``'CH4'``, ``'nox'``, ``'PM25'``.

    Returns
    -------
    Pollutant
        Its metadata.

    Raises
    ------
    KeyError
        If the pollutant is not in :data:`POLLUTANTS`.

    See Also
    --------
    Pollutant : What it returns.
    lair.pollutants.POLLUTANTS : Every name it knows.

    Examples
    --------
    A label ignores case (:ref:`pollutant-spelling`):

    >>> from lair.pollutants import get_pollutant
    >>> get_pollutant("nox").name
    'NOx'
    >>> get_pollutant("PM25").name
    'PM2.5'
    """
    canonical = _LOOKUP.get(name.strip().upper())
    if canonical is None:
        raise KeyError(f"Unknown pollutant '{name}'. Known: {list(POLLUTANTS)}.")
    return POLLUTANTS[canonical]


def molecular_weight(pollutant: str) -> pint.Quantity:
    """
    Calculate the molecular weight of a pollutant.

    A name in :data:`POLLUTANTS` gives that pollutant's
    :attr:`Pollutant.molar_mass`, whatever its case, so NOx is
    taken as NO2, the usual reporting basis for NOx emissions. Any other
    string is read as a chemical formula, with its capitals (``'C'`` for
    Vulcan's carbon). An aerosol (``'BC'``, ``'PM2.5'``) has no formula and no
    molar mass, so it raises.

    Parameters
    ----------
    pollutant : str
        A known pollutant (``'ch4'``, ``'NOx'``) or a chemical formula
        (``'C'``).

    Returns
    -------
    pint.Quantity
        The molecular weight.

    Raises
    ------
    ValueError
        If the pollutant is an aerosol, which has no chemical formula, or the
        string is not a chemical formula.

    See Also
    --------
    Pollutant.molar_mass : The same number, for a known pollutant only.
    lair.inventories.convert_units : Converts between an amount (mol) and a mass
        with it.

    Examples
    --------
    >>> from lair.pollutants import molecular_weight
    >>> f"{molecular_weight('CH4'):.3f~P}"  # doctest: +SKIP
    '16.043 g/mol'
    >>> f"{molecular_weight('NOx'):.3f~P}"  # as NO2  # doctest: +SKIP
    '46.006 g/mol'
    """
    try:
        return get_pollutant(pollutant).molar_mass
    except KeyError:  # not a known pollutant: read it as a formula
        molmass = import_optional_dependency("molmass")
        return molmass.Formula(pollutant).mass * ureg("g/mol")

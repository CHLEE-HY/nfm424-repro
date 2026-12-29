"""Locations of inputs and outputs, and the definitions of the 19 descriptors."""

import re
from dataclasses import dataclass
from pathlib import Path

# Folders below the data folder; docs/data_format.md lists their files.
LITERATURE = "literature"
ELECTROCHEM = "electrochem"
XRD = "xrd"

# Tables that the literature part writes for the model part.
DESCRIPTOR_TABLE = "descriptors.csv"  # all layered O3 rows, missing values left empty
TRAINING_TABLE = "training.csv"  # labelled rows of Li and Na, missing values filled

# Outcome of doping against the undoped host, one column per property.
OUTCOME_COLUMNS = ("capacity", "life", "rate")
IMPROVED = "improved"
NOT_IMPROVED = "not_improved"
NOT_MENTIONED = "not_mentioned"

_NUMBER = re.compile(r"S?\d+")
_PANEL = re.compile(r"S?\d+[a-z]?")
_SUFFIX = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")


def _suffix(name: str) -> str:
    if name and not _SUFFIX.fullmatch(name):
        raise ValueError(f"not a lower-case suffix: {name!r}")
    return f"_{name}" if name else ""


def table_path(out: Path, number: str, suffix: str = "") -> Path:
    """Path of a table: `table_path(out, "S4", "learning")` is `tables/table_S4_learning.csv`."""
    if not _NUMBER.fullmatch(number):
        raise ValueError(f"not a table number: {number!r}")
    return out / "tables" / f"table_{number}{_suffix(suffix)}.csv"


def note_path(out: Path, number: str, suffix: str) -> Path:
    """Path of values given in a Supplementary Note, such as `tables/note_S2_tolerance.csv`."""
    if not _NUMBER.fullmatch(number):
        raise ValueError(f"not a note number: {number!r}")
    return out / "tables" / f"note_{number}{_suffix(suffix)}.csv"


def figure_path(out: Path, panel: str, suffix: str = "") -> Path:
    """Path of the data of a figure panel: `figure_path(out, "S12c")` is `figures/fig_S12c.csv`."""
    if not _PANEL.fullmatch(panel):
        raise ValueError(f"not a figure panel: {panel!r}")
    return out / "figures" / f"fig_{panel}{_suffix(suffix)}.csv"


def intermediate_path(out: Path, name: str) -> Path:
    """Path of a result that is neither a table nor a figure of the paper."""
    return out / "intermediate" / name


@dataclass(frozen=True)
class Descriptor:
    """One descriptor of Table 1.

    Attributes
    ----------
    key : str
        Column name in all files, D01 to D19.
    name : str
        Full name.
    symbol : str
        Abbreviation as Matplotlib text.
    unit : str
        Unit, empty for a dimensionless descriptor.
    group : str
        Block of Table 1.
    """

    key: str
    name: str
    symbol: str
    unit: str
    group: str

    @property
    def label(self) -> str:
        """Axis label: abbreviation with the unit in parentheses."""
        return f"{self.symbol} ({self.unit})" if self.unit else self.symbol


_KJ = r"kJ mol$^{-1}$"
DESCRIPTORS = {
    row[0]: Descriptor(*row)
    for row in (
        ("D01", "Ionic radius", r"$r_\mathrm{dop}$", "Å", "Dopant"),
        ("D02", "Electronegativity", r"EN$_\mathrm{dop}$", "", "Dopant"),
        ("D03", "Oxidation state", r"OS$_\mathrm{dop}$", "", "Dopant"),
        ("D04", "M–O bond energy", r"BE$_\mathrm{dop}$", _KJ, "Dopant"),
        ("D05", "d-electron count", r"$n_\mathrm{d}$", "", "Dopant"),
        ("D06", "Total dopant content", r"$x_\mathrm{dop}$", "", "Dopant"),  # fraction of TM sites
        ("D07", "Number of dopant elements", r"$N_\mathrm{dop}$", "", "Dopant"),
        ("D08", "Interlayer distance", r"$d_\mathrm{inter}$", "Å", "Host structure"),
        ("D09", "TM-layer thickness", r"$t_\mathrm{TM}$", "Å", "Host structure"),
        ("D10", "Mean TM–O distance", r"$d_\mathrm{TM–O}$", "Å", "Host structure"),
        ("D11", "c/a", r"$c/a$", "", "Host structure"),
        ("D12", "Mean TM ionic radius", r"$r_\mathrm{TM}$", "Å", "Host composition"),
        ("D13", "Mean TM electronegativity", r"EN$_\mathrm{TM}$", "", "Host composition"),
        ("D14", "Mean TM oxidation state", r"OS$_\mathrm{TM}$", "", "Host composition"),
        ("D15", "Mean TM M–O bond energy", r"BE$_\mathrm{TM}$", _KJ, "Host composition"),
        ("D16", "Alkali ionic radius", r"$r_\mathrm{A}$", "Å", "Alkali"),
        ("D17", "Alkali standard potential", r"$E^\circ_\mathrm{A}$", "V vs. SHE", "Alkali"),
        ("D18", "TM-layer / interlayer ratio", r"$t_\mathrm{TM}/d_\mathrm{inter}$", "", "Ratios"),
        ("D19", "Dopant / alkali ionic-radius ratio", r"$r_\mathrm{dop}/r_\mathrm{A}$", "",
         "Ratios"),
    )
}  # fmt: skip

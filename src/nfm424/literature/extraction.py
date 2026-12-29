"""Validate host formulas and convert reported concentrations to site fractions."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd
from pymatgen.core import Composition, Element

from nfm424.io import read_table
from nfm424.layout import IMPROVED, NOT_IMPROVED, NOT_MENTIONED, OUTCOME_COLUMNS

from .responses import responses

LI_LAYERED = {"NCM", "NCA", "LCO", "LNO", "NM"}
VERDICTS = {IMPROVED, NOT_IMPROVED}
LI_LIMIT = 1.05  # Li atoms per O2 in a conventional layered host.
PPM_PER_WEIGHT_PERCENT = 10_000
FAMILIES = [
    "NCM",
    "NCA",
    "LCO",
    "LNO",
    "NM",
    "LMR",
    "LMO",
    "LNMO",
    "LFP",
    "LMFP",
    "LMP",
    "LCP",
    "LVP",
    "DRX",
    "other",
    "NFM",
]
SITES = {"LMO": 2, "LNMO": 2, "LVP": 2}
ELEMENTS = {
    "NCA": ({"Ni", "Co", "Al"}, {"Mn"}),
    "LCO": ({"Co"}, set()),
    "LNO": ({"Ni"}, set()),
    "NM": ({"Ni", "Mn"}, {"Co"}),
    "LMO": ({"Mn"}, set()),
    "LNMO": ({"Ni", "Mn"}, set()),
    "LFP": ({"Fe", "P"}, set()),
    "LMFP": ({"Mn", "Fe", "P"}, set()),
    "LMP": ({"Mn", "P"}, set()),
    "LCP": ({"Co", "P"}, set()),
    "LVP": ({"V", "P"}, set()),
}
STRUCT_LI = {
    "layered O3": "O3",
    "layered Li-rich": "Li-rich",
    "spinel": "spinel",
    "olivine": "olivine",
    "NASICON": "NASICON",
    "disordered rocksalt": "disordered rocksalt",
    "other": "other",
    "unknown": "unknown",
}
STACKS = {"O3", "P2", "P3", "mixed"}
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
TAG = re.compile("<[^>]+>")


def clean(s: object) -> str:
    """Strip markup and collapse whitespace."""
    return re.sub("\\s+", " ", TAG.sub("", str(s))).strip() if isinstance(s, str) else ""


def clean_formula(f: object) -> str | None:
    """Normalize a formula without inferring unreported stoichiometry."""
    f = re.sub("\\s+", "", clean(f).translate(SUB))
    return f or None


def parse(formula: str | None) -> Composition | None:
    """Parse integer fractions and return a composition if available."""
    if not formula:
        return None
    try:
        return Composition(
            re.sub("(\\d+)/(\\d+)", lambda m: f"{int(m[1]) / int(m[2]):.6f}", formula)
        )
    except Exception:
        return None


def mass(formula: str | None) -> float | None:
    """Return formula mass in g/mol, or None for an unresolved formula."""
    c = parse(formula)
    try:
        return float(c.weight) if c else None
    except AttributeError:
        return None


def host_ok(family: str, host: str | None) -> bool:
    """Check required host elements and the lithium content per oxygen pair."""
    if host and "Li2MnO3" in host:
        return family == "LMR"
    c = parse(host)
    if c is None:
        return host is None or ("Na" if family == "NFM" else "Li") in host
    d = c.get_el_amt_dict()
    if family == "NFM":
        return {"Na", "Fe", "Mn"} <= d.keys()
    if "Li" not in d:
        return False
    oxide = "O" in d and (not d.keys() & {"P", "Si", "S", "B", "V"})
    li = d["Li"] * 2 / d["O"] if oxide else None
    if family == "NCM":
        return {"Ni", "Co", "Mn"} <= d.keys() and ("O" not in d or d["Li"] * 2 / d["O"] <= LI_LIMIT)
    if {"Ni", "Co", "Mn"} <= d.keys() and oxide and (li <= LI_LIMIT):
        return False
    if family == "LMR":
        return li is None or li > LI_LIMIT
    if family in ("NCA", "LCO", "LNO", "NM") and li and (li > LI_LIMIT):
        return False
    need, forbid = ELEMENTS.get(family, (set(), set()))
    return need <= d.keys() and (not forbid & d.keys())


def symbol(s: str | None) -> str | None:
    """Extract a valid element symbol from the reported dopant."""
    m = re.match("\\s*([A-Z][a-z]?)", str(s or ""))
    return m[1] if m and Element.is_valid_symbol(m[1]) else None


def to_mol(
    v: float | None,
    unit: str | None,
    el: str | None,
    comp: str | None,
    host_mass: float | None,
    sites: int = 1,
) -> float | None:
    """Convert a reported dose to mol% per transition-metal site.

    Parameters
    ----------
    v, unit
        Reported value and unit (x, mol%, at%, %, wt% or ppm).
    el, comp
        Dopant element and optional precursor formula.
    host_mass, sites
        Formula mass in g/mol and number of transition-metal sites.
    """
    if v is None or unit is None or el is None or (v <= 0):
        return None
    k, m = (1.0, None)
    if comp:
        try:
            c = Composition(comp)
            k, m = (c.get_el_amt_dict().get(el, 0.0), c.weight)
        except Exception:
            k, m = (0.0, None)
        if not k:
            return None
    if unit == "x":
        return 100 * v / sites if v < sites else None
    if unit in ("mol%", "at%", "%"):
        return v * k if v * k < 100 else None
    if unit in ("wt%", "ppm") and host_mass:
        w = v if unit == "wt%" else v / PPM_PER_WEIGHT_PERCENT
        if w >= 100:
            return None
        m = m or Element(el).atomic_mass
        return 100 * (w / m * k) / ((100 - w) / host_mass * sites)
    return None


def _three_significant_digits(v: float) -> float:
    return float(f"{v:.3g}")


def amounts(d: dict, host_mass: float | None, sites: int) -> list[float]:
    """Return the selected amount or the unique tested amounts in mol%."""
    a = to_mol(d.get("amount"), d.get("unit"), d["el"], d.get("compound"), host_mass, sites)
    if a is not None:
        return [_three_significant_digits(a)]
    t = (
        to_mol(x, d.get("unit"), d["el"], d.get("compound"), host_mass, sites)
        for x in d.get("tested") or []
    )
    return sorted({_three_significant_digits(x) for x in t if x is not None})


def content(dopants: list[dict], host_mass: float | None, sites: int) -> str | float | None:
    """Format reported amounts in mol% while preserving multi-dose series."""
    cells = []
    for d in dopants:
        t = amounts(d, host_mass, sites) if d["el"] else []
        if t:
            cells.append((d["el"], t[0] if len(t) == 1 else "/".join(f"{x:g}" for x in t)))
    if not cells:
        return None
    if len(dopants) == 1:
        return cells[0][1]
    return " + ".join((f"{el} {v:g}" if isinstance(v, float) else f"{el} {v}" for el, v in cells))


def default_hosts(properties: Path) -> dict[str, str]:
    """Return representative formulas for mass conversion only."""
    return read_table(properties / "mass_defaults.csv").set_index("family").formula.to_dict()


def make_row(
    pid: str, alkali: str, family: str, structure: str, host: str | None, m: dict, defaults: dict
) -> dict:
    """Construct a sample record with its separate outcome labels and mol% amounts."""
    sites = SITES.get(family, 1)
    host_mass = mass(host) or mass(defaults.get(family))
    dopants, seen = ([], set())
    for d in m.get("dopants") or []:
        el = symbol(d.get("element"))
        key = el or clean(d.get("element"))
        if key and key not in seen:
            seen.add(key)
            dopants.append({**d, "el": el, "name": key})
    row = {
        "id": pid,
        "alkali": alkali,
        "family": family,
        "structure": structure,
        "host_formula": host or "",
        "dopant": " + ".join(d["name"] for d in dopants) or "-",
        "dopant_mol_pct": content(dopants, host_mass, sites) if dopants else None,
        "amount_text": " | ".join(
            dict.fromkeys(clean(d.get("amount_text")) for d in dopants if d.get("amount_text"))
        )
        or None,
        "_dopants": [
            (
                d["name"],
                d["el"],
                doses[0] if len(doses := amounts(d, host_mass, sites)) == 1 else None,
            )
            for d in dopants
        ],
    }
    for ax in OUTCOME_COLUMNS:
        v = (m[ax] if m.get(ax) in VERDICTS else NOT_MENTIONED) if dopants else "-"
        row[ax] = v
        row[f"{ax}_evidence"] = clean(m.get(f"{ax}_evidence")) or None if v in VERDICTS else None
    return row


def nfm_structure(got: dict[tuple[str, str], str]) -> Callable[[str, str], str]:
    """Resolve stacking by paper and host, then by an unambiguous paper label."""
    norm = {(pid, "".join(str(h).split()).lower()): st for (pid, h), st in got.items()}
    by_id: dict[str, set[str]] = {}
    for (pid, _), st in got.items():
        by_id.setdefault(pid, set()).add(st)

    def find(pid: str, host: str) -> str:
        st = got.get((pid, host)) or norm.get((pid, "".join(host.split()).lower()))
        if st is None and len(by_id.get(pid, ())) == 1:
            st = next(iter(by_id[pid]))
        return st if st in STACKS else "unknown"

    return find


def rows_for(
    pid: str, p: dict, defaults: dict, nfm_struct: Callable | None = None
) -> Iterator[dict]:
    """Yield NCM or NFM materials with site-normalized amounts in mol%."""
    mats = [m for m in p.get("materials") or [] if m.get("family") in ("NCM", "NFM")]
    if not mats and p.get("family") in ("NCM", "NFM"):
        mats = [{"family": p["family"], "host_formula": None, "dopants": []}]
    for m in mats:
        host = clean_formula(m.get("host_formula"))
        if not host_ok(m["family"], host):
            continue
        if m["family"] == "NCM":
            yield make_row(pid, "Li", "NCM", "O3", host, m, defaults)
        else:
            st = nfm_struct(pid, host or "") if nfm_struct else "unknown"
            yield make_row(pid, "Na", "NFM", st, host, m, defaults)


def rows_for_li(pid: str, p: dict, defaults: dict) -> Iterator[dict]:
    """Yield materials from the complementary lithium extraction."""
    for m in p.get("materials") or []:
        family = m.get("family")
        host = clean_formula(m.get("host_formula"))
        if family in FAMILIES and host_ok(family, host):
            yield make_row(
                pid, "Li", family, STRUCT_LI.get(m.get("structure"), ""), host, m, defaults
            )


COLS = [
    "id",
    "doi",
    "title",
    "year",
    "alkali",
    "family",
    "structure",
    "host_formula",
    "dopant",
    "dopant_mol_pct",
    "capacity",
    "life",
    "rate",
    "amount_text",
    "capacity_evidence",
    "life_evidence",
    "rate_evidence",
]


def build_table(
    root: Path, index: pd.DataFrame, model: str
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """Build the O3 sample table in family, year and paper order.

    Returns
    -------
    tuple
        O3 rows, all extracted rows and the two counts of returned paper IDs.
        Each row retains per-element amounts in mol% for descriptor calculation.
    """
    have, have_li = (responses(root, stage, model) for stage in ("pass1", "pass2_li"))
    find = nfm_structure(responses(root, "stacking", model))
    defaults = default_hosts(root / "properties")
    rows = []
    for pid in index["id"]:
        if pid in have:
            rows.extend(rows_for(pid, have[pid], defaults, find))
        if pid in have_li:
            rows.extend(rows_for_li(pid, have_li[pid], defaults))
    full = pd.DataFrame(rows).join(index.set_index("id")[["doi", "title", "year"]], on="id")
    keep = (full.alkali == "Na") | full.family.isin(LI_LAYERED)
    df = full.loc[keep & full.structure.eq("O3")].copy()
    df["title"] = df.title.map(clean)
    df["year"] = df.year.astype("Int64")
    df["_order"] = df.family.map({family: i for i, family in enumerate(FAMILIES)})
    layered = df.sort_values(["_order", "year", "id"], kind="stable").drop(columns="_order")
    return layered.reset_index(drop=True), full, len(have), len(have_li)

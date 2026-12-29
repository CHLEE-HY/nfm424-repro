"""Compute ionic, compositional and interpolated structural descriptors."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element, Lattice, Species, Structure
from scipy.interpolate import LinearNDInterpolator

from nfm424.io import read_table
from nfm424.layout import DESCRIPTORS, LITERATURE

from .extraction import COLS, parse

# Experimental reference tables supply valence and spin, CRC M-O bond
# dissociation energy at 298 K and CRC potentials versus SHE.
OX: dict[str, tuple[int, str]] = {}
BOND: dict[str, float] = {}
E0: dict[str, float] = {}


def load_properties(data: Path) -> None:
    """Load elemental properties from the local literature release.

    Parameters
    ----------
    data : Path
        Input root with literature/properties. Energies are in kJ/mol and
        standard reduction potentials in V relative to SHE.
    """
    tab = data / LITERATURE / "properties"
    oxidation = read_table(tab / "oxidation_states.csv")
    bonds = read_table(tab / "mo_bond_energy.csv")
    potentials = read_table(tab / "alkali.csv")
    OX.clear()
    OX.update(
        {
            r.element: (int(r.oxidation_state), r.spin if isinstance(r.spin, str) else "")
            for r in oxidation.itertuples()
        }
    )
    BOND.clear()
    BOND.update(bonds.dropna(subset=["D298_kJmol"]).set_index("element").D298_kJmol.to_dict())
    E0.clear()
    E0.update(potentials.set_index("element").standard_potential_V_vs_SHE.to_dict())


# Formal charge constraints and the order used to allocate mixed valence.
ANIONS = {"O": -2, "F": -1, "Cl": -1, "Br": -1, "S": -2, "Se": -2, "N": -3, "C": -4}
POLY = {"P": 5, "Si": 4, "B": 3}
ALKALI_SITE = {"Li": {"Li", "Na", "K", "Rb", "Cs"}, "Na": {"Na", "K", "Rb", "Cs"}}
START = {"Ni": 2, "Co": 3, "Fe": 3, "Mn": 4, "V": 3}
RAISE = [("Ni", 3), ("Ni", 4), ("Co", 4), ("Fe", 4), ("V", 4), ("V", 5)]
LOWER = [("Mn", 3), ("Fe", 2), ("Co", 2), ("Mn", 2), ("V", 2)]
SPIN = {
    ("Ni", 3): "Low Spin",
    ("Ni", 4): "Low Spin",
    ("Co", 3): "Low Spin",
    ("Co", 2): "High Spin",
    ("Co", 4): "High Spin",
    ("Mn", 3): "High Spin",
    ("Mn", 2): "High Spin",
    ("Fe", 3): "High Spin",
    ("Fe", 2): "High Spin",
}
N_LAYERS = {"O3": 3, "P2": 2, "P3": 3}
NAMES = {code: code for code in DESCRIPTORS}
# Match the precision of the material descriptors used to train the classifiers.
ROUND_COLUMNS = [key for key in NAMES if key not in {"D06", "D07", "D17"}]
OXYGEN_SEARCH_A = 3.0
OCTAHEDRAL_NEIGHBORS = 6


def radius(el: str, ox: int) -> float | None:
    """Read the six-coordinate Shannon ionic radius in angstroms from pymatgen."""
    sp = Species(el, ox)
    for spin in dict.fromkeys([SPIN.get((el, ox), ""), "", "High Spin", "Low Spin"]):
        try:
            return float(sp.get_shannon_radius(cn="VI", spin=spin, radius_type="ionic"))
        except Exception:
            continue
    return None


def d_electrons(el: str, ox: int) -> int:
    """Estimate the d-electron count from the periodic group and formal charge."""
    e = Element(el)
    if e.is_lanthanoid or e.is_actinoid:
        return 0
    if 3 <= e.group <= 12:
        return max(e.group - ox, 0)
    return 10 if 13 <= e.group <= 16 and e.row >= 4 else 0


def mixed(v: float) -> list[tuple[int, float]]:
    """Decompose an average formal charge into adjacent integer valences and fractions."""
    n = math.floor(v + 1e-09)
    f = v - n
    return [(n, 1 - f)] + ([(n + 1, f)] if f > 1e-09 else [])


def ion_avg(el: str, v: float, fn: Callable) -> float | None:
    """Weight an ionic property by the fraction of each integer valence."""
    vals = [(w, fn(el, n)) for n, w in mixed(v)]
    return None if any((x is None for _, x in vals)) else sum((w * x for w, x in vals))


def dopant_desc(dopants: list[tuple[str, str | None, float | None]]) -> dict:
    """Calculate dopant descriptors from (name, element, mol%) tuples.

    Returns
    -------
    dict
        D01 in angstroms, D04 in kJ/mol and D06 as a site fraction. The
        other descriptors are dimensionless. Unknown values remain absent.
    """
    known = [(el, mol) for _, el, mol in dopants if el]
    if not dopants:
        return {"D06": 0.0, "D07": 0}
    out = {"D07": len(known)}
    if known and all((mol is not None for _, mol in known)):
        out["D06"] = round(sum((mol for _, mol in known)) / 100, 5)
    cat = [(el, mol) for el, mol in known if el in OX and OX[el][0] > 0]
    if not cat:
        return out
    w = [mol for _, mol in cat] if all((mol and mol > 0 for _, mol in cat)) else [1.0] * len(cat)

    def avg(fn):
        pairs = [(wi, fn(el)) for wi, (el, _) in zip(w, cat, strict=False)]
        pairs = [(wi, v) for wi, v in pairs if v is not None]
        s = sum((wi for wi, _ in pairs))
        return sum((wi * v for wi, v in pairs)) / s if s else None

    out.update(
        {
            "D01": avg(lambda e: radius(e, OX[e][0])),
            "D02": avg(lambda e: Element(e).X),
            "D03": avg(lambda e: OX[e][0]),
            "D04": avg(lambda e: BOND.get(e)),
            "D05": avg(lambda e: d_electrons(e, OX[e][0])),
        }
    )
    return out


def host_sites(formula: str, alkali: str) -> tuple[float, dict[str, float], float] | None:
    """Return alkali per metal site, normalized metal fractions and mean charge."""
    c = parse(formula)
    if c is None:
        return None
    d = c.get_el_amt_dict()
    if not all(Element.is_valid_symbol(e) for e in d):
        return None
    site = ALKALI_SITE[alkali]
    tm = {e: v for e, v in d.items() if e not in site and e not in ANIONS and (e not in POLY)}
    s = sum(tm.values())
    if s <= 0 or alkali not in d:
        return None
    q = (
        sum((-ANIONS[e] * v for e, v in d.items() if e in ANIONS))
        - sum((v for e, v in d.items() if e in site))
        - sum((POLY[e] * v for e, v in d.items() if e in POLY))
    ) / s
    return (d[alkali] / s, {e: v / s for e, v in sorted(tm.items())}, q)


def balance(tm: dict[str, float], q: float) -> dict[str, float] | None:
    """Distribute charge over the metals or return None if charge balance fails."""
    if any(e not in START and e not in OX for e in tm):
        return None
    ox = {e: float(START.get(e, OX.get(e, (0,))[0])) for e in tm}
    delta = q - sum(tm[e] * ox[e] for e in tm)
    for el, lim in RAISE if delta > 0 else LOWER:
        if abs(delta) < 1e-09 or el not in tm:
            continue
        cap = (lim - ox[el]) * tm[el]
        take = min(delta, cap) if delta > 0 else max(delta, cap)
        if take * delta > 0:
            ox[el] += take / tm[el]
            delta -= take
    return ox if abs(delta) < 1e-06 else None


def host_desc(tm: dict[str, float], ox: dict[str, float] | None) -> dict:
    """Compute host averages with radii in angstroms and bond energies in kJ/mol."""
    out = {"D13": sum((v * Element(e).X for e, v in tm.items()))}
    if ox:
        r = [ion_avg(e, ox[e], radius) for e in tm]
        if None not in r:
            out["D12"] = sum((v * ri for v, ri in zip(tm.values(), r, strict=False)))
        out["D14"] = sum((v * ox[e] for e, v in tm.items()))
    if all(e in BOND for e in tm):
        out["D15"] = sum((v * BOND[e] for e, v in tm.items()))
    return out


AXES = {
    "Li-O3": ("Ni", "Co", "Mn"),
    "Na-O3": ("Ni", "Fe", "Mn"),
    "Na-P2": ("Ni", "Fe", "Mn"),
    "Na-P3": ("Ni", "Fe", "Mn"),
}


def coords(tm: dict[str, float], fam: str) -> np.ndarray | None:
    """Project metal fractions onto the first two independent ternary coordinates."""
    v = np.array([tm.get(e, 0.0) for e in AXES[fam]])
    return v[:2] / v.sum() if v.sum() > 0 else None


class Anchors:
    """Interpolate a and c (angstroms) and oxygen z over reference compositions.

    Use the nearest reference outside the interpolation domain.
    """

    def __init__(self, df: pd.DataFrame, fam: str) -> None:
        self.fam = fam
        self.names = df["formula"].tolist()
        self.p = np.array(
            [coords({e: r[e] for e in ("Ni", "Co", "Mn", "Fe")}, fam) for _, r in df.iterrows()]
        )
        self.v = df[["a", "c", "O_z"]].to_numpy(float)
        self.mean = self.p.mean(0)
        u, s, vt = (
            np.linalg.svd(self.p - self.mean) if len(self.p) > 1 else (None, np.zeros(1), None)
        )
        self.rank = int((s > 1e-06).sum())
        if self.rank == 2:
            self.lin = LinearNDInterpolator(self.p, self.v)
        elif self.rank == 1:
            self.u = vt[0]
            self.t = (self.p - self.mean) @ self.u

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, str]:
        """Return interpolated lattice parameters and the selection method."""
        if self.rank == 2:
            y = self.lin(x[None, :])[0]
            if not np.isnan(y).any():
                return (y, "interpolated")
        elif self.rank == 1:
            t = (x - self.mean) @ self.u
            off = np.linalg.norm(x - self.mean - t * self.u)
            if off <= 0.05 and self.t.min() - 1e-09 <= t <= self.t.max() + 1e-09:
                o = np.argsort(self.t)
                return (
                    np.array([np.interp(t, self.t[o], self.v[o, k]) for k in range(3)]),
                    "interpolated",
                )
        k = int(np.argmin(np.linalg.norm(self.p - x, axis=1)))
        return (self.v[k], f"nearest {self.names[k]}")


def make_structure(
    stack: str, alk: str, x: float, tm: dict[str, float], a: float, c: float, z: float
) -> Structure:
    """Make a layered structure from lattice lengths in angstroms and fractional z."""
    lat = Lattice.hexagonal(a, c)
    tm_comp = Composition(tm)
    occ = {alk: min(x, 1.0)}
    if stack == "O3":
        return Structure.from_spacegroup(
            "R-3m", lat, [tm_comp, occ, "O"], [[0, 0, 0], [0, 0, 0.5], [0, 0, z]]
        )
    return Structure.from_spacegroup(
        "P6_3/mmc", lat, [tm_comp, "O", occ], [[0, 0, 0], [1 / 3, 2 / 3, z], [2 / 3, 1 / 3, 0.25]]
    )


def layer_geometry(s: Structure, stack: str) -> dict:
    """Return oxygen-plane spacings and metal-oxygen distances in angstroms and c/a."""
    c, a = (s.lattice.c, s.lattice.a)
    kind = []
    for site in s:
        els = {sp.symbol for sp in site.species}
        kind.append("O" if els == {"O"} else "AL" if els <= {"Li", "Na", "K"} else "TM")
    z = s.frac_coords[:, 2] % 1 * c
    planes = sorted({round(h, 4) for h, k in zip(z, kind, strict=False) if k == "O"})
    planes.append(planes[0] + c)
    cat = [(h, k) for h, k in zip(z, kind, strict=False) if k != "O"]
    gaps = {"AL": [], "TM": []}
    for z0, z1 in zip(planes[:-1], planes[1:], strict=False):
        inside = {k for h, k in cat if z0 < h < z1 or z0 < h + c < z1}
        for k in inside:
            gaps[k].append(z1 - z0)
    tmo = [
        np.mean(
            sorted(
                nb.nn_distance
                for nb in s.get_neighbors(site, OXYGEN_SEARCH_A)
                if {sp.symbol for sp in nb.species} == {"O"}
            )[:OCTAHEDRAL_NEIGHBORS]
        )
        for site, k in zip(s, kind, strict=False)
        if k == "TM"
    ]
    return {
        "D08": float(np.mean(gaps["AL"])),
        "D09": float(np.mean(gaps["TM"])),
        "D10": float(np.mean(tmo)),
        "D11": c * 3 / N_LAYERS[stack] / a,
    }


def struct_key(fam: str, x: float, tm: dict[str, float]) -> str:
    """Group hosts by alkali loading and normalized transition-metal composition."""
    return f"{fam}_x{x:.3f}_" + "".join((f"{e}{v:.4f}" for e, v in tm.items()))


def calculate(data: Path, df: pd.DataFrame) -> pd.DataFrame:
    """Calculate D01-D19, retaining missing values for untreated observations.

    Parameters
    ----------
    data : Path
        Release root. Lattice constants are in angstroms and oxygen z is fractional.
    df : pandas.DataFrame
        Extracted O3 materials with per-element amounts in mol%.

    Returns
    -------
    pandas.DataFrame
        Original fields, structural family, descriptor columns and cation symbols.
    """
    load_properties(data)
    anchors = read_table(data / LITERATURE / "properties/anchors.csv")
    interp = {fam: Anchors(g.reset_index(drop=True), fam) for fam, g in anchors.groupby("family")}
    rows, jobs = ([], {})
    for alk, host, dopants in zip(df["alkali"], df["host_formula"], df["_dopants"], strict=True):
        rec = dopant_desc(dopants)
        rec["D16"] = radius(alk, 1)
        rec["D17"] = E0[alk]
        hs = host_sites(host, alk) if host != "" else None
        stack = "O3"
        label = f"{alk}-{stack}"
        if hs:
            x, tm, q = hs
            rec.update(host_desc(tm, balance(tm, q)))
            fam = f"{alk}-{stack}"
            if stack and fam in interp and (coords(tm, fam) is not None):
                key = struct_key(fam, x, tm)
                if key not in jobs:
                    (a, c, z), _ = interp[fam](coords(tm, fam))
                    cell = make_structure(stack, alk, x, tm, a, c, z)
                    jobs[key] = layer_geometry(cell, stack)
                rec["_key"] = key
        rec["calculated_structure"] = label if "_key" in rec else ""
        rows.append(rec)
    for rec in rows:
        if "_key" in rec:
            rec.update(jobs[rec.pop("_key")])
            rec["D18"] = rec["D09"] / rec["D08"]
        if rec.get("D01") is not None and rec.get("D16"):
            rec["D19"] = rec["D01"] / rec["D16"]
    desc = pd.DataFrame(rows, index=df.index)
    out = df[COLS].copy()
    out["calculated_structure"] = desc["calculated_structure"]
    out = out.join(desc.reindex(columns=list(NAMES)))
    out[ROUND_COLUMNS] = out[ROUND_COLUMNS].astype(float).round(4)
    out["cations"] = df["_dopants"].map(
        lambda ds: " ".join(sorted({e for _, e, _ in ds if e in OX and OX[e][0] > 0}))
    )
    return out

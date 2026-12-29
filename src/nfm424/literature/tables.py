"""Descriptor distributions, reference counts and literature selection statistics."""

from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Element

from nfm424.io import read_table
from nfm424.layout import DESCRIPTORS
from nfm424.model.settings import DOPANT

from . import descriptors as chemistry
from .extraction import FAMILIES, LI_LAYERED, LI_LIMIT
from .responses import WORD_INITIAL

ANIONS = {"F", "Cl", "Br", "S", "Se", "N", "C"}
CITATIONS = {
    "c_papers": "All Na papers",
    "na_doped_papers": "Na papers with a doped sample",
    "c_nondop": "Na papers without a doped sample",
    "c_norefs": "No available reference list",
    "c_norefs_dop": "No list among papers with a doped sample",
    "c_norefs_non": "No list among papers without a doped sample",
    "c_refs": "Papers with an available reference list",
    "citation_min": "Minimum number of Li layered oxide references",
    "c_li": "Papers meeting the minimum",
    "c_li_pct": "Papers meeting the minimum among those with lists",
}


def ranges(df: pd.DataFrame, percentiles: list[float]) -> pd.DataFrame:
    """Report the two percentiles among doped rows with observed values.

    Units follow the descriptor definitions. D06 is a site fraction.
    """
    rows = []
    for key, desc in DESCRIPTORS.items():
        for alk in ("Li", "Na"):
            observed = df.loc[df.alkali.eq(alk) & df.dopant.ne("-"), key].dropna()
            lo, hi = np.percentile(observed, percentiles) if len(observed) else (np.nan, np.nan)
            rows.append((key, desc.group, desc.name, desc.unit, alk, lo, hi))
    return pd.DataFrame(
        rows, columns=["descriptor", "group", "name", "unit", "alkali", "low", "high"]
    )


def reference_counts(stats: dict) -> pd.DataFrame:
    """Report numbers of papers, a reference count threshold and a percentage."""
    units = {"citation_min": "references", "c_li_pct": "%"}
    return pd.DataFrame(
        [(k, v, units.get(k, "papers"), stats[k]) for k, v in CITATIONS.items()],
        columns=["quantity", "definition", "unit", "value"],
    )


def _reason(dopants: list[tuple]) -> str:
    if all(element in ANIONS or name == "halogen" for name, element, _ in dopants):
        return "anion"
    symbols = [e for _, e, _ in dopants]
    if not any(symbols):
        return "noel"
    if all(e in ANIONS for e in symbols if e):
        return "mixed"
    return "noprop"


def selection(
    index: pd.DataFrame,
    full: pd.DataFrame,
    df: pd.DataFrame,
    doped: pd.DataFrame,
    train: pd.DataFrame,
    first: int,
) -> pd.DataFrame:
    """Describe Table S2 populations with one entry per distinct quantity.

    Parameters
    ----------
    index, full, df
        Available abstracts, extracted materials and O3 materials.
    doped, train
        Doped O3 materials before selection and the labelled training rows.
    first
        Count of unique papers with a response in the first extraction.
    """
    texts = index.title.fillna("") + " " + index.abstract.fillna("")
    word_count = index.loc[texts.str.contains(WORD_INITIAL), "id"].nunique()
    sodium = full.loc[full.alkali.eq("Na"), "structure"].value_counts()
    removed = doped.outcome.notna() & doped[DOPANT[:5]].isna().any(axis=1)
    reasons = df.loc[df.dopant.ne("-"), "_dopants"].reset_index(drop=True)[removed].map(_reason)
    families = len(FAMILIES) - 1  # NFM is the only sodium family in the extraction.
    metrics = [
        ("pass1", "First extraction responses", "papers", first),
        ("pass2_initial", "Titles or abstracts with a word starting in li", "papers", word_count),
        ("li_families", "Li families considered", "families", families),
        (
            "li_families_excluded",
            "Li families outside the target group",
            "families",
            families - len(LI_LAYERED),
        ),
        (
            "non_o3",
            "Rows outside O3 in the selected Li families",
            "rows",
            (full.family.isin(LI_LAYERED) & full.structure.ne("O3")).sum(),
        ),
        ("li_max", "Li screening limit", "Li per O2", LI_LIMIT),
    ]
    for alk in ("Li", "Na"):
        key = alk.lower()
        subset = df.loc[df.alkali.eq(alk)]
        treated = doped.loc[doped.alkali.eq(alk)]
        metrics.extend(
            [
                (
                    "rows_all_" + key,
                    f"{alk} before O3 selection",
                    "rows",
                    full.alkali.eq(alk).sum(),
                ),
                (key + "_rows", f"{alk} O3 materials", "rows", len(subset)),
                (key + "_papers", f"{alk} O3 papers", "papers", subset.id.nunique()),
                (key + "_doped", f"{alk} doped materials", "rows", len(treated)),
                (
                    key + "_doped_papers",
                    f"{alk} papers with doping",
                    "papers",
                    treated.id.nunique(),
                ),
                (
                    key + "_verdict",
                    f"{alk} materials with outcomes",
                    "rows",
                    treated.outcome.notna().sum(),
                ),
                ("train_" + key, f"{alk} training set", "rows", train.alkali.eq(alk).sum()),
            ]
        )
    for label, category in [
        ("o3", "O3"),
        ("p2", "P2"),
        ("p3", "P3"),
        ("mixed", "mixed"),
        ("unk", "unknown"),
    ]:
        metrics.append(("na_" + label, f"Na stacking, {category}", "rows", sodium.get(category, 0)))
    metrics.append(("rm", "Excluded labelled materials", "rows", removed.sum()))
    for flag, name in [
        ("anion", "Anion only"),
        ("noel", "No resolved element"),
        ("noprop", "Unavailable dopant properties"),
        ("mixed", "Anion and unresolved element"),
    ]:
        if flag != "mixed" or reasons.eq(flag).any():
            metrics.append(("rm_" + flag, name, "rows", reasons.eq(flag).sum()))
    return pd.DataFrame(metrics, columns=["quantity", "definition", "unit", "value"])


def structural_panels(root: Path, hosts: dict) -> dict[str, pd.DataFrame]:
    """Compute layer lengths, ionic radii, ratios and elemental properties.

    Returns
    -------
    dict
        Panel tables with lengths in angstroms, mass in g/mol and potentials in V vs SHE.
    """
    anchors = read_table(root / "properties/anchors.csv")
    layers, ions, elements = [], [], []
    mg = chemistry.radius("Mg", 2)
    for alk, host in (("Li", "NCM811"), ("Na", "NFM424")):
        ion = chemistry.radius(alk, 1)
        # Reference formulas can list the same metals in a different order.
        _, composition, _ = chemistry.host_sites(hosts[host], alk)
        mask = anchors.family.eq(f"{alk}-O3")
        for element in ("Ni", "Mn", "Co", "Fe"):
            mask &= np.isclose(anchors[element], composition.get(element, 0))
        rows = anchors.loc[mask]
        if len(rows) == 1:
            ref = rows.iloc[0]
            period = ref.c / chemistry.N_LAYERS["O3"]
            slab = 2 * ref.c * (1 / 3 - ref.O_z)
            gap = period - slab
            ratio = slab / gap
        else:
            slab = gap = ratio = np.nan
        layers.append((host, slab, gap, ratio, ion))
        ions.append((alk, mg, ion, mg / ion))
        elements.append((alk, chemistry.E0[alk], float(Element(alk).atomic_mass)))
    geometry = pd.DataFrame(layers, columns=["host", "slab_A", "gap_A", "ratio", "radius_A"])
    return {
        "1d": geometry,
        "1e": pd.DataFrame(elements, columns=["alkali", "potential_V_vs_SHE", "mass_g_mol"]),
        "S2a": geometry.drop(columns="radius_A"),
        "S2b": pd.DataFrame(ions, columns=["alkali", "metal_A", "ion_A", "ratio"]),
    }

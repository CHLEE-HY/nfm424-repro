"""Count explanatory properties per paper and rebuild the host-to-outcome flows."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Element

from nfm424.io import read_json, read_table, require
from nfm424.layout import IMPROVED, NOT_IMPROVED

from .extraction import parse
from .vocabulary import dop_tokens, explainers, quantities

GEO = {"D08", "D09", "D10", "D11", "D18"}
DESC = {"D01", "D02", "D03", "D04", "D05", "D06", "D07", "D19", "GEO", "HOST"}
PROC = {
    "Surface coating",
    "Dopant spatial distribution",
    "Particle architecture",
    "Synthesis conditions",
}


def groups(n: str) -> list[str]:
    """Merge structure and host composition terms for paper counts."""
    k = quantities(n) - PROC - {"Defect / formation energy (DFT)", "Site occupancy"}
    g = {"GEO" if q in GEO else "HOST" if q == "D12–D15" else q for q in k}
    return sorted(g) or ["other: " + n.lower()]


def read_graphs(root: Path) -> dict[str, dict]:
    """Index relation triples by paper identifier."""
    with gzip.open(require(root / "graphs/papers.jsonl.gz"), "rt", encoding="utf-8") as stream:
        return {g["id"]: g for g in map(json.loads, stream)}


def property_nodes(root: Path, d: pd.DataFrame, graphs: dict, hops: int) -> pd.DataFrame:
    """Select material properties and retain one record per paper and quantity."""
    info = d.groupby("id").agg(
        alkali=("alkali", "first"),
        dopant=("dopant", lambda s: " + ".join(sorted({t for v in s for t in dop_tokens(v)}))),
    )
    nodes = pd.DataFrame(explainers(graphs, info, hops))
    unclassified = read_json(root / "graphs/term_labels.json")
    labels = read_json(root / "graphs/property_labels.json")
    if nodes.empty:
        return pd.DataFrame(columns=["id", "grp"])

    def is_property(name):
        hits = quantities(name)
        candidate = bool(hits - PROC) if hits else unclassified[name]["cls"] == "PROPERTY"
        return candidate and labels[name] == "SAMPLE_PROPERTY"

    nodes["property"] = nodes.node.map(is_property)
    props = nodes[nodes["property"]].copy()
    props["grp"] = props.node.map(groups)
    return props.explode("grp")[["id", "grp"]].drop_duplicates()


def rank_factors(pairs: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Rank factors by unique papers and estimate bootstrap rank stability.

    Returns
    -------
    tuple
        Counts of papers and the percentage of replicates whose leading groups
        all correspond to descriptors at each configured rank cutoff.
    """
    rank = pairs.groupby("grp").id.nunique().sort_values(ascending=False)
    by = pairs.groupby("id").grp.apply(list)
    ids = by.index.values
    rng = np.random.default_rng(cfg["seed"])
    ks = []
    for _ in range(cfg["bootstrap"]):
        counts = pd.Series([g for i in rng.choice(ids, len(ids)) for g in by[i]]).value_counts()
        ks.append(next((i for i, g in enumerate(counts.index) if g not in DESC), len(counts)))
    named = rank[rank.index.isin(DESC)]
    other = rank[~rank.index.isin(DESC)]
    displayed = named.to_dict()
    if len(other):
        displayed["other max"] = int(other.max())
    counts = pd.DataFrame(displayed.items(), columns=["property", "papers"])
    coverage = int(pairs.loc[pairs.grp.isin(DESC), "id"].nunique())
    summary = dict(
        papers=len(ids),
        covered=coverage,
        groups=len(rank),
        recurring_groups=int((rank >= cfg["min_papers"]).sum()),
        bootstrap=cfg["bootstrap"],
        coverage_pct={
            str(n): 100 * float((np.array(ks) >= n).mean()) if len(ids) else None
            for n in cfg["rank_cutoffs"]
        },
    )
    return counts, summary


def ni_frac(s: str, fam: str) -> float:
    """Compute the Ni fraction on the metal sublattice, treating LNO as pure Ni."""
    if fam == "LNO":
        return 1.0
    c = parse(s) if isinstance(s, str) else None
    if c is None:
        return np.nan
    metals = {e: v for e, v in c.get_el_amt_dict().items() if e not in ("Li", "Na", "O", "F")}
    return metals.get("Ni", 0) / sum(metals.values()) if metals else np.nan


def flows(train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Count training row–element pairs and the reported outcomes of each pair."""
    tr = (
        train.assign(
            ni=[ni_frac(h, f) for h, f in zip(train["host_formula"], train["family"], strict=True)]
        )
        .dropna(subset=["ni"])
        .copy()
    )
    lo, hi = cfg["ni_bins"]
    tr["nib"] = np.select(
        [tr["alkali"] == "Na", tr["family"] == "LCO", tr.ni >= hi, tr.ni >= lo, tr.ni > 0],
        ["Na (NFM)", "LCO", f"Ni ≥ {hi}", f"Ni {lo}–{hi}", f"Ni < {lo}"],
        default="Ni-free",
    )
    pairs, labels = [], []
    axes = [("capacity", "Capacity"), ("life", "Cycle life"), ("rate", "Rate")]
    for _, r in tr.iterrows():
        for el in map(str.strip, r["dopant"].split("+")):
            if not Element.is_valid_symbol(el):
                continue
            pairs.append((r.nib, r["alkali"], el))
            for col, name in axes:
                if r[col] in (IMPROVED, NOT_IMPROVED):
                    labels.append((el, name, int(r[col] == IMPROVED)))
    left = pd.DataFrame(pairs, columns=["nib", "alk", "el"])
    right = pd.DataFrame(labels, columns=["el", "prop", "v"])
    keep = cfg["elements"]
    for frame in (left, right):
        frame["node"] = frame.el.where(frame.el.isin(keep), "Other")
    links = [("host", h, e, n) for (h, e), n in left.groupby(["nib", "node"]).size().items()]
    for (e, metric, yes), n in right.groupby(["node", "prop", "v"]).size().items():
        links.append(("verdict", e, metric + (" +" if yes else " -"), n))
    return pd.DataFrame(links, columns=["stage", "source", "destination", "count"])


def examples(root: Path, graphs: dict) -> pd.DataFrame:
    """Return each example path and its direction in the source graph."""
    records = []
    for row in read_table(root / "graphs/examples.csv", dtype={"id": str}).itertuples():
        links = {tuple(edge) for edge in graphs[row.id]["relations"]}
        first = (row.dop_node, row.p1, row.node)
        if not row.dop_is_subject:
            first = first[::-1]
        second = tuple(row.triple2.split(" | "))
        records.append(
            (
                row.id,
                row.alkali,
                row.dopant,
                row.q,
                row.effect,
                " | ".join(first),
                " | ".join(second),
                first in links and second in links,
            )
        )
    return pd.DataFrame(
        records,
        columns=[
            "paper",
            "alkali",
            "element",
            "descriptor",
            "effect",
            "first",
            "second",
            "confirmed",
        ],
    )

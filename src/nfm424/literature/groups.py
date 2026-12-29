"""Composition groups, publication years and dopant counts."""

import pandas as pd

from nfm424.layout import IMPROVED, NOT_IMPROVED

from .descriptors import host_sites


def papers_per_year(df: pd.DataFrame, alk: str, first_year: int) -> dict:
    """Count unique papers by calendar year, pooling early years in the first bin."""
    d = df[df["alkali"] == alk].dropna(subset=["year"])
    y = d["year"].astype(int).clip(lower=first_year)
    allp = d.assign(y=y).groupby("y")["id"].nunique()
    dop = d[d["dopant"] != "-"].assign(y=y).groupby("y")["id"].nunique()
    last = int(df["year"].max())
    xs = list(range(first_year, last + 1))
    return {
        "year": xs,
        f"{alk}_all": allp.reindex(xs, fill_value=0).to_numpy(),
        f"{alk}_dop": dop.reindex(xs, fill_value=0).to_numpy(),
    }


E_AXES = [
    ("capacity", "Capacity"),
    ("life", "Cycle life"),
    ("rate", "Rate capability"),
]


def label_supply(df: pd.DataFrame) -> pd.DataFrame:
    """Count positive and negative outcomes in sample rows, excluding unreported outcomes."""
    rows = []
    for alk in ("Li", "Na"):
        d = df.loc[df.alkali == alk]
        for col, name in E_AXES:
            rows.append((f"{alk} {name}", d[col].eq(IMPROVED).sum(), d[col].eq(NOT_IMPROVED).sum()))
    return pd.DataFrame(rows, columns=["target", "improved", "negative"])


def dopant_counts(df: pd.DataFrame) -> dict:
    """Count unique paper and element pairs by alkali."""
    doped = df[df["dopant"] != "-"]
    counts = {}
    for alk in ("Li", "Na"):
        d = doped[doped["alkali"] == alk]
        records = zip(d["id"], d["_dopants"], strict=True)
        pairs = {(pid, el) for pid, ds in records for _, el, _ in ds if el}
        counts[alk] = pd.Series([el for _, el in sorted(pairs)]).value_counts().to_dict()
    return counts


LI_ALIAS = {
    "LiCoO2": "LCO",
    "LiNiO2": "LNO",
    "LiNi0.8Co0.1Mn0.1O2": "NCM811",
    "LiNi0.6Co0.2Mn0.2O2": "NCM622",
    "LiNi0.5Co0.2Mn0.3O2": "NCM523",
    "LiNi1/3Co1/3Mn1/3O2": "NCM111",
    "LiNi0.8Co0.15Al0.05O2": "NCA",
}


def li_group(formula: str | None) -> str:
    """Group lithium host formulas by rounded metal fractions."""
    r = host_sites(formula, "Li") if formula else None
    if r is None:
        return "Not given"
    tm = {e: round(v * 100) / 100 for e, v in r[1].items()}
    order = [e for e in ("Ni", "Co", "Mn", "Al") if tm.get(e)] + sorted(
        e for e in tm if e not in ("Ni", "Co", "Mn", "Al") and tm[e]
    )
    name = (
        "Li"
        + "".join(
            e + ("" if tm[e] == 1 else "1/3" if tm[e] == 0.33 else f"{tm[e]:g}") for e in order
        )
        + "O2"
    )
    return f"{name} ({LI_ALIAS[name]})" if name in LI_ALIAS else name


def nfm_group(formula: str | None) -> str:
    """Group sodium host formulas by alkali loading and metal fractions."""
    r = host_sites(formula, "Na") if formula else None
    if r is None:
        return "Not given"
    x, tm, _ = r
    if 1 - sum(tm.get(e, 0) for e in ("Ni", "Fe", "Mn")) > 0.02:
        return "Other NFM"
    na = {1.0: "Na", 2 / 3: "Na2/3"}.get(round(x * 6) / 6)
    frac = {0.35: "1/3"}
    parts = [(e, round(tm.get(e, 0) * 20) / 20) for e in ("Ni", "Fe", "Mn")]
    if na is None:
        return "Other NFM"
    name = na + "".join((f"{e}{frac.get(v, f'{v:g}')}" for e, v in parts if v)) + "O2"
    return {
        "NaNi1/3Fe1/3Mn1/3O2": name + " (NFM111)",
        "NaNi0.4Fe0.2Mn0.4O2": name + " (NFM424)",
        "NaNi0.25Fe0.5Mn0.25O2": name + " (NFM255025)",
    }.get(name, name)


def composition(df: pd.DataFrame, alkali: str, config: dict) -> pd.DataFrame:
    """Count doped rows by host and element, retaining ties in order of appearance."""
    material = df.loc[(df.alkali == alkali) & (df.dopant != "-")]
    labels = material.host_formula.map(li_group if alkali == "Li" else nfm_group)
    top = (
        labels.value_counts()
        .drop(["Other NFM", "Not given"], errors="ignore")
        .head(config["host_limits"][alkali])
    )
    rows = [("host", h, n) for h, n in top.items()]
    rows.append(("host", "Other", (~labels.isin([*top.index, "Not given"])).sum()))
    rows.append(("host", "Not given", labels.eq("Not given").sum()))
    elements = [e for ds in material["_dopants"] for e in sorted({e for _, e, _ in ds if e})]
    counts = pd.Series(elements).value_counts()
    rows.extend(("dopant", e, n) for e, n in counts.head(config["dopant_limit"]).items())
    return pd.DataFrame(rows, columns=["kind", "name", "rows"])

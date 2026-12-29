"""Transfer the Li model to reference compositions for Figure 5."""

from pathlib import Path

import numpy as np
import pandas as pd

from nfm424.layout import IMPROVED, NOT_IMPROVED
from nfm424.literature.descriptors import host_sites

from .design import base_rows, objective, sodium_host
from .screening import Screen
from .settings import HOST, Settings

# Match nominal compositions at the precision of the tabulated descriptors.
COMPOSITION_DIGITS = 4


def _key(formula: str) -> tuple | None:
    if not isinstance(formula, str) or not formula.startswith("Li"):
        return None
    try:
        sites = host_sites(formula, "Li")
    except (ValueError, KeyError, TypeError):
        return None
    if sites is None:
        return None
    x, tm, _ = sites
    return round(x, COMPOSITION_DIGITS), tuple(
        sorted((e, round(v, COMPOSITION_DIGITS)) for e, v in tm.items())
    )


def host_scores(data: Path, rows: pd.DataFrame, result: Screen, cfg: Settings) -> pd.DataFrame:
    """Average each feasible ion's grid maximum by valence and host.

    Feasibility is fixed on the Na target. Each host replaces the host
    descriptors and the denominator of the dopant-to-alkali radius ratio.
    """
    keys = rows.host_formula.map(_key)
    ions = result.feasible
    high = ions.D03.eq(4).to_numpy()
    grid = np.tile(cfg.search.grid, (len(ions), 1))
    scores = []
    for name, formula in cfg.hosts.items():
        if formula.startswith("Na"):
            host = sodium_host(data, formula)
        else:
            key = _key(formula)
            matches = (
                rows.loc[keys.map(lambda k, key=key: k == key), HOST].dropna().drop_duplicates()
            )
            if matches.empty:
                continue
            if len(matches) > 1:
                raise ValueError(
                    f"Multiple descriptor vectors for {formula}. See docs/data_format.md"
                )
            host = matches.iloc[0].to_dict()
        best = objective(result.ensemble, base_rows(ions, host), grid).max(axis=1)
        scores.append(
            dict(
                host=name,
                EN=host["D13"],
                high=float(best[high].mean()) if high.any() else np.nan,
                low=float(best[~high].mean()) if (~high).any() else np.nan,
            )
        )
    return pd.DataFrame(scores).sort_values("EN", kind="stable")


def ncm_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Return single-dopant NCM samples with known compositions and charges 2 to 4."""
    return frame.loc[
        frame.D07.round().eq(1)
        & frame.family.eq("NCM")
        & frame.host_formula.notna()
        & frame.D03.round().isin([2, 3, 4])
    ]


def composition_points(frame: pd.DataFrame, hosts: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Pair mean Pauling electronegativity and Mn fraction for the capacity subset."""
    ncm = ncm_rows(frame)
    points = set()
    for sample in ncm.loc[ncm.capacity.isin([IMPROVED, NOT_IMPROVED])].itertuples():
        mn = host_sites(sample.host_formula, "Li")[1].get("Mn", 0)
        points.add((round(sample.D13, COMPOSITION_DIGITS), round(mn, COMPOSITION_DIGITS)))
    rows = [("NCM", en, mn) for en, mn in sorted(points)]
    for name, formula in cfg.hosts.items():
        if formula.startswith("Na"):
            en = hosts.loc[hosts.host == name, "EN"].iloc[0]
            rows.append((name, en, host_sites(formula, "Na")[1].get("Mn", 0)))
    return pd.DataFrame(rows, columns=["host", "EN", "Mn"])

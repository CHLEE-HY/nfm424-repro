"""Candidate construction, substitution constraints and concentration search."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from nfm424.io import read_table
from nfm424.layout import LITERATURE
from nfm424.literature import descriptors as chemistry

from .settings import DOPANT, FEATURES, HOST, HOST_ELEMENTS, PERCENT, Settings

# Host valences used for isovalent substitution in the O3 target.
SITES = {1: "Na⁺", 2: "Ni²⁺", 3: "Fe³⁺", 4: "Mn⁴⁺"}
RULES = ["valence", "radius", "no_Co"]
DOSE = FEATURES.index("D06")


def sodium_host(data: Path, formula: str) -> dict[str, float]:
    """Build an O3 Na host vector by interpolation of structural anchors.

    Distances and radii are in angstroms, D15 in kJ/mol and D17 in V vs. SHE.
    """
    x, tm, q = chemistry.host_sites(formula, "Na")
    host = chemistry.host_desc(tm, chemistry.balance(tm, q))
    family = "Na-O3"
    anchors = read_table(data / LITERATURE / "properties" / "anchors.csv")
    interpolate = chemistry.Anchors(
        anchors.loc[anchors.family.eq(family)].reset_index(drop=True), family
    )
    (a, c, z), _ = interpolate(chemistry.coords(tm, family))
    crystal = chemistry.make_structure("O3", "Na", x, tm, a, c, z)
    host.update(chemistry.layer_geometry(crystal, "O3"))
    host.update(
        D16=chemistry.radius("Na", 1), D17=chemistry.E0["Na"], D18=host["D09"] / host["D08"]
    )
    return host


def site_of(charge: int, radius: float, tm: float, sodium: float) -> str:
    """Assign a site by valence and relative radius mismatch (all radii in angstroms)."""
    if charge == 2 and abs(radius / sodium - 1) < abs(radius / tm - 1):
        return SITES[1]
    return SITES.get(charge, "-")


def candidates(rows: pd.DataFrame, host: dict[str, float], cfg: Settings) -> pd.DataFrame:
    """Form the Li literature candidate set and evaluate each crystal-chemical rule.

    The radius tolerance is relative to the mean radius of the assigned layer.
    Candidates with no site use the transition-metal radius for this separate test.
    """
    symbols = {e for group in rows.loc[rows.alkali == "Li", "ions"] for e in group}
    records = []
    for e in sorted(symbols - HOST_ELEMENTS):
        features = chemistry.dopant_desc([(e, e, 1.0)])
        if any(pd.isna(features.get(d)) for d in DOPANT[:5]):
            continue
        radius = features["D01"]
        site = site_of(chemistry.OX[e][0], radius, host["D12"], host["D16"])
        layer = host["D16"] if site == SITES[1] else host["D12"]
        records.append(
            dict(
                element=e,
                **features,
                D19=radius / host["D16"],
                site=site,
                valence=site != "-",
                radius=abs(radius / layer - 1) <= cfg.search.radius_tolerance,
                no_Co=not (cfg.search.exclude_cobalt and e == "Co"),
            )
        )
    if not records:
        raise ValueError("No Li candidate has complete ion descriptors. See docs/data_format.md")
    frame = pd.DataFrame(records)
    frame["feasible"] = frame[RULES].all(axis=1)
    return frame


def base_rows(ions: pd.DataFrame, host: dict[str, float]) -> np.ndarray:
    """Combine candidate properties with the host and leave D06 free for optimization."""
    features = ions.copy()
    features["D06"] = 0.0
    features["D19"] = features.D01 / host["D16"]
    for field in HOST:
        features[field] = host[field]
    return features[FEATURES].to_numpy(float)


def objective(model: BaseEstimator, base: np.ndarray, x_mol_pct: np.ndarray) -> np.ndarray:
    """Predict positive-label scores on a candidate by concentration grid (mol%)."""
    matrix = np.repeat(base, x_mol_pct.shape[1], axis=0)
    matrix[:, DOSE] = x_mol_pct.ravel() / PERCENT
    return model.predict_proba(matrix)[:, 1].reshape(x_mol_pct.shape)


def swarm(
    model: BaseEstimator, base: np.ndarray, feasible: np.ndarray, cfg: Settings
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize each candidate independently using global-best particle swarms.

    Returns
    -------
    numpy.ndarray, numpy.ndarray
        Concentration (mol%) and constrained score. Infeasible compositions
        receive a zero fitness. The first location wins tied scores.
    """
    search = cfg.search
    lo, hi = search.x_mol_pct
    speed = search.velocity_fraction * (hi - lo)
    rng = np.random.default_rng(cfg.seed)
    position = rng.uniform(lo, hi, (len(base), search.particles))
    velocity = np.zeros_like(position)
    row = np.arange(len(base))

    def fitness(x: np.ndarray) -> np.ndarray:
        return np.where(feasible[:, None], objective(model, base, x), 0.0)

    personal, values = position.copy(), fitness(position)
    best, score = personal[row, values.argmax(axis=1)], values.max(axis=1)
    for _ in range(search.iterations):
        velocity = np.clip(
            search.inertia * velocity
            + search.cognitive * rng.random(position.shape) * (personal - position)
            + search.social * rng.random(position.shape) * (best[:, None] - position),
            -speed,
            speed,
        )
        position = position + velocity
        velocity[(position < lo) | (position > hi)] = 0
        position = np.clip(position, lo, hi)
        current = fitness(position)
        improved = current > values
        personal[improved] = position[improved]
        values[improved] = current[improved]
        improved = values.max(axis=1) > score
        best[improved] = personal[row, values.argmax(axis=1)][improved]
        score[improved] = values.max(axis=1)[improved]
    return best, score

"""Optimize ensemble scores and decompose single-model and mean predictions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from shap import TreeExplainer
from sklearn.base import BaseEstimator

from .classifiers import fit
from .design import DOSE, base_rows, objective, swarm
from .samples import Sample
from .settings import FEATURES, PERCENT, TREE, Settings


@dataclass(frozen=True)
class Ensemble:
    """Equally weighted classifiers, with the reference seed last."""

    members: list[BaseEstimator]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return mean class probabilities, preserving the class order of each member."""
        return np.mean([model.predict_proba(x) for model in self.members], axis=0)


@dataclass(frozen=True)
class Screen:
    """Constrained scores and TreeSHAP contributions in log odds.

    The candidate table is indexed by element. The two SHAP matrices for
    candidates include feasible elements only, in the same relative order.
    """

    ions: pd.DataFrame
    curves: np.ndarray
    ensemble: Ensemble
    training_effects: np.ndarray
    query: np.ndarray
    query_effects: np.ndarray
    effects: pd.DataFrame
    split: float

    @property
    def feasible(self) -> pd.DataFrame:
        """Candidates satisfying all conditions in the target."""
        return self.ions.loc[self.ions.feasible]


def split_gain(nodes: pd.DataFrame, feature: str) -> pd.Series:
    """Sum training gain for each distinct split of a descriptor over all trees."""
    name = f"f{FEATURES.index(feature)}"
    return nodes.loc[nodes.Feature == name].groupby("Split").Gain.sum().sort_values(ascending=False)


def screen(
    li: Sample,
    pooled: Sample,
    candidates: pd.DataFrame,
    host: dict[str, float],
    depth: int,
    cfg: Settings,
) -> Screen:
    """Fit the Li ensemble and maximize P over dopant content in mol%.

    P* is the constrained particle-swarm score. For TreeSHAP the first
    concentration attaining the highest grid score is used. The reference
    member and the ensemble have separate maximizing concentrations.
    """
    x, y = li.x, li.y
    models = [fit(TREE, depth, x, y, cfg, seed) for seed in cfg.seeds]
    ensemble = Ensemble(models)
    base = base_rows(candidates, host)
    feasible = candidates.feasible.to_numpy()
    if not feasible.any():
        raise ValueError("No candidate passes all three substitution conditions")
    grid = cfg.search.grid
    query_grid = np.tile(grid, (len(base), 1))
    seed_scores = np.stack([objective(m, base, query_grid) for m in models])
    curves = seed_scores.mean(axis=0)
    content, score = swarm(ensemble, base, feasible, cfg)
    optimum = grid[curves.argmax(axis=1)]
    ions = candidates.set_index("element").copy()
    ions["unconstrained"] = curves.max(axis=1).astype(float)
    ions["constrained"] = score.astype(float)
    # The experimental comparison lists candidates in pooled-model order.
    reference = fit(TREE, depth, pooled.x, pooled.y, cfg)
    _, pooled_score = swarm(reference, base, feasible, cfg)
    ions["pooled_reference"] = pooled_score.astype(float)
    ions["selected"] = score > cfg.search.threshold
    ions["grid_mol_pct"] = np.where(feasible, optimum, np.nan)
    ions["swarm_mol_pct"] = np.where(feasible, content, np.nan)
    ions["D06"] = ions.grid_mol_pct / PERCENT
    for field, value in host.items():
        ions[field] = value

    def query(mol_pct: np.ndarray) -> np.ndarray:
        matrix = base[feasible].copy()
        matrix[:, DOSE] = mol_pct[feasible] / PERCENT
        return matrix

    combined = query(optimum)
    single = query(grid[seed_scores[-1].argmax(axis=1)])
    shap = np.stack([TreeExplainer(m).shap_values(combined) for m in models]).mean(axis=0)
    effects = pd.DataFrame(shap.astype(float), index=ions.index[feasible], columns=FEATURES)
    explainer = TreeExplainer(models[-1])
    nodes = models[-1].get_booster().trees_to_dataframe()
    gain = split_gain(nodes, "D13")
    return Screen(
        ions,
        curves,
        ensemble,
        explainer.shap_values(x),
        single,
        explainer.shap_values(single).astype(float),
        effects,
        gain.idxmax() if len(gain) else np.nan,
    )


def score_grid(result: Screen, cfg: Settings) -> pd.DataFrame:
    """Scores by feasible element and mol%, with the low-mean-score interval.

    The interval spans concentrations in the search window whose mean lies
    below the midpoint of its global minimum and the upper endpoint score.
    """
    grid = cfg.search.grid
    curves = result.curves[result.ions.feasible.to_numpy()]
    scores = pd.DataFrame(curves.T.astype(float), columns=result.feasible.index)
    scores.insert(0, "mol_pct", grid)
    scores["mean_P"] = curves.mean(axis=0).astype(float)
    # Preserve both single-precision reductions of the same Li ensemble.
    order = np.argsort(-result.feasible.pooled_reference.to_numpy(), kind="stable")
    experimental = curves[order].mean(axis=0)
    scores["mean_P_experiment"] = experimental.astype(float)
    lower, upper = cfg.search.low_score_search
    middle = (experimental.min() + experimental[np.abs(grid - upper).argmin()]) / 2
    scores["low_score"] = scores.mol_pct.between(lower, upper) & (experimental < middle)
    return scores

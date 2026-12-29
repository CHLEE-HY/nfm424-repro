"""TreeSHAP contributions for Figures 4, S7, S8 and S9, in log odds."""

import numpy as np
import pandas as pd

from .samples import Sample
from .screening import Screen
from .settings import FEATURES, Settings

DISPLAYED_EFFECTS = 7
COMPARISON = ["D03", "D04", "D05", "D01", "D13"]
DEPENDENCE = {
    "D03": ["D03"],
    "D13": ["D12", "D13", "D14", "D15"],
    "D04": ["D04"],
    "D01": ["D01", "D19"],
}
CHARGE_JITTER = 0.16
SWARM_JITTER = 0.25
COLOR_PERCENTILES = (5, 95)


def candidate_effects(result: Screen) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract leading ensemble contributions and candidate properties at optimal content."""
    effects = result.effects
    top = effects.abs().mean().nlargest(DISPLAYED_EFFECTS).index
    ranked = result.feasible.sort_values("constrained", ascending=False, kind="stable")
    matrix = effects.loc[ranked.index, COMPARISON].copy()
    matrix["P_star"] = ranked.constrained
    matrix["site"] = ranked.site
    for code in COMPARISON:
        matrix[f"{code}_raw"] = ranked[code]
    return effects.loc[ranked.index, top].reset_index(), matrix.reset_index()


def dependence(li: Sample, result: Screen, cfg: Settings) -> pd.DataFrame:
    """Sum selected terms for each dependence plot using the reference model only."""
    frames = []
    for code, terms in DEPENDENCE.items():
        cols = [FEATURES.index(k) for k in terms]
        for label, inputs, effects in (
            ("training", li.x, result.training_effects),
            ("candidate", result.query, result.query_effects),
        ):
            x = inputs[:, FEATURES.index(code)]
            plotted = x.copy()
            training = label == "training"
            if training and code == "D03":
                plotted += np.random.default_rng(cfg.seed).uniform(
                    -CHARGE_JITTER, CHARGE_JITTER, len(x)
                )
            frames.append(
                pd.DataFrame(
                    dict(
                        feature=code,
                        terms="+".join(terms),
                        source=label,
                        point=np.arange(len(x)) if training else result.feasible.index,
                        low_EN=inputs[:, FEATURES.index("D13")] < result.split,
                        x=x,
                        plot_x=plotted,
                        shap=effects[:, cols].sum(axis=1),
                    )
                )
            )
    return pd.concat(frames, ignore_index=True)


def feature_swarm(li: Sample, result: Screen, cfg: Settings) -> pd.DataFrame:
    """Rank features by mean absolute effect and scale each color range separately."""
    x = li.x
    sv = result.training_effects
    rng = np.random.default_rng(cfg.seed)
    frames = []
    order = sorted(range(len(FEATURES)), key=lambda j: -np.abs(sv[:, j]).mean())
    for rank, j in enumerate(order):
        values = x[:, j]
        lo, hi = np.percentile(values, COLOR_PERCENTILES)
        if hi <= lo:
            lo, hi = values.min(), values.max()
        color = np.clip((values - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(values), 0.5)
        frames.append(
            pd.DataFrame(
                dict(
                    feature=FEATURES[j],
                    value=values,
                    shap=sv[:, j],
                    color=color,
                    mean_absolute=np.abs(sv[:, j]).mean(),
                    preview_y=rank + rng.uniform(-SWARM_JITTER, SWARM_JITTER, len(x)),
                )
            )
        )
    return pd.concat(frames, ignore_index=True)

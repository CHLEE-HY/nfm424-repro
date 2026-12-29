"""Main model figures, classifier comparisons and substitution conditions."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from nfm424.layout import DESCRIPTORS
from nfm424.plotting import (
    ALKALI_COLORS,
    DOUBLE_COLUMN,
    GREY,
    INK,
    save_figure,
    subplots,
)

from .design import RULES
from .settings import Settings

BLUE, ORANGE = ALKALI_COLORS["Li"], ALKALI_COLORS["Na"]


def _frequency(frame: pd.DataFrame, threshold: float) -> Figure:
    fig, (a, b) = subplots(1, 2, width=DOUBLE_COLUMN, height=3, sharey=True)
    pos = np.arange(len(frame))
    for alkali, offset in [("Li", -0.19), ("Na", 0.19)]:
        bars = a.barh(
            pos + offset, frame[alkali], height=0.34, color=ALKALI_COLORS[alkali], label=alkali
        )
        a.bar_label(bars, padding=2, fontsize=6)
    a.margins(x=0.16)
    a.set_yticks(pos, frame.element)
    a.invert_yaxis()
    a.set_xlabel("Literature rows")
    a.legend()
    b.axvline(threshold, color=GREY, ls="--")
    for flag, label, color in [(True, "Selected", BLUE), (False, "Control", ORANGE)]:
        mask = frame.selected.eq(flag)
        b.scatter(frame.loc[mask, "P_star"], pos[mask], s=24, c=color, label=label)
    b.set(xlim=(0, 1), xlabel="Constrained score P*")
    b.legend(loc="lower right")
    return fig


def _curve(frame: pd.DataFrame) -> Figure:
    fig, ax = subplots(width=4.6)
    ax.plot(frame.mol_pct, frame.mean_P, color=BLUE)
    low = frame.loc[frame.shaded]
    if not low.empty:
        ax.axvspan(
            low.mol_pct.min(),
            low.mol_pct.max(),
            alpha=0.16,
            color=ORANGE,
            label="Low-score interval",
        )
    tested = frame.loc[frame.tested]
    ax.scatter(tested.mol_pct, tested.mean_P, c=ORANGE, s=24, zorder=3, label="Tested content")
    ax.set(xlabel="Dopant content (mol%)", ylabel="Mean P across feasible dopants")
    ax.legend()
    return fig


def _effects(frame: pd.DataFrame) -> Figure:
    data = frame.set_index("element")
    fig, (a, b) = subplots(1, 2, width=DOUBLE_COLUMN, height=3.1, width_ratios=[1, 1.3])
    mean = data.abs().mean().sort_values()
    a.barh(np.arange(len(mean)), mean, color=BLUE)
    a.set_yticks(np.arange(len(mean)), [DESCRIPTORS[k].symbol for k in mean.index])
    a.set_xlabel("Mean absolute SHAP (log odds)")
    code = mean.index[-1]
    values = data[code].sort_values()
    b.axhline(0, color=GREY, lw=0.7)
    b.bar(values.index, values, color=np.where(values >= 0, BLUE, ORANGE))
    b.tick_params(axis="x", labelrotation=55)
    b.set_ylabel(f"{DESCRIPTORS[code].symbol} SHAP (log odds)")
    return fig


def _composition(frame: pd.DataFrame, split: float) -> Figure:
    fig, ax = subplots(width=4.3, height=2.9)
    if np.isfinite(split):
        ax.axvline(split, color=GREY, ls="--", label="Tree split")
    for host, group in frame.groupby("host", sort=False):
        is_li = host == "NCM"
        ax.scatter(
            group.EN,
            group.Mn,
            color=BLUE if is_li else ORANGE,
            s=22 if is_li else 35,
            marker="o" if is_li else "D",
            label=host if is_li else None,
        )
        if not is_li:
            for row in group.itertuples():
                ax.annotate(
                    host,
                    (row.EN, row.Mn),
                    xytext=(0, 9) if row.Mn == frame.Mn.max() else (0, -13),
                    ha="center",
                    textcoords="offset points",
                    fontsize=7,
                )
    ax.set(xlabel="Mean TM electronegativity (Pauling)", ylabel="Mn fraction of TM sites")
    ax.margins(x=0.14, y=0.2)
    ax.legend()
    return fig


def _transfer(frame: pd.DataFrame, threshold: float) -> Figure:
    fig, ax = subplots(width=DOUBLE_COLUMN, height=3)
    pos = np.arange(len(frame))
    ax.axhline(threshold, ls="--", color=GREY)
    ax.vlines(pos, frame.low, frame.high, color=GREY)
    ax.plot(pos, frame.high, "o-", color=BLUE, label="4+")
    ax.plot(pos, frame.low, "s-", color=ORANGE, label="2+ or 3+")
    ax.set_xticks(pos, [f"{h}\n{en:.3f}" for h, en in zip(frame.host, frame.EN, strict=True)])
    ax.set(
        xlabel="Host and mean TM electronegativity (Pauling)", ylabel="Group mean P*", ylim=(0, 1)
    )
    ax.legend(ncols=2)
    return fig


def _validation(frame: pd.DataFrame) -> Figure:
    groups = frame.drop_duplicates("model")
    fig, ax = subplots(width=5, height=max(1.9, 0.36 * len(groups) + 0.65))
    labels = {"all": "All descriptors", "dop": "Dopant descriptors"}
    for i, row in enumerate(groups.itertuples()):
        points = frame.loc[frame.model == row.model, "auc"]
        ax.scatter(points, np.full(len(points), i), s=14, c=BLUE, alpha=0.5)
        ax.errorbar(row.mean, i, xerr=row.sd, fmt="D", color=INK, capsize=3)
    ax.set_yticks(range(len(groups)), [labels.get(k, k) for k in groups.model])
    ax.invert_yaxis()
    ax.margins(y=0.22)
    ax.set_xlabel("Held-out AUC (repeats and mean ± SD)")
    return fig


def _scores(frame: pd.DataFrame, threshold: float) -> Figure:
    fig, ax = subplots(width=DOUBLE_COLUMN, height=2.7)
    x = np.arange(len(frame))
    ax.scatter(
        x, frame.unconstrained, facecolors="none", edgecolors=GREY, s=27, label="Grid maximum"
    )
    for mask, color, label, mark in [
        (frame.feasible, BLUE, "Feasible", "o"),
        (~frame.feasible, ORANGE, "Excluded", "x"),
    ]:
        ax.scatter(x[mask], frame.constrained[mask], color=color, label=label, s=13, marker=mark)
    ax.axhline(threshold, color=GREY, ls="--")
    ax.set_xticks(x, frame.element, rotation=90)
    ax.set(xlim=(-0.6, len(x) - 0.4), ylim=(-0.05, 1.06), ylabel="Score")
    ax.legend(ncols=3, loc="upper right")
    return fig


def _conditions(frame: pd.DataFrame) -> Figure:
    from matplotlib.colors import ListedColormap

    fig, ax = subplots(width=DOUBLE_COLUMN, height=1.5)
    ax.imshow(
        frame[RULES].to_numpy().T,
        aspect="auto",
        cmap=ListedColormap([ORANGE, BLUE]),
        vmin=0,
        vmax=1,
        interpolation="none",
    )
    ax.set_xticks(range(len(frame)), frame.element, rotation=90)
    ax.set_yticks(range(len(RULES)), ["1  Valence", "2  Radius", "3  Co-free"])
    for i, rule in enumerate(RULES):
        for j in np.flatnonzero(~frame[rule]):
            ax.text(j, i, "×", ha="center", va="center", color="white")
    ax.set_title("Substitution conditions (× indicates failure)")
    return fig


def render(
    panels: dict[str, pd.DataFrame],
    out: Path,
    cfg: Settings,
    split: float,
    baseline: float,
    paired: tuple[float, float, float],
) -> None:
    """Write each panel and its source data using the shared journal style.

    The split is on the Pauling scale. The baseline is a fraction. The paired
    estimate and confidence limits are differences of unitless ROC AUCs.
    """
    from .supplement import dependence, matrix, no_gain, outcome_auc, outcome_share, swarm

    threshold = cfg.search.threshold
    plots = {
        "4a": lambda df: _frequency(df, threshold),
        "4b": _curve,
        "4c": _effects,
        "5a": lambda df: _composition(df, split),
        "5b": lambda df: _transfer(df, threshold),
        "S3a": _validation,
        "S3b": _validation,
        "S5a": lambda df: _scores(df, threshold),
        "S5b": _conditions,
        "S6a": lambda df: outcome_share(df, baseline),
        "S6b": lambda df: outcome_auc(df, paired),
        "S7a": lambda df: matrix(df, threshold),
        "S8a": no_gain,
        "S8b": dependence,
        "S9a": swarm,
    }
    for label, draw in plots.items():
        frame = panels["fig_" + label]
        save_figure(draw(frame), frame, out, label)

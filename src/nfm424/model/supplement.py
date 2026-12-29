"""Reported outcomes and interpretable effects for Figures S6 to S9."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from nfm424.layout import DESCRIPTORS
from nfm424.plotting import ALKALI_COLORS, DOUBLE_COLUMN, GREY, INK, subplots

from .outcomes import MIN_INTERVAL_ROWS, POINT_AREAS
from .settings import PERCENT

BLUE, ORANGE = ALKALI_COLORS["Li"], ALKALI_COLORS["Na"]


def outcome_share(frame: pd.DataFrame, baseline: float) -> Figure:
    """Draw reported improvement (%) and Wilson intervals versus frequency."""
    fig, ax = subplots(width=5.5, height=3.4)
    ax.axhline(baseline * PERCENT, ls="--", color=GREY, label="All single dopants")
    interval = frame.feasible & frame.single.ge(MIN_INTERVAL_ROWS)
    rows = frame.loc[interval]
    ax.vlines(rows.position, rows.lower, rows.upper, color=GREY, lw=0.8)
    for mask, label, fill, edge in [
        (~frame.feasible, "Excluded", GREY, GREY),
        (frame.feasible & ~frame.selected, "Other feasible", "white", BLUE),
        (frame.selected, "Selected", ORANGE, ORANGE),
    ]:
        subset = frame.loc[mask]
        sizes = [
            POINT_AREAS[r.feasible][int(r.single >= MIN_INTERVAL_ROWS)] for r in subset.itertuples()
        ]
        ax.scatter(
            subset.position,
            subset.share,
            facecolors=fill,
            edgecolors=edge,
            label=label,
            s=sizes,
            zorder=3,
        )
    ax.set(
        xscale="log", xlabel="Li literature rows", ylabel="Reported improvement (%)", ylim=(-4, 105)
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncols=4)
    return fig


def outcome_auc(frame: pd.DataFrame, paired: tuple[float, float, float]) -> Figure:
    """Plot held-out AUC with paper-level bootstrap intervals."""
    fig, ax = subplots(width=4.6, height=2.4)
    y = np.arange(len(frame))
    ax.axvline(0.5, ls="--", color=GREY)
    ax.hlines(y, frame.lower, frame.upper, color=INK)
    ax.scatter(frame.auc, y, color=BLUE, s=22, zorder=3)
    ax.set_yticks(y, frame.score)
    ax.set(xlabel="Held-out AUC (95% CI)", xlim=(0, 1), ylim=(-0.6, len(frame) - 0.4))
    if np.isfinite(paired).all():
        diff, lo, hi = paired
        ax.set_title(f"Model minus share {diff:.3f} [{lo:.3f}, {hi:.3f}]")
    return fig


def matrix(frame: pd.DataFrame, threshold: float) -> Figure:
    """Show SHAP effects (log odds) alongside the constrained score P*."""
    from .effects import COMPARISON

    fig, (a, b) = subplots(
        1,
        2,
        width=DOUBLE_COLUMN,
        height=max(2.7, 0.2 * len(frame) + 1.2),
        sharey=True,
        width_ratios=[2, 1],
    )
    values = frame[COMPARISON].to_numpy()
    limit = np.max(np.abs(values)) or 1
    image = a.imshow(values, cmap="RdBu_r", aspect="auto", vmin=-limit, vmax=limit)
    a.set_yticks(range(len(frame)), frame.element)
    a.set_xticks(range(len(COMPARISON)), [DESCRIPTORS[k].symbol for k in COMPARISON])
    for i, j in np.ndindex(values.shape):
        a.text(
            j,
            i,
            f"{values[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=6.5,
            color="white" if abs(values[i, j]) > 0.6 * limit else INK,
        )
    fig.colorbar(
        image,
        ax=a,
        orientation="horizontal",
        label="SHAP at optimal content (log odds)",
        shrink=0.8,
        aspect=35,
    )
    b.axvline(threshold, ls="--", color=GREY)
    b.scatter(
        frame.P_star, np.arange(len(frame)), c=np.where(frame.P_star > threshold, BLUE, ORANGE)
    )
    b.set(xlim=(0, 1), xlabel="Constrained score P*")
    return fig


def no_gain(frame: pd.DataFrame) -> Figure:
    """Show no-gain percentages with numerators and denominators for each stratum."""
    fig, ax = subplots(width=5.6, height=3.4)
    for i, (label, sub) in enumerate(frame.groupby("valence", sort=False)):
        y = np.arange(len(sub)) + (-0.17 if i == 0 else 0.17)
        ax.barh(y, sub.share, height=0.3, color=[ORANGE, BLUE][i], label=label)
        for pos, row in zip(y, sub.itertuples(), strict=True):
            if row.known:
                ax.text(
                    row.share + 1.5, pos, f"{row.negative}/{row.known}", va="center", fontsize=6.5
                )
    ax.set_yticks(range(frame.axis_EN.nunique()), frame.axis_EN.unique())
    ax.invert_yaxis()
    ax.set(
        xlim=(0, 115),
        xlabel="No gain among judged samples (%)",
        ylabel="Outcome and TM electronegativity",
    )
    ax.legend(ncols=2, loc="upper right")
    return fig


def dependence(frame: pd.DataFrame) -> Figure:
    """Plot single-model SHAP sums against descriptors in their physical units."""
    fig, axes = subplots(2, 2, width=DOUBLE_COLUMN, height=5.5)
    for ax, (code, group) in zip(axes.flat, frame.groupby("feature", sort=False), strict=True):
        ax.axhline(0, color=GREY, lw=0.6)
        train = group.loc[group.source == "training"]
        for flag, color, label in [(True, ORANGE, "Lower EN"), (False, BLUE, "Higher EN")]:
            sub = train.loc[train.low_EN.eq(flag)]
            ax.scatter(
                sub.plot_x, sub.shap, s=6, color=color, alpha=0.5, label=label, rasterized=True
            )
        query = group.loc[group.source == "candidate"]
        ax.scatter(
            query.plot_x, query.shap, s=25, facecolors="none", edgecolors=INK, label="Candidate"
        )
        ax.set(xlabel=DESCRIPTORS[code].label, ylabel="SHAP (log odds)", title=group.terms.iloc[0])
    axes[0, 0].legend(loc="best", markerscale=1.1)
    return fig


def swarm(frame: pd.DataFrame) -> Figure:
    """Show row-level SHAP and mean absolute effects for the Li reference model."""
    fig, (a, b) = subplots(1, 2, width=DOUBLE_COLUMN, height=6.1, sharey=True, width_ratios=[3, 1])
    a.axvline(0, color=GREY, lw=0.7)
    marks = a.scatter(
        frame.shap,
        frame.preview_y,
        c=frame.color,
        cmap="coolwarm",
        vmin=0,
        vmax=1,
        s=4,
        alpha=0.6,
        linewidths=0,
        rasterized=True,
    )
    rows = frame.drop_duplicates("feature")
    y = np.arange(len(rows))
    a.set_yticks(y, [f"{k}  {DESCRIPTORS[k].symbol}" for k in rows.feature])
    a.set_xlabel("TreeSHAP (log odds)")
    a.invert_yaxis()
    scale = fig.colorbar(marks, ax=a, orientation="horizontal", aspect=45, shrink=0.7, ticks=[0, 1])
    scale.ax.set_xticklabels(["Low feature value", "High feature value"])
    b.barh(y, rows.mean_absolute, color=BLUE)
    b.set_xlabel("Mean absolute SHAP\n(log odds)")
    return fig

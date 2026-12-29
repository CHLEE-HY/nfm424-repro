"""Quantitative panels for the literature and single-alkali comparisons."""

from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd

from nfm424.layout import DESCRIPTORS
from nfm424.plotting import (
    ALKALI_COLORS,
    DOPANT_COLORS,
    DOUBLE_COLUMN,
    GREY,
    INK,
    save_figure,
    subplots,
)

BLUE, ORANGE = ALKALI_COLORS["Li"], ALKALI_COLORS["Na"]
GREEN = DOPANT_COLORS["Zr"]
TABLE_HEADINGS = {
    "slab_A": "TM slab (Å)",
    "gap_A": "Interlayer (Å)",
    "radius_A": "Ionic radius (Å)",
    "metal_A": "Mg radius (Å)",
    "ion_A": "Alkali radius (Å)",
    "ratio": "Ratio",
    "potential_V_vs_SHE": "E° (V vs SHE)",
    "mass_g_mol": "Mass (g/mol)",
}
STAGES = {
    "corpus": "Corpus",
    "pass1": "First extraction",
    "pass2": "Li extraction",
    "rows_all": "All materials",
    "rows": "O3 materials",
    "doped": "Doped materials",
    "train": "Training set",
}


def _years(d):
    fig, axes = subplots(1, 2, width=DOUBLE_COLUMN, height=2.55)
    for ax, (a, color) in zip(axes, ALKALI_COLORS.items(), strict=True):
        ax.plot(d.year, d[a + "_all"], "o-", color=color, label=f"{a} · all")
        ax.plot(
            d.year, d[a + "_dop"], "s--", color=color, markerfacecolor="white", label=f"{a} · doped"
        )
        tick = d.year.iloc[:: max(1, len(d) // 4)].tolist()
        tick = [t for t in tick if t < d.year.iloc[-1] - 1] + [d.year.iloc[-1]]
        ax.set_xticks(tick, [f"≤{t}" if t == d.year.iloc[0] else str(t) for t in tick])
        ax.set(xlabel="Year of publication (last year partial)", ylabel="Papers", ylim=(0, None))
        ax.legend(loc="upper left")
    return fig


def _elements(d):
    fig, axes = subplots(2, 1, width=DOUBLE_COLUMN, height=3.6)
    for ax, chunk in zip(axes, np.array_split(np.arange(len(d)), 2), strict=True):
        if not len(chunk):
            ax.set_axis_off()
            continue
        rows = d.iloc[chunk]
        for alk, shift, marker in (("Li", -0.15, "o"), ("Na", 0.15, "s")):
            ax.scatter(
                chunk + shift, rows[alk], s=12, marker=marker, color=ALKALI_COLORS[alk], label=alk
            )
        ax.set_xticks(chunk, rows.element)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(-0.12, max(2, d[["Li", "Na"]].max().max() * 1.6))
        ax.set_yticks([t for t in (0, 1, 10, 100) if t < ax.get_ylim()[1]])
        ax.set_yticklabels([f"{t:g}" for t in ax.get_yticks()])
        ax.set_ylabel("Papers")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        ax.margins(x=0.025)
    return fig


def _physical(d):
    fig, ax = subplots(width=1.22 * len(d.columns), height=1.06)
    ax.set_axis_off()
    values = [
        [r[0], *("—" if pd.isna(x) else f"{x:.4g}" for x in r[1:])]
        for r in d.itertuples(index=False, name=None)
    ]
    table = ax.table(
        cellText=values,
        colLabels=[TABLE_HEADINGS.get(k, k.title()) for k in d],
        cellLoc="center",
        bbox=(0.01, 0.04, 0.98, 0.92),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        cell.set_edgecolor(GREY)
        if not i:
            cell.set_facecolor("#E5EDF4")
        elif not j:
            cell.set_text_props(color=[BLUE, ORANGE][i - 1], weight="bold")
    return fig


def _bars(panel, d):
    fig, ax = subplots(width=5.1 if panel == "3c" else 4.5, height=3.3 if panel == "3c" else 2.45)
    if panel == "2a":
        labels = d.stage.map(STAGES)
        values = d["count"]
        colors = [BLUE if k in ("corpus", "pass1", "pass2") else GREEN for k in d.stage]
        ax.set_xlabel("Records (blue) or material rows (green)")
    else:
        names = {k: f"{k}  {v.name}" for k, v in DESCRIPTORS.items()}
        names.update(GEO="Host lattice", HOST="Host metal composition")
        names["other max"] = "Other factors · maximum"
        labels = [names.get(k, k) for k in d.property]
        values = d.papers
        colors = [GREY if k == "other max" else GREEN for k in d.property]
        ax.set_xlabel("Papers")
    bars = ax.barh(range(len(d)), values, color=colors, height=0.68)
    ax.set_yticks(range(len(d)), labels)
    ax.bar_label(bars, labels=[f"{x:,}" for x in values], padding=3, fontsize=7)
    ax.set_xlim(0, max(values, default=1) * 1.28)
    ax.invert_yaxis()
    return fig


def _populations(d):
    fig, ax = subplots(width=4.4, height=2.3)
    y = np.arange(3)
    for i, row in enumerate(d.itertuples()):
        bars = ax.barh(
            y + (i - 0.5) * 0.36,
            [row.papers, row.rows, row.training],
            height=0.32,
            color=ALKALI_COLORS[row.alkali],
            label=row.alkali,
        )
        ax.bar_label(bars, padding=2, fontsize=7)
    ax.set_yticks(y, ["Doped papers", "Doped rows", "Training rows"])
    ax.set_xlim(0, d.iloc[:, 1:].max().max() * 1.25)
    ax.set_xlabel("Count")
    ax.invert_yaxis()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return fig


def _flows(d, elements):
    fig, ax = subplots(width=DOUBLE_COLUMN, height=4.25)
    left = d[d.stage == "host"]
    right = d[d.stage == "verdict"]
    nodes = set(left.destination) | set(right.source)
    levels = [
        list(left.source.unique()),
        [k for k in [*elements, "Other"] if k in nodes],
        list(right.destination.unique()),
    ]
    position = [dict(zip(v, np.linspace(0.94, 0.06, len(v)), strict=True)) for v in levels]
    t = np.linspace(0, 1, 65)
    blend = t * t * (3 - 2 * t)
    for i, edges in enumerate([left, right]):
        for row in edges.sort_values("count", ascending=False).itertuples():
            a, b = position[i][row.source], position[i + 1][row.destination]
            color = (
                (ORANGE if row.source.startswith("Na") else BLUE)
                if not i
                else (GREEN if row.destination.endswith("+") else INK)
            )
            ax.plot(
                i + t,
                a + (b - a) * blend,
                color=color,
                alpha=0.45,
                linewidth=0.25 + 9 * row.count / d["count"].max(),
                solid_capstyle="butt",
            )
    for i, items in enumerate(position):
        ax.text(i, 1.015, ["Host", "Dopant", "Outcome"][i], ha="center", weight="bold")
        for text, y in items.items():
            ax.text(
                i,
                y,
                text,
                ha="center",
                va="center",
                fontsize=8,
                bbox={"fc": "white", "ec": "none", "pad": 1.4},
            )
    ax.text(
        1,
        -0.025,
        "Line width scales with pair count     +  improved     −  not improved",
        fontsize=7,
        ha="center",
    )
    ax.set(xlim=(-0.28, 2.28), ylim=(-0.055, 1.06))
    ax.set_axis_off()
    return fig


def _chains(d):
    fig, ax = subplots(width=DOUBLE_COLUMN, height=max(1.3, 0.64 * len(d) + 0.5))
    for i, title in enumerate(("Doping", "Factor", "Effect")):
        ax.text(i, -0.72, title, ha="center", weight="bold")
    for i, r in enumerate(d.itertuples()):
        left = r.first.split(" | ")
        right = r.second.split(" | ")
        center = next((n for n in (left[0], left[2]) if n in (right[0], right[2])), left[2])
        end = right[2] if right[0] == center else right[0]
        for j, text in enumerate(
            (f"{r.alkali} · {r.element}", center + " (" + r.descriptor + ")", end)
        ):
            ax.text(
                j,
                i,
                fill(text, 24),
                ha="center",
                va="center",
                fontsize=7.5,
                color=ALKALI_COLORS[r.alkali] if not j else INK,
            )
        for j, relation in enumerate((left[1], right[1])):
            ax.annotate(
                "",
                xy=(j + 0.66, i + 0.10),
                xytext=(j + 0.34, i + 0.10),
                arrowprops={"arrowstyle": "->", "color": GREY},
            )
            ax.text(j + 0.5, i - 0.09, fill(relation, 12), ha="center", va="bottom", fontsize=6.5)
    ax.set(xlim=(-0.34, 2.42), ylim=(len(d) - 0.44, -1))
    ax.set_axis_off()
    return fig


def _composition(panel, d):
    fig, axes = subplots(1, 2, width=DOUBLE_COLUMN, height=2.85)
    color = BLUE if panel == "S1a" else ORANGE
    for ax, kind in zip(axes, ("host", "dopant"), strict=True):
        group = d.loc[d.kind == kind]
        labels = [fill(v, 29) for v in group.name]
        bars = ax.barh(np.arange(len(group)), group.rows, color=color, height=0.65)
        ax.set_yticks(np.arange(len(group)), labels, fontsize=7)
        ax.bar_label(bars, padding=2, fontsize=6.8)
        ax.set_xlim(0, max(group.rows, default=1) * 1.26)
        ax.set_xlabel(f"Rows by {kind}")
        ax.invert_yaxis()
    return fig


def _outcomes(d):
    fig, ax = subplots(width=4.6, height=2.6 if len(d) > 2 else 1.9)
    for i, key in enumerate(d.columns[1:]):
        ax.scatter(
            d[key],
            d.iloc[:, 0],
            label=["Improved", "Not improved"][i],
            color=[GREEN, INK][i],
            marker=["o", "x"][i],
            s=22,
        )
    if (d.iloc[:, 1:] > 0).all().all():
        ax.set_xscale("log")
        ax.set_xlabel("Rows (log scale)")
    else:
        ax.set_xlabel("Rows")
    ax.margins(y=0.2, x=0.1)
    ax.invert_yaxis()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return fig


def _curve(d):
    fig, (left, right) = subplots(
        1, 2, width=5.65, height=2.7, sharey=True, gridspec_kw={"width_ratios": [1.45, 1]}
    )
    curve = d.loc[d["mode"] == "random"]
    left.errorbar(curve.papers, curve.auc, yerr=curve.sd, color=BLUE, marker="o", capsize=3)
    left.set_xscale("log")
    ticks = sorted(curve.papers.unique())
    left.set_xticks(ticks, labels=ticks)
    left.minorticks_off()
    left.set(xlabel="Li training papers", ylabel="Held-out Li AUC (mean ± SD)")
    n = d.loc[d["mode"] == "na", "papers"].iloc[0]
    styles = {
        "random": ("Li", BLUE, "o"),
        "na_like": ("Li with Na\nlabel mix", GREEN, "s"),
        "na": ("Na", ORANGE, "^"),
    }
    for i, (key, (_, color, marker)) in enumerate(styles.items()):
        vals = d.loc[(d["mode"] == key) & d.papers.eq(n)]
        if not vals.empty:
            row = vals.iloc[0]
            right.errorbar(i, row.auc, yerr=row.sd, marker=marker, color=color, capsize=3)
    right.set_xticks(range(len(styles)), [v[0] for v in styles.values()])
    right.set(xlabel=f"Training set ({n} papers)", xlim=(-0.5, len(styles) - 0.5))
    return fig


def _intervals(d):
    fig, ax = subplots(width=3.75, height=1.85)
    for row in d.itertuples():
        ax.hlines(row.model, row.low, row.high, color=ALKALI_COLORS[row.model], lw=2)
        ax.scatter(row.auc, row.model, color=ALKALI_COLORS[row.model], s=22)
    ax.axvline(0.5, color=GREY, lw=0.8, ls="--")
    ax.set(xlim=(0, 1), xlabel="Paper-grouped AUC (95% CI)", ylabel="Model")
    ax.margins(y=0.4)
    return fig


def _maxima(d):
    fig, ax = subplots(width=DOUBLE_COLUMN, height=2.6)
    for i, a in enumerate(("Li", "Na")):
        ax.scatter(
            np.arange(len(d)) + (i - 0.5) * 0.25,
            d[a],
            color=ALKALI_COLORS[a],
            s=13,
            label=f"{a}-trained",
            marker=["o", "s"][i],
        )
    ax.set_xticks(np.arange(len(d)), d.el, rotation=90)
    ax.set(xlabel="Candidate dopant", ylabel="Maximum P", ylim=(-0.02, 1.02))
    ax.margins(x=0.02)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
    return fig


def render(frames: dict[str, pd.DataFrame], out: Path, elements: list[str]) -> None:
    """Write the data, vector image and raster image for every quantitative panel."""
    plots = {
        "1b": _years,
        "1c": _elements,
        "3b": _chains,
        "2b": _populations,
        "S4a": _outcomes,
        "S4b": _outcomes,
        "S4c": _curve,
        "S4d": _intervals,
        "S4e": _maxima,
    }
    for panel, d in frames.items():
        if panel in {"1d", "1e", "S2a", "S2b"}:
            fig = _physical(d)
        elif panel == "3a":
            fig = _flows(d, elements)
        elif panel in {"2a", "3c"}:
            fig = _bars(panel, d)
        elif panel in {"S1a", "S1b"}:
            fig = _composition(panel, d)
        else:
            fig = plots[panel](d)
        save_figure(fig, d, out, panel)

"""Figs. S10 and S12a: diffraction patterns, extra-peak areas and lattice parameter a."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from nfm424.experiment.diffraction import REFERENCE, Diffraction
from nfm424.experiment.drawing import pattern_table, stack_patterns
from nfm424.experiment.samples import SampleSet
from nfm424.experiment.tables import lattice_table
from nfm424.plotting import DOPANT_COLORS, DOUBLE_COLUMN, GREY, save_figure, subplots

CONTENT_LABEL = "Content (mol%)"


def formula_text(formula: str) -> str:
    """Return a formula with its numbers as subscripts in Matplotlib text."""
    return re.sub(r"(\d+)", r"$_{\1}$", formula)


def pattern_panel(
    out: Path,
    panel: str,
    samples: SampleSet,
    dopants: tuple[str, ...],
    diffraction: Diffraction,
    columns: int,
) -> None:
    """Draw one stack of patterns per dopant."""
    rows = -(-len(dopants) // columns)
    figure, axes = subplots(rows, columns, DOUBLE_COLUMN, 2.4 * rows, squeeze=False)
    for axis, dopant in zip(axes.flat, dopants, strict=True):
        stack_patterns(axis, diffraction, samples, dopant)
        phase = diffraction.phases.get(dopant)
        if phase:
            axis.set_title(f"{dopant}   ▼ {formula_text(phase)}")
    names = [samples.undoped, *(s for d in dopants for s in samples.series(d))]
    save_figure(figure, pattern_table(diffraction, names), out, panel)


def area_panel(out: Path, samples: SampleSet, diffraction: Diffraction) -> None:
    """Draw extra-peak area ratios of the reference analysis with their fitted lines."""
    reference = diffraction.areas[diffraction.areas["analysis"] == REFERENCE]
    dopants = list(reference["dopant"].unique())
    figure, axes = subplots(1, len(dopants), DOUBLE_COLUMN, 2.2)
    for axis, dopant in zip(axes, dopants, strict=True):
        series = reference[reference["dopant"] == dopant].groupby("peak_deg")
        for (peak, part), fill in zip(series, (DOPANT_COLORS[dopant], "white"), strict=False):
            axis.plot(
                part["content_mol_pct"],
                part["area_ratio"],
                "o",
                color=DOPANT_COLORS[dopant],
                markerfacecolor=fill,
                label=f"{peak}°",
            )
            slope, zero = part[["slope_per_mol_pct", "intercept_mol_pct"]].iloc[0]
            if np.isfinite(slope):
                ends = np.array([zero, samples.contents[-1]])
                axis.plot(ends, slope * (ends - zero), "--", color=GREY)
        axis.axhline(0, color=GREY, linewidth=0.5)
        axis.set(title=dopant, xlabel=CONTENT_LABEL, xlim=(0, samples.contents[-1] + 0.5))
        axis.legend(loc="upper left")
    axes[0].set_ylabel("Peak area / O3 (003) area,\nminus undoped")
    save_figure(figure, diffraction.areas, out, "S10b")


def lattice_panel(out: Path, samples: SampleSet, diffraction: Diffraction) -> None:
    """Draw lattice parameter a against content; bars show one standard error of the fit."""
    table = lattice_table(diffraction).set_index("sample")
    rows = []
    figure, axes = subplots(1, len(samples.selected), DOUBLE_COLUMN, 2.0)
    for axis, dopant in zip(axes, samples.selected, strict=True):
        names = samples.series(dopant)
        part = table.loc[names].reset_index()
        axis.errorbar(
            samples.contents,
            part["a_angstrom"],
            part["a_error_angstrom"],
            color=DOPANT_COLORS[dopant],
            capsize=2,
        )
        for name, content, value in zip(names, samples.contents, part["a_angstrom"], strict=True):
            met = diffraction.criterion_met(name)
            fill = DOPANT_COLORS[dopant] if met else "white"
            axis.plot(content, value, "o", color=DOPANT_COLORS[dopant], markerfacecolor=fill)
        axis.set(title=dopant, xlabel=CONTENT_LABEL, xticks=samples.contents, xlim=(2, 8))
        axis.ticklabel_format(useOffset=False)
        part.insert(1, "dopant", dopant)
        part.insert(2, "content_mol_pct", samples.contents)
        rows.append(part)
    axes[0].set_ylabel("Lattice parameter a (Å)")
    save_figure(figure, pd.concat(rows, ignore_index=True), out, "S10c")


def draw(out: Path, samples: SampleSet, diffraction: Diffraction) -> None:
    """Write Fig. S10 and Fig. S12a."""
    pattern_panel(out, "S10a", samples, samples.dopants, diffraction, columns=4)
    area_panel(out, samples, diffraction)
    lattice_panel(out, samples, diffraction)
    pattern_panel(out, "S12a", samples, samples.controls, diffraction, columns=3)

"""Fig. 6: XRD patterns, metrics, high-rate capacity and cycling of the selected dopants."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from nfm424.experiment.diffraction import Diffraction
from nfm424.experiment.drawing import (
    EXTRA_COLOR,
    TWO_THETA,
    color,
    criterion_symbol,
    label,
    mark_extra_peaks,
    pattern_table,
)
from nfm424.experiment.electrochemistry import (
    A_RETENTION,
    B_DISCHARGE,
    B_RECOVERY,
    DISCHARGE,
    Electrochemistry,
    rate_metric,
    relative_change,
)
from nfm424.experiment.reflections import O3_REFLECTIONS
from nfm424.experiment.samples import SampleSet
from nfm424.plotting import CAPACITY_LABEL, DOUBLE_COLUMN, GREY, INK, save_figure, subplots
from nfm424.rounding import round_half_up

TABLE_COLUMNS = {
    B_DISCHARGE: "0.1C",
    A_RETENTION: "Retention\n(%)",
    **{rate_metric(step): step for step in ("1C", "3C", "5C", "7C", "10C")},
}
SHADE = "#C3D7EC"
STACK_ORDER = ("Ti", "Sn", "Hf", "Zr", "Ge")  # from bottom to top
INDEX_SPACE = 0.45  # extra room above the undoped pattern for the reflection indices
CYCLING_MARKERS = ("o", "s", "^", "v", "D")


def best_content(cells: Electrochemistry, samples: SampleSet, dopant: str, metric: str) -> str:
    """Return the sample of a dopant series with the highest value of a metric."""
    return cells.metrics.loc[samples.series(dopant), metric].idxmax()


def high_rate_samples(cells: Electrochemistry, samples: SampleSet) -> list[str]:
    """Return the best content at the highest rate of each selected dopant that exceeds undoped."""
    metric = rate_metric(cells.steps[-1])
    best = [best_content(cells, samples, d, metric) for d in samples.selected]
    limit = cells.metrics.loc[samples.undoped, metric]
    return [s for s in best if cells.metrics.loc[s, metric] > limit]


def cycling_samples(
    cells: Electrochemistry, samples: SampleSet, always_shown: list[str]
) -> list[str]:
    """Return the fixed samples and the best content of every other dopant.

    The best content has the highest retention; dopants that do not exceed undoped are left out.
    """
    fixed = {samples.split(s)[0] for s in always_shown}
    best = [
        best_content(cells, samples, d, A_RETENTION) for d in samples.selected if d not in fixed
    ]
    limit = cells.metrics.loc[samples.undoped, A_RETENTION]
    return [*always_shown, *(s for s in best if cells.metrics.loc[s, A_RETENTION] > limit)]


def panel_a(
    out: Path, samples: SampleSet, settings: dict[str, Any], diffraction: Diffraction
) -> None:
    """Patterns of undoped NFM424 and the lowest content of each dopant, with enlarged windows."""
    names = [samples.undoped, *(samples.series(d)[0] for d in STACK_ORDER)]
    windows, factor = settings["zoom_windows"], settings["zoom_factor"]
    figure, grid = subplots(
        2, len(windows), DOUBLE_COLUMN * 0.6, 5.4, height_ratios=[2.2, 1], squeeze=False
    )
    for axis in grid[0]:
        axis.remove()
    full, zooms = figure.add_subplot(grid[0, 0].get_gridspec()[0, :]), grid[1]
    full.set(
        xlim=(10, 80), xlabel=TWO_THETA, ylabel=r"$\sqrt{I/I_\mathrm{max}}$ + offset", yticks=[]
    )

    for level, name in enumerate(names):
        angle, intensity = diffraction.patterns[name]
        height, shade = np.sqrt(intensity / intensity.max()), color(samples, name)
        offset = level + INDEX_SPACE if level else 0
        full.plot(angle, height + offset, color=shade, linewidth=0.6)
        full.text(76.5, offset + 0.36, label(samples, name), color=shade, ha="right", fontsize=7)
        if level:
            criterion_symbol(full, diffraction.criterion_met(name), 78, offset + 0.42, True)
            mark_extra_peaks(full, diffraction, name, offset)
        for zoom, (low, high) in zip(zooms, windows, strict=True):
            inside = (angle >= low) & (angle <= high)
            base = np.percentile(height[inside], 10)
            zoom.set_xlim(low, high)
            zoom.plot(
                angle[inside], factor * (height[inside] - base) + level, color=shade, linewidth=0.6
            )
            if level:
                mark_extra_peaks(zoom, diffraction, name, level - factor * base, factor)
    _index_undoped(full, samples, diffraction)
    for zoom, window in zip(zooms, windows, strict=True):
        zoom.set(yticks=[], xticks=window, xlabel=TWO_THETA)
    zooms[0].set_ylabel(f"×{factor}")
    full.plot([], [], "v", color=EXTRA_COLOR, label="extra peak")
    full.plot([], [], "D", color=INK, label="NiO")
    full.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    save_figure(figure, pattern_table(diffraction, names), out, "6a")


def _index_undoped(axes: Any, samples: SampleSet, diffraction: Diffraction) -> None:
    """Label the O3 reflections and mark NiO on the undoped pattern."""
    angle, intensity = diffraction.patterns[samples.undoped]
    height = np.sqrt(intensity / intensity.max())
    fitted = diffraction.fits[samples.undoped]

    def top(position: float) -> float:
        return height[np.abs(angle - position) < 0.3].max()

    previous = 0.0
    for name in sorted(O3_REFLECTIONS, key=lambda key: fitted[key].position):
        position = fitted[name].position
        place = max(position, previous + 2.2)  # keeps neighbouring labels apart
        axes.text(place, top(position) + 0.08, f"({name})", rotation=90, ha="center", fontsize=5.5)
        previous = place
    for name in ("NiO111", "NiO200"):
        position = fitted[name].position
        axes.plot(position, top(position) + 0.05, "D", color=INK, markersize=2.5)


def panel_b(
    out: Path, samples: SampleSet, cells: Electrochemistry, diffraction: Diffraction
) -> None:
    """Metrics of all selected-dopant samples; shading marks values above undoped."""
    names = [samples.undoped, *(s for d in samples.selected for s in samples.series(d))]
    values = cells.metrics.loc[names, list(TABLE_COLUMNS)]
    figure, axes = subplots(width=DOUBLE_COLUMN * 0.65, height=3.8)
    axes.set(xlim=(-1.6, len(TABLE_COLUMNS) - 0.4), ylim=(len(names) - 0.4, -2.4))
    axes.axis("off")
    axes.text(-0.7, -1.2, "XRD", ha="center", weight="bold", va="center")
    for column, (metric, title) in enumerate(TABLE_COLUMNS.items()):
        axes.text(column, -1.2, title, ha="center", va="center", weight="bold")
        best = values.loc[names[1:], metric].idxmax()
        for row, name in enumerate(names):
            value = values.loc[name, metric]
            if value > values.loc[samples.undoped, metric]:
                axes.add_patch(Rectangle((column - 0.46, row - 0.44), 0.92, 0.88, color=SHADE))
            axes.text(
                column,
                row,
                round_half_up(value, 1),
                ha="center",
                va="center",
                weight="bold" if name == best else "normal",
            )
    for row, name in enumerate(names):
        axes.text(-1.5, row, label(samples, name), color=color(samples, name), va="center")
        if row:
            criterion_symbol(axes, diffraction.criterion_met(name), -0.7, row, True)
    axes.axhline(-0.5, color=INK, linewidth=0.8)
    axes.text(3.5, -2.1, r"Discharge capacity in cell B (mAh g$^{-1}$)", ha="center")
    met = [None, *(diffraction.criterion_met(s) for s in names[1:])]
    frame = values.reset_index()
    frame.insert(1, "xrd_criterion_met", met)
    save_figure(figure, frame, out, "6b")


def panel_c(out: Path, samples: SampleSet, cells: Electrochemistry) -> None:
    """Capacity at the highest rate and capacity lost after the rate test."""
    names = [samples.undoped, *high_rate_samples(cells, samples)]
    metric = rate_metric(cells.steps[-1])
    frame = pd.DataFrame(
        {
            metric: cells.metrics[metric],
            "change_pct": relative_change(cells.metrics[metric], samples.undoped),
            "capacity_loss_pct": 100 - cells.metrics[B_RECOVERY],
        }
    ).loc[names]
    figure, axes = subplots(1, 2, DOUBLE_COLUMN * 0.65, 2.4)
    shades = [color(samples, s) for s in names]
    titles = (
        f"Capacity at {cells.steps[-1]} (mAh g$^{{-1}}$)",
        "Capacity loss after rate test (%)",
    )
    for panel, column, title in zip(axes, (metric, "capacity_loss_pct"), titles, strict=True):
        bars = panel.bar([label(samples, s) for s in names], frame[column], color=shades, width=0.6)
        panel.bar_label(bars, [round_half_up(v, 1) for v in frame[column]], padding=1, fontsize=7)
        panel.axhline(frame.loc[samples.undoped, column], color=GREY, linestyle="--", linewidth=0.8)
        panel.set_ylabel(title)
        panel.margins(y=0.15)
        panel.tick_params(axis="x", length=0)
    save_figure(figure, frame.reset_index(), out, "6c")


def panel_d(out: Path, samples: SampleSet, settings: dict, cells: Electrochemistry) -> None:
    """Discharge capacity over the 0.5C cycles."""
    names = [samples.undoped, *cycling_samples(cells, samples, settings["cycling_always_shown"])]
    figure, axes = subplots(height=2.8)
    parts = []
    for name, marker in zip(names, CYCLING_MARKERS, strict=False):
        part = cells.records.cycling.query("sample == @name")[["sample", "cycle", DISCHARGE]]
        axes.plot(
            part["cycle"],
            part[DISCHARGE],
            marker=marker,
            color=color(samples, name),
            label=label(samples, name),
        )
        parts.append(part)
    axes.set(xlabel="Cycle number", ylabel=CAPACITY_LABEL)
    axes.legend()
    save_figure(figure, pd.concat(parts, ignore_index=True), out, "6d")


def draw(
    out: Path,
    samples: SampleSet,
    settings: dict[str, Any],
    cells: Electrochemistry,
    diffraction: Diffraction,
) -> None:
    """Write all panels of Fig. 6; `settings` is the section `figure_6`."""
    panel_a(out, samples, settings, diffraction)
    panel_b(out, samples, cells, diffraction)
    panel_c(out, samples, cells)
    panel_d(out, samples, settings, cells)

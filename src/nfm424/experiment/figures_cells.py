"""Figs. S11-S13: voltage curves, cycling, rate capability and the divalent controls."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from nfm424.experiment.drawing import label, line_style
from nfm424.experiment.electrochemistry import (
    A_RETENTION,
    B_FIRST_DISCHARGE,
    DISCHARGE,
    EXPORT,
    SUMMARY,
    Electrochemistry,
    cycle_metric,
    dilution_benchmarks,
    rate_metric,
    relative_change,
)
from nfm424.experiment.samples import SampleSet
from nfm424.plotting import (
    CAPACITY_LABEL,
    DOPANT_COLORS,
    DOUBLE_COLUMN,
    GREY,
    INK,
    save_figure,
    subplots,
)
from nfm424.rounding import round_half_up

VOLTAGE_LABEL = "Voltage (V vs. Na$^+$/Na)"
LEGEND = {"handlelength": 2.2, "labelspacing": 0.2, "fontsize": 6}
CONTROL_MARKERS = ("s", "o", "^")


def first_curves(
    cells: Electrochemistry, names: list[str], cell_of: dict[str, str]
) -> pd.DataFrame:
    """Select the first 0.1C charge and discharge curves.

    Parameters
    ----------
    cells : Electrochemistry
        Gives the voltage profiles.
    names : list of str
        Samples; those without a recorded curve are left out.
    cell_of : dict
        Sample -> cell whose curve is shown; cell A for samples that are not listed.
    """
    profiles = cells.records.profiles
    first = profiles[profiles["c_rate"] == cells.steps[0]]
    parts = [first[(first["sample"] == s) & (first["cell"] == cell_of.get(s, "A"))] for s in names]
    columns = ["sample", "cell", "step", "capacity_mAh_g", "voltage_V"]
    return pd.concat(parts, ignore_index=True)[columns]


def cycling_series(cells: Electrochemistry, names: list[str]) -> pd.DataFrame:
    """Discharge capacity of cell A by cycle at 0.5C; `source` tells where the values come from."""
    records = {EXPORT: cells.records.cycling, SUMMARY: cells.records.graph}
    parts = []
    for name in names:
        source = cells.metrics.loc[name, "cycling_source"]
        table = records[source]
        part = table.loc[table["sample"] == name, ["sample", "cycle", DISCHARGE]]
        parts.append(part.assign(source=source))
    return pd.concat(parts, ignore_index=True)


def rate_series(cells: Electrochemistry, names: list[str]) -> pd.DataFrame:
    """Discharge capacity of cell B by cycle of the rate test."""
    table = cells.records.rate
    parts = [table[table["sample"] == name] for name in names]
    return pd.concat(parts, ignore_index=True)[["sample", "cycle", "c_rate", DISCHARGE]]


def _draw_curves(axes: Axes, frame: pd.DataFrame, samples: SampleSet) -> None:
    for name, part in frame.groupby("sample", sort=False):
        style = line_style(samples, name, markers=False)
        for _, curve in part.groupby("step", sort=False):
            axes.plot(curve["capacity_mAh_g"], curve["voltage_V"], **style)
            style["label"] = None
    axes.set(xlim=(0, 200), ylim=(2.0, 4.3), xlabel=r"Capacity (mAh g$^{-1}$)")


def _draw_cycles(axes: Axes, frame: pd.DataFrame, samples: SampleSet) -> None:
    for name, part in frame.groupby("sample", sort=False):
        axes.plot(part["cycle"], part[DISCHARGE], **line_style(samples, name))
    axes.set_xlabel("Cycle number")


def _mark_rates(axes: Axes, frame: pd.DataFrame) -> None:
    """Separate the steps of the rate test and write the rate above each step."""
    steps = frame.drop_duplicates("cycle").reset_index(drop=True)
    changes = steps["c_rate"].ne(steps["c_rate"].shift())
    starts = [*steps.loc[changes, "cycle"], steps["cycle"].iloc[-1] + 1]
    for start, end, rate in zip(starts, starts[1:], steps.loc[changes, "c_rate"], strict=False):
        if start > 1:
            axes.axvline(start - 0.5, color=GREY, linestyle=":", linewidth=0.6)
        axes.text((start + end - 1) / 2, 188, rate.removesuffix("C"), ha="center", fontsize=5.5)
    axes.text(0.02, 1.02, "C-rate (C)", transform=axes.transAxes, fontsize=5.5)
    axes.set_ylim(0, 200)


def series_figure(
    out: Path,
    number: str,
    samples: SampleSet,
    dopants: tuple[str, ...],
    cells: Electrochemistry,
    curve_cell: dict[str, str],
) -> None:
    """Write panels a (first curves), b (cycling) and c (rate test) for a group of dopants."""
    width = min(DOUBLE_COLUMN * 1.4, 2.4 * len(dopants))
    names = [samples.undoped, *(s for d in dopants for s in samples.series(d))]
    curves = first_curves(cells, names, curve_cell)
    cycling, rates = cycling_series(cells, names), rate_series(cells, names)
    panels = (
        ("a", curves, _draw_curves, VOLTAGE_LABEL, "lower left"),
        ("b", cycling, _draw_cycles, CAPACITY_LABEL, "upper right"),
        ("c", rates, _draw_cycles, CAPACITY_LABEL, "lower left"),
    )
    for letter, frame, draw_series, y_label, place in panels:
        figure, axes = subplots(1, len(dopants), width, 2.4, sharey=True)
        for axis, dopant in zip(axes, dopants, strict=True):
            shown = frame[frame["sample"].isin(samples.with_undoped(dopant))]
            draw_series(axis, shown, samples)
            axis.set_title(dopant, color=DOPANT_COLORS[dopant], weight="bold")
            axis.legend(loc=place, **LEGEND)
            if letter == "b":
                axis.set(xlim=(0, 31), ylim=(60, 150))
            if letter == "c":
                _mark_rates(axis, shown)
        axes[0].set_ylabel(y_label)
        save_figure(figure, frame, out, f"{number}{letter}")


def dilution_panel(
    out: Path, samples: SampleSet, settings: dict[str, Any], cells: Electrochemistry
) -> None:
    """Write Fig. S12b: change of the first 0.1C discharge of the controls and two benchmarks."""
    capacity = cells.metrics[B_FIRST_DISCHARGE]
    change = relative_change(capacity, samples.undoped)
    benchmarks = dilution_benchmarks(capacity[samples.undoped], samples, settings["dilution"])
    content = benchmarks.index.to_numpy()
    figure, axes = subplots(width=4.2)
    rows = []

    def add(name: str, values: np.ndarray, **style: Any) -> None:
        axes.plot(content, values, **{"label": name} | style)
        rows.append(
            pd.DataFrame({"series": name, "content_mol_pct": content, "change_pct": values})
        )

    for dopant, marker in zip(samples.controls, CONTROL_MARKERS, strict=True):
        values = change[samples.with_undoped(dopant)].to_numpy()
        add(dopant, values, color=DOPANT_COLORS[dopant], marker=marker)
    lost = f"{settings['dilution']['electrons_per_ni']} electrons per Ni lost"
    two_electron, proportional = benchmarks["two_electron"], benchmarks["proportional"]
    add("two_electron", two_electron.to_numpy(), color=INK, ls="--", label=lost)
    add("proportional", proportional.to_numpy(), color=GREY, ls="--", label="Ni-proportional")
    axes.axhline(0, color=GREY, linewidth=0.5)
    axes.set(xlabel="Content (mol%)", ylabel="Change of 0.1C capacity (%)", xticks=content)
    axes.legend(loc="lower left")
    save_figure(figure, pd.concat(rows, ignore_index=True), out, "S12b")


def control_panel(
    out: Path, samples: SampleSet, settings: dict[str, Any], cells: Electrochemistry
) -> None:
    """Write Fig. S12c: high-rate change, capacity after cycling and retention of the controls."""
    names = [s for d in samples.controls for s in samples.series(d)]
    rate = rate_metric(cells.steps[-1])
    last = cycle_metric(settings["retention_cycles"])
    frame = pd.DataFrame(
        {
            f"change_{cells.steps[-1]}_pct": relative_change(cells.metrics[rate], samples.undoped),
            last: cells.metrics[last],
            A_RETENTION: cells.metrics[A_RETENTION],
            "cycling_source": cells.metrics["cycling_source"],
        }
    )
    references = (0, cells.metrics.loc[samples.undoped, last])
    titles = (
        f"Change of {cells.steps[-1]} capacity (%)",
        f"Capacity at cycle {settings['retention_cycles']} (mAh g$^{{-1}}$)",
    )
    figure, axes = subplots(1, 2, DOUBLE_COLUMN, 2.6, sharey=True)
    shades = [DOPANT_COLORS[samples.split(s)[0]] for s in names]
    for axis, column, reference, title in zip(axes, frame, references, titles, strict=False):
        axis.scatter(frame.loc[names, column], range(len(names)), c=shades, s=18, zorder=3)
        axis.axvline(reference, color=GREY, linestyle="--", linewidth=0.8)
        axis.set(xlabel=title, yticks=range(len(names)), ylim=(len(names) - 0.5, -0.5))
        axis.margins(x=0.12)
    axes[0].set_yticklabels([label(samples, s) for s in names])
    axes[1].text(1.03, 1.02, "Retention", transform=axes[1].transAxes, fontsize=7, weight="bold")
    for row, value in enumerate(frame.loc[names, A_RETENTION]):
        axes[1].annotate(
            f"{round_half_up(value, 1)}%",
            (1.03, row),
            xycoords=("axes fraction", "data"),
            va="center",
            fontsize=7,
        )
    save_figure(figure, frame.loc[names].reset_index(), out, "S12c")


def draw(out: Path, samples: SampleSet, settings: dict[str, Any], cells: Electrochemistry) -> None:
    """Write Figs. S11, S12b, S12c and S13; `settings` is the section `electrochemistry`."""
    curve_cell = settings["first_curve_cell"]
    series_figure(out, "S11", samples, samples.selected, cells, curve_cell)
    series_figure(out, "S13", samples, samples.controls, cells, curve_cell)
    dilution_panel(out, samples, settings, cells)
    control_panel(out, samples, settings, cells)

"""Drawing elements shared by the experimental figures."""

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from nfm424.experiment.diffraction import Diffraction
from nfm424.experiment.samples import SampleSet
from nfm424.plotting import DOPANT_COLORS, INK

MARKERS = ("o", "s", "^")  # by increasing content
LINES = ("-", "--", ":")
SHADES = (0.5, 0.75, 1.0)  # opacity of the patterns by increasing content
EXTRA_COLOR = "#B91C1C"
TWO_THETA = "2θ (°)"
SAME_PEAK = 0.3  # degrees; tested positions closer than this mark one peak
UNDOPED = "Undoped"


def label(samples: SampleSet, sample: str) -> str:
    """Return the name of a sample in legends."""
    return UNDOPED if sample == samples.undoped else sample


def color(samples: SampleSet, sample: str) -> str:
    """Return the colour of a sample."""
    return INK if sample == samples.undoped else DOPANT_COLORS[samples.split(sample)[0]]


def line_style(samples: SampleSet, sample: str, markers: bool = True) -> dict[str, Any]:
    """Return line options: filled circles for undoped, open symbols by content otherwise."""
    if sample == samples.undoped:
        style = {"linestyle": "-", "marker": "o", "markerfacecolor": INK}
    else:
        level = samples.contents.index(samples.split(sample)[1])
        style = {"linestyle": LINES[level], "marker": MARKERS[level], "markerfacecolor": "white"}
    style |= {"color": color(samples, sample), "label": label(samples, sample)}
    return style if markers else style | {"marker": ""}


def pattern_table(diffraction: Diffraction, names: list[str]) -> pd.DataFrame:
    """Patterns in long form with intensity in counts and sqrt(I / Imax)."""
    parts = []
    for name in names:
        angle, intensity = diffraction.patterns[name]
        columns = {
            "sample": name,
            "two_theta_deg": angle,
            "intensity_counts": intensity,
            "sqrt_relative_intensity": np.sqrt(intensity / intensity.max()),
        }
        parts.append(pd.DataFrame(columns))
    return pd.concat(parts, ignore_index=True)


def extra_positions(diffraction: Diffraction, sample: str) -> list[float]:
    """Return the positions to mark in a sample classified as having extra reflections.

    The positions are those of the numerical screen; the stronger of two fits to one peak is kept.
    """
    if diffraction.criterion_met(sample):
        return []
    found = diffraction.flagged(sample).sort_values("height_over_noise", ascending=False)
    positions: list[float] = []
    for position in found["position_deg"]:
        if all(abs(position - other) > SAME_PEAK for other in positions):
            positions.append(position)
    return sorted(positions)


def mark_extra_peaks(
    axes: Axes, diffraction: Diffraction, sample: str, offset: float, scale: float = 1.0
) -> None:
    """Draw a triangle above every extra peak of a stacked pattern."""
    angle, intensity = diffraction.patterns[sample]
    height = np.sqrt(intensity / intensity.max())
    low, high = axes.get_xlim()
    for position in extra_positions(diffraction, sample):
        if low < position < high:
            top = height[np.abs(angle - position) < SAME_PEAK].max()
            axes.plot(position, offset + scale * top + 0.12, "v", color=EXTRA_COLOR, clip_on=False)


def stack_patterns(
    axes: Axes, diffraction: Diffraction, samples: SampleSet, dopant: str, spacing: float = 0.9
) -> None:
    """Draw the undoped pattern and one dopant series as sqrt(I / Imax) with offsets.

    A square beside each doped pattern tells whether the XRD criterion is met (filled) or not
    (open with a cross).
    """
    axes.set(xlim=(10, 80), xlabel=TWO_THETA, yticks=[], title=dopant)
    for level, name in enumerate(samples.with_undoped(dopant)):
        angle, intensity = diffraction.patterns[name]
        offset = level * spacing
        height = np.sqrt(intensity / intensity.max())
        opacity = 1.0 if level == 0 else SHADES[level - 1]
        axes.plot(angle, height + offset, color=color(samples, name), alpha=opacity, linewidth=0.5)
        axes.annotate(
            str(samples.split(name)[1]),
            (0, offset + 0.12),
            xycoords=("axes fraction", "data"),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=7,
        )
        if level:
            criterion_symbol(axes, diffraction.criterion_met(name), 1.04, offset + 0.12)
            mark_extra_peaks(axes, diffraction, name, offset)


def criterion_symbol(axes: Axes, met: bool, x: float, y: float, on_data: bool = False) -> None:
    """Draw a filled square for a met XRD criterion and an open square with a cross otherwise.

    `x` is in axes fractions, or in data units with `on_data`; `y` is in data units.
    """
    options = {
        "transform": axes.transData if on_data else axes.get_yaxis_transform(),
        "clip_on": False,
        "linestyle": "",
        "markersize": 5,
        "color": INK if met else EXTRA_COLOR,
    }
    axes.plot(x, y, marker="s", markerfacecolor=INK if met else "none", **options)
    if not met:
        axes.plot(x, y, marker="x", **options | {"markersize": 3.5})

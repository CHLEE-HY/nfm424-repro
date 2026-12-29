"""Shared figure style: closed axes with inward ticks, one colour per element."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from nfm424.io import write_table  # noqa: E402
from nfm424.layout import figure_path  # noqa: E402

SINGLE_COLUMN = 3.5  # inch
DOUBLE_COLUMN = 7.2  # inch
DPI = 300

INK = "#111111"
GREY = "#8B929B"
ALKALI_COLORS = {"Li": "#2B6CB0", "Na": "#DD6B20"}
DOPANT_COLORS = {
    "Ti": "#2B6CB0",
    "Hf": "#C05621",
    "Zr": "#2C7A7B",
    "Sn": "#6B46C1",
    "Ge": "#B7791F",
    "Mg": "#596778",
    "Cu": "#597C83",
    "Zn": "#8A6775",
}

CAPACITY_LABEL = r"Discharge capacity (mAh g$^{-1}$)"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "mathtext.default": "regular",
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "pdf.fonttype": 42,
}


def subplots(
    rows: int = 1,
    columns: int = 1,
    width: float = SINGLE_COLUMN,
    height: float = 2.6,
    **options: Any,
) -> tuple[Figure, Any]:
    """Create a figure in the shared style.

    Parameters
    ----------
    rows, columns : int
        Grid of axes.
    width, height : float
        Size in inches.
    **options
        Further arguments of `matplotlib.pyplot.subplots`.

    Returns
    -------
    tuple
        Figure, and its axes as returned by Matplotlib.
    """
    plt.rcParams.update(STYLE)
    return plt.subplots(rows, columns, figsize=(width, height), layout="constrained", **options)


def save_figure(
    figure: Figure, frame: pd.DataFrame, out: Path, panel: str, suffix: str = ""
) -> Path:
    """Write the plotted data as CSV and the figure as PNG and PDF, then close the figure.

    Parameters
    ----------
    figure : Figure
        Finished figure.
    frame : DataFrame
        Data shown in the figure, in long or wide form, with units in the column names.
    out : Path
        Output folder.
    panel : str
        Panel name such as "4a" or "S12c".
    suffix : str
        Optional lower-case addition to the file name.

    Returns
    -------
    Path
        The CSV file.
    """
    target = write_table(frame, figure_path(out, panel, suffix))
    figure.savefig(target.with_suffix(".png"), dpi=DPI, metadata={"Software": None})
    figure.savefig(target.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(figure)
    return target

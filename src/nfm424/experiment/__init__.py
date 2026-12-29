"""Electrochemistry and X-ray diffraction of the 25 NFM424 powders."""

from pathlib import Path

from nfm424.experiment import (
    diffraction,
    electrochemistry,
    figure_6,
    figures_cells,
    figures_xrd,
    tables,
)
from nfm424.experiment.samples import load_settings


def run(data: Path, out: Path, config: Path) -> None:
    """Compute Fig. 6, Figs. S10-S13, Tables S5 and S6 and the values of Notes S1 and S2.

    Parameters
    ----------
    data : Path
        Folder with the inputs described in docs/data_format.md.
    out : Path
        Folder for the results.
    config : Path
        Settings file, `configs/experiment.toml`.
    """
    samples, settings = load_settings(config)
    cells = electrochemistry.analyse(data, samples, settings["electrochemistry"])
    patterns = diffraction.analyse(data, samples, settings["xrd"])
    tables.write_tables(out, samples, settings, cells, patterns)
    figure_6.draw(out, samples, settings["figure_6"], cells, patterns)
    figures_xrd.draw(out, samples, patterns)
    figures_cells.draw(out, samples, settings["electrochemistry"], cells)

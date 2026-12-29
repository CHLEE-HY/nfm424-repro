"""The complete experimental part on synthetic input."""

import pandas as pd
import pytest

from nfm424.experiment import run
from nfm424.io import read_table
from nfm424.layout import figure_path, note_path, table_path

PANELS = (
    *("6a", "6b", "6c", "6d", "S10a", "S10b", "S10c", "S11a", "S11b", "S11c"),
    *("S12a", "S12b", "S12c", "S13a", "S13b", "S13c"),
)


@pytest.fixture(scope="module")
def out(data, tmp_path_factory, config):
    folder = tmp_path_factory.mktemp("out")
    run(data, folder, config)
    return folder


def test_every_panel_has_data_and_drawings(out):
    for panel in PANELS:
        path = figure_path(out, panel)
        assert not read_table(path).empty
        assert path.with_suffix(".png").exists() and path.with_suffix(".pdf").exists()


def test_classification_is_the_input_and_not_the_screen(out, settings):
    doped = read_table(table_path(out, "S5")).set_index("sample").drop("NFM424")
    failed = doped.index[~doped["xrd_criterion_met"].astype(bool)]
    assert list(failed) == settings["xrd"]["extra_reflections_identified"]
    # The synthetic patterns have an extra peak in the Ge series only.
    screen = read_table(note_path(out, "S1", "extra_peaks"))
    flagged = screen[screen["flagged_by_screen"]]
    assert list(flagged["sample"]) == ["Ge3", "Ge5", "Ge7"]
    assert (flagged["tested_deg"] == 24.4).all()
    classes = screen.drop_duplicates("sample").set_index("sample")["xrd_criterion_met"]
    assert (classes[doped.index].astype(bool) == doped["xrd_criterion_met"].astype(bool)).all()


def test_table_s6_marks_the_source_of_the_cycling_values(out):
    table = read_table(table_path(out, "S6")).set_index("sample")
    printed = table.index[table["cycling_source"] == "laboratory summary"]
    assert list(printed) == ["Mg3", "Mg5", "Mg7"]
    assert pd.isna(table.loc["NFM424", "A_0.1C_discharge_mAh_g"])


def test_first_curve_of_the_undoped_sample_is_cell_b(out):
    table = read_table(figure_path(out, "S11a"))
    cells = table.drop_duplicates(["sample", "cell"]).set_index("sample")["cell"]
    assert cells["NFM424"] == "B"
    assert (cells.drop("NFM424") == "A").all()


def test_notes_are_written(out):
    pairs = read_table(note_path(out, "S2", "capacity_change")).set_index("sample")["pair_used"]
    assert not pairs["NFM424"] and pairs.drop("NFM424").all()
    limits = read_table(note_path(out, "S2", "tolerance"))
    assert list(limits["pairs"]) == [24, 23, 25]
    slopes = read_table(note_path(out, "S1", "lattice_slopes"))
    assert (slopes["treatments"] == 45).all()
    treatments = read_table(note_path(out, "S1", "lattice_treatments"))
    assert len(treatments) == 5 * 45

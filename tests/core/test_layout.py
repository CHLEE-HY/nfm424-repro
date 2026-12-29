"""Names of the output files and the descriptor definitions."""

from pathlib import Path

import pytest

from nfm424 import layout


def test_output_names():
    out = Path("out")
    assert layout.table_path(out, "1") == Path("out/tables/table_1.csv")
    assert layout.table_path(out, "S4", "learning") == Path("out/tables/table_S4_learning.csv")
    assert layout.note_path(out, "S2", "tolerance") == Path("out/tables/note_S2_tolerance.csv")
    assert layout.figure_path(out, "S12c") == Path("out/figures/fig_S12c.csv")
    assert layout.intermediate_path(out, "x.csv") == Path("out/intermediate/x.csv")


@pytest.mark.parametrize("panel", ["6B", "fig6b", "S12_c", ""])
def test_other_panel_names_are_refused(panel):
    with pytest.raises(ValueError, match="not a figure panel"):
        layout.figure_path(Path("out"), panel)


def test_descriptors_are_complete_and_labelled_with_units():
    assert list(layout.DESCRIPTORS) == [f"D{i:02d}" for i in range(1, 20)]
    assert all(key == item.key for key, item in layout.DESCRIPTORS.items())
    assert layout.DESCRIPTORS["D01"].label.endswith("(Å)")
    assert layout.DESCRIPTORS["D07"].label == layout.DESCRIPTORS["D07"].symbol

"""Figure files."""

import matplotlib.pyplot as plt
import pandas as pd

from nfm424 import plotting
from nfm424.layout import DESCRIPTORS


def draw(out):
    frame = pd.DataFrame({"cycle": [1, 2, 3], "capacity_mAh_g": [3.0, 2.0, 1.0]})
    figure, axes = plotting.subplots()
    axes.plot(frame["cycle"], frame["capacity_mAh_g"], color=plotting.DOPANT_COLORS["Ti"])
    axes.set(xlabel=DESCRIPTORS["D04"].label, ylabel=plotting.CAPACITY_LABEL)
    return plotting.save_figure(figure, frame, out, "6d")


def test_every_figure_has_three_reproducible_files(tmp_path):
    first, second = draw(tmp_path / "a"), draw(tmp_path / "b")
    for suffix in (".csv", ".png", ".pdf"):
        assert first.with_suffix(suffix).read_bytes() == second.with_suffix(suffix).read_bytes()
    assert not plt.get_fignums()


def test_all_descriptor_labels_render(tmp_path):
    figure, axes = plotting.subplots()
    for i, descriptor in enumerate(DESCRIPTORS.values()):
        axes.text(0, i / 19, descriptor.label)
    figure.savefig(tmp_path / "labels.png")
    plt.close(figure)

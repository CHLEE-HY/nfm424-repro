"""Sample names and nominal compositions."""

import re

import pytest

from nfm424.experiment.constants import IONIC_RADIUS


def test_names_and_contents(samples):
    assert len(samples.names) == 25
    assert samples.names[0] == samples.undoped
    assert samples.split(samples.undoped) == ("", 0)
    assert [samples.split(s) for s in samples.series("Hf")] == [("Hf", 3), ("Hf", 5), ("Hf", 7)]


def test_every_formula_has_one_transition_metal_per_sodium(samples):
    for name in samples.names:
        formula = samples.formula(name)
        fractions = [float(x) for x in re.findall(r"[A-Z][a-z]?(0\.\d+)", formula)]
        assert sum(fractions) == pytest.approx(1), formula
    assert samples.formula("Ti3") == "Na(Ni0.4Fe0.2Mn0.37Ti0.03)O2"
    assert samples.formula("Mg7") == "Na(Ni0.33Mg0.07Fe0.2Mn0.4)O2"


def test_layer_radius_is_the_weighted_mean(samples):
    expected = sum(s["fraction"] * IONIC_RADIUS[s["ion"]] for s in samples.host.values())
    assert samples.layer_radius() == pytest.approx(expected)

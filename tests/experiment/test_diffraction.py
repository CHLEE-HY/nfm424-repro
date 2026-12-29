"""Peak fits, lattice parameters and extra peaks on patterns with known answers."""

import numpy as np
import pytest

from nfm424.experiment.diffraction import analyse, area_ratios
from nfm424.experiment.extra_peaks import fit_gaussian, highest_point, window_area
from nfm424.experiment.reflections import fit_pattern, nio_position, refine_lattice


def test_window_area_ignores_a_linear_background():
    x = np.linspace(20, 30, 2001)
    triangle = np.clip(1 - np.abs(x - 25) / 0.2, 0, None)
    area = window_area((x, 3 + 0.5 * x + 7 * triangle), 25, 0.35)
    assert area == pytest.approx(7 * 0.2, rel=1e-3)
    assert window_area((x, 3 + 0.5 * x), 25, 0.35) == pytest.approx(0, abs=1e-9)


def test_highest_point_stays_in_the_range():
    x = np.linspace(0, 10, 101)
    assert highest_point((x, x), 2, 5) == pytest.approx(4.9)


def test_gaussian_position_height_and_width():
    x = np.arange(23, 26, 0.02)
    y = 100 + 50 * np.exp(-4 * np.log(2) * (x - 24.45) ** 2 / 0.2**2)
    y += np.random.default_rng(1).normal(0, 1, len(x))
    found = fit_gaussian((x, y), 24.4, 23.6, 25.2)
    assert found.position == pytest.approx(24.45, abs=0.01)
    assert found.fwhm == pytest.approx(0.2, rel=0.1)
    assert found.height == pytest.approx(50, rel=0.05)
    assert 30 < found.height_over_noise < 80


def test_nio_positions():
    assert nio_position("NiO111") == pytest.approx(37.25, abs=0.05)
    assert nio_position("NiO200") == pytest.approx(43.3, abs=0.05)


@pytest.mark.parametrize("a", [2.96, 2.975])
def test_lattice_parameters_are_recovered(make_pattern, settings, a):
    fitted = fit_pattern(make_pattern(a=a), "", settings["xrd"])
    lattice = refine_lattice(fitted, settings["xrd"]["lattice"]["min_position_error"])
    assert lattice.reflections == 10
    assert lattice.a == pytest.approx(a, abs=1e-3)
    assert lattice.c == pytest.approx(16.1, abs=1e-2)
    assert fitted["104"].fwhm == pytest.approx(0.2, rel=0.05)


def test_zero_shift_is_removed(make_pattern, settings):
    x, y = make_pattern()
    fitted = fit_pattern((x + 0.05, y), "", settings["xrd"])
    error = settings["xrd"]["lattice"]["min_position_error"]
    shifted = refine_lattice(fitted, error, zero_shift=0.05)
    refined = refine_lattice(fitted, error, refine_zero=True)
    assert shifted.a == pytest.approx(2.97, abs=1e-3)
    assert refined.a == pytest.approx(2.97, abs=1e-3)


def test_apparent_intercept(make_pattern, samples, settings):
    # The extra peak grows in proportion to (content - 1).
    names = samples.with_undoped("Ge")
    patterns = {s: make_pattern(samples.split(s)[1], s != samples.undoped) for s in names}
    fits = {s: fit_pattern(p, "", settings["xrd"]) for s, p in patterns.items()}
    settings["xrd"]["integrated_peaks"] = {"Ge": [24.4]}
    table = area_ratios(patterns, fits, samples, settings["xrd"])
    assert table["intercept_mol_pct"].to_numpy() == pytest.approx(1, abs=0.1)
    settings["xrd"]["area"]["without_intercept"] = ["Ge"]
    table = area_ratios(patterns, fits, samples, settings["xrd"])
    assert table["intercept_mol_pct"].isna().all()


def test_unknown_sample_in_the_classification_is_refused(tmp_path, samples, settings):
    settings["xrd"]["extra_reflections_identified"] = ["Hf4"]
    with pytest.raises(ValueError, match="Hf4"):
        analyse(tmp_path, samples, settings["xrd"])

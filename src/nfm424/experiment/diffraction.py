"""Analysis of the 25 diffraction patterns: extra peaks, area ratios and lattice trends."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import linregress

from nfm424 import layout
from nfm424.experiment.extra_peaks import fit_gaussian, highest_point, window_area
from nfm424.experiment.reflections import (
    DOUBLET,
    SINGLE,
    SYMMETRIC,
    Lattice,
    Pattern,
    Reflection,
    fit_pattern,
    nio_position,
    refine_lattice,
)
from nfm424.experiment.samples import SampleSet
from nfm424.io import read_table

REFERENCE = "reference"
WIDE_WINDOW = "wide (003) window"
FITTED_AREA = "fitted (003) area"

# Treatments of the reflection positions compared in the check of the lattice trends.
REFLECTION_SETS = {
    "all accepted": None,
    "seven strongest": ("003", "006", "101", "012", "104", "107", "018"),
    "seven strongest without 003": ("006", "101", "012", "104", "107", "018"),
}
ZERO_SHIFTS = ("none", "NiO mean", "NiO 200", "NiO 200 as displacement", "refined")


def load_patterns(data: Path, samples: SampleSet) -> dict[str, Pattern]:
    """Read `xrd/patterns.csv`; readings at the same angle are averaged.

    Returns
    -------
    dict
        Sample -> (2-theta in degrees, intensity in counts).
    """
    table = read_table(data / layout.XRD / "patterns.csv")
    mean = table.groupby(["sample", "two_theta_deg"])["intensity_counts"].mean()
    missing = set(samples.names) - set(mean.index.get_level_values("sample"))
    if missing:
        raise ValueError(f"xrd/patterns.csv has no pattern of {sorted(missing)}")
    return {
        name: (mean[name].index.to_numpy(), mean[name].to_numpy(float)) for name in samples.names
    }


def extra_peak_screen(
    patterns: dict[str, Pattern], samples: SampleSet, settings: dict[str, Any]
) -> pd.DataFrame:
    """Screen every pattern numerically for extra peaks at the positions given in the settings.

    Returns
    -------
    DataFrame
        One row per sample and tested position. `flagged_by_screen` is true for a doped sample
        whose peak reaches `sample_sigma` while the undoped pattern stays below `undoped_sigma`.
    """
    rule = settings["detection"]
    table = pd.DataFrame(
        [
            {"sample": name, "tested_deg": tested}
            | asdict(fit_gaussian(patterns[name], tested, low, high))
            for name in samples.names
            for tested, low, high in rule["positions"]
        ]
    )
    undoped = table[table["sample"] == samples.undoped].set_index("tested_deg")
    clean = table["tested_deg"].map(undoped["height_over_noise"]) < rule["undoped_sigma"]
    strong = table["height_over_noise"] >= rule["sample_sigma"]
    table["flagged_by_screen"] = strong & clean & (table["sample"] != samples.undoped)
    return table.rename(
        columns={"position": "position_deg", "fwhm": "fwhm_deg", "height": "height_counts"}
    )


def area_ratios(
    patterns: dict[str, Pattern],
    fits: dict[str, dict[str, Reflection]],
    samples: SampleSet,
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Extra-peak area over the O3 (003) area, less the undoped ratio, with its linear fit.

    Returns
    -------
    DataFrame
        One row per integrated peak, analysis and content. The analyses differ in the (003) area:
        same window as the extra peak, wider window, or fitted profile. `intercept_mol_pct` is the
        content at which the fitted line crosses zero.
    """
    rule = settings["area"]
    main = {name: highest_point(p, *rule["search_003"]) for name, p in patterns.items()}
    denominators = {
        REFERENCE: {s: window_area(p, main[s], rule["half_width"]) for s, p in patterns.items()},
        WIDE_WINDOW: {
            s: window_area(p, main[s], rule["wide_half_width"]) for s, p in patterns.items()
        },
        FITTED_AREA: {s: fits[s]["003"].area for s in patterns},
    }
    rows = []
    for dopant, peaks in settings["integrated_peaks"].items():
        for peak in peaks:
            numerator = {
                s: window_area(patterns[s], peak, rule["half_width"])
                for s in samples.with_undoped(dopant)
            }
            for analysis, denominator in denominators.items():
                ratio = {s: area / denominator[s] for s, area in numerator.items()}
                values = [ratio[s] - ratio[samples.undoped] for s in samples.series(dopant)]
                line = linregress(samples.contents, values)
                rows += [
                    {
                        "dopant": dopant,
                        "peak_deg": peak,
                        "analysis": analysis,
                        "content_mol_pct": content,
                        "area_ratio": value,
                        "slope_per_mol_pct": line.slope,
                        "intercept_mol_pct": -line.intercept / line.slope,
                    }
                    for content, value in zip(samples.contents, values, strict=True)
                ]
    table = pd.DataFrame(rows)
    fit_columns = ["slope_per_mol_pct", "intercept_mol_pct"]
    table.loc[table["dopant"].isin(rule["without_intercept"]), fit_columns] = np.nan
    return table


def zero_shift(fitted: dict[str, Reflection], treatment: str, min_height_over_rmse: float) -> float:
    """Shift of the NiO reflections from their expected positions in degrees.

    The mean of (111) and (200) needs both reflections to be strong and (111) to be separated from
    the neighbouring O3 (012); otherwise (200) alone is used.
    """
    if treatment in ("none", "refined"):
        return 0.0
    nio_111, nio_200, neighbour = fitted["NiO111"], fitted["NiO200"], fitted["012"]
    shift_200 = nio_200.position - nio_position("NiO200")
    if treatment != "NiO mean":
        return shift_200
    distance = abs(nio_111.position - neighbour.position)
    resolved = distance > (nio_111.fwhm + neighbour.fwhm) / 2
    strong = all(
        peak.height_over_rmse >= min_height_over_rmse and peak.height > 0
        for peak in (nio_111, nio_200)
    )
    if not (resolved and strong):
        return shift_200
    return (nio_111.position - nio_position("NiO111") + shift_200) / 2


def lattice_treatments(
    patterns: dict[str, Pattern],
    doublet: dict[str, dict[str, Reflection]],
    samples: SampleSet,
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Slope of `a` with content for every profile, reflection set and zero-shift treatment.

    Returns
    -------
    DataFrame
        One row per selected dopant and treatment; slopes in angstrom per mol%.
    """
    rule = settings["lattice"]
    names = [s for dopant in samples.selected for s in samples.series(dopant)]
    fits = {DOUBLET: doublet}
    for model in (SINGLE, SYMMETRIC):
        fits[model] = {
            s: fit_pattern(patterns[s], samples.split(s)[0], settings, model) for s in names
        }
    rows = []
    for dopant in samples.selected:
        for model, fitted in fits.items():
            # The symmetric profile takes the NiO positions from the split doublet.
            nio = fitted if model is SINGLE else doublet
            for set_name, reflections in REFLECTION_SETS.items():
                for treatment in ZERO_SHIFTS:
                    a = [
                        refine_lattice(
                            fitted[s],
                            rule["min_position_error"],
                            reflections,
                            zero_shift(nio[s], treatment, rule["min_height_over_rmse"]),
                            displacement=treatment == "NiO 200 as displacement",
                            refine_zero=treatment == "refined",
                        ).a
                        for s in samples.series(dopant)
                    ]
                    rows.append(
                        {
                            "dopant": dopant,
                            "profile": model.name,
                            "reflections": set_name,
                            "zero_shift": treatment,
                            "slope_angstrom_per_mol_pct": linregress(samples.contents, a).slope,
                        }
                    )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Diffraction:
    """Results of the diffraction analysis.

    Attributes
    ----------
    patterns : dict
        Sample -> (2-theta in degrees, intensity in counts).
    fits : dict
        Sample -> reflection name -> fitted peak.
    lattice : dict
        Sample -> lattice parameters of the O3 phase.
    screen : DataFrame
        Result of `extra_peak_screen`.
    identified : tuple of str
        Samples classified by inspection as showing extra reflections, from the settings.
    areas : DataFrame
        Result of `area_ratios`.
    treatments : DataFrame
        Result of `lattice_treatments`.
    phases : dict
        Dopant -> impurity phase assigned to its extra peaks.
    """

    patterns: dict[str, Pattern]
    fits: dict[str, dict[str, Reflection]]
    lattice: dict[str, Lattice]
    screen: pd.DataFrame
    identified: tuple[str, ...]
    areas: pd.DataFrame
    treatments: pd.DataFrame
    phases: dict[str, str]

    def flagged(self, sample: str) -> pd.DataFrame:
        """Return the positions at which the numerical screen flags a sample."""
        return self.screen[(self.screen["sample"] == sample) & self.screen["flagged_by_screen"]]

    def criterion_met(self, sample: str) -> bool:
        """Return whether a sample is classified as free of extra reflections."""
        return sample not in self.identified


def analyse(data: Path, samples: SampleSet, settings: dict[str, Any]) -> Diffraction:
    """Read the patterns and run the complete diffraction analysis.

    Parameters
    ----------
    data : Path
        Data folder.
    samples : SampleSet
        Samples to evaluate.
    settings : dict
        Section `xrd` of the settings.
    """
    identified = tuple(settings["extra_reflections_identified"])
    unknown = set(identified) - set(samples.doped)
    if unknown:
        raise ValueError(f"extra_reflections_identified names unknown samples: {sorted(unknown)}")
    patterns = load_patterns(data, samples)
    phases = read_table(data / layout.XRD / "assigned_phases.csv")
    fits = {s: fit_pattern(p, samples.split(s)[0], settings) for s, p in patterns.items()}
    error = settings["lattice"]["min_position_error"]
    return Diffraction(
        patterns=patterns,
        fits=fits,
        lattice={s: refine_lattice(fitted, error) for s, fitted in fits.items()},
        screen=extra_peak_screen(patterns, samples, settings),
        identified=identified,
        areas=area_ratios(patterns, fits, samples, settings),
        treatments=lattice_treatments(patterns, fits, samples, settings),
        phases=dict(zip(phases["dopant"], phases["phase"], strict=True)),
    )

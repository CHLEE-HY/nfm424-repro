"""Tables S5 and S6 and the values given in Supplementary Notes S1 and S2."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import linregress

from nfm424.experiment.constants import IONIC_RADIUS
from nfm424.experiment.diffraction import Diffraction
from nfm424.experiment.electrochemistry import (
    A_DISCHARGE,
    B_DISCHARGE,
    B_FIRST_DISCHARGE,
    Electrochemistry,
    classify,
    rate_metric,
    relative_change,
)
from nfm424.experiment.samples import SampleSet
from nfm424.io import write_table
from nfm424.layout import note_path, table_path


def table_s5(samples: SampleSet, diffraction: Diffraction) -> pd.DataFrame:
    """Nominal compositions, ionic radii and the classification by the XRD criterion.

    Radii are compared with the mean of the transition-metal layer and with the replaced ion for
    the selected dopants only, as in the substitution conditions of the model.
    """
    layer = samples.layer_radius()
    rows = []
    for name in samples.names:
        dopant, content = samples.split(name)
        row = {"sample": name, "content_mol_pct": content, "composition": samples.formula(name)}
        if dopant:
            ion = samples.host[samples.replaced(dopant)]["ion"]
            row |= {"replaced_ion": ion, "dopant": dopant, "valence": ion[-2:]}
            row["xrd_criterion_met"] = diffraction.criterion_met(name)
        if dopant in samples.selected:
            radius = IONIC_RADIUS[dopant + ion[-2:]]
            row["ionic_radius_angstrom"] = radius
            row["radius_vs_layer_mean_pct"] = 100 * (radius / layer - 1)
            row["radius_vs_replaced_ion_pct"] = 100 * (radius / IONIC_RADIUS[ion] - 1)
        rows.append(row)
    columns = [
        "sample",
        "replaced_ion",
        "dopant",
        "valence",
        "ionic_radius_angstrom",
        "radius_vs_layer_mean_pct",
        "radius_vs_replaced_ion_pct",
        "content_mol_pct",
        "composition",
        "xrd_criterion_met",
    ]
    return pd.DataFrame(rows)[columns]


def table_s6(cells: Electrochemistry) -> pd.DataFrame:
    """Metrics of both cells in the column order of the paper, without rounding."""
    leading = [
        "A_0.1C_charge_mAh_g",
        A_DISCHARGE,
        "A_0.1C_ICE_pct",
        "B_0.1C_charge_mAh_g",
        B_DISCHARGE,
        "B_0.1C_ICE_pct",
    ]
    others = cells.metrics.columns.drop([*leading, B_FIRST_DISCHARGE, "cycling_source"])
    return cells.metrics[[*leading, *others, "cycling_source"]].reset_index()


def table_s6_change(cells: Electrochemistry, samples: SampleSet) -> pd.DataFrame:
    """Change of the first-cycle capacity at each rate against the undoped sample in percent."""
    columns = {B_FIRST_DISCHARGE: cells.steps[0]}
    columns |= {rate_metric(step): step for step in cells.steps[1:]}
    values = cells.metrics[list(columns)].rename(columns=lambda c: f"change_{columns[c]}_pct")
    return values.apply(relative_change, reference=samples.undoped).reset_index()


def screen_table(diffraction: Diffraction, samples: SampleSet) -> pd.DataFrame:
    """Numerical screen for extra peaks beside the classification used in Table S5."""
    table = diffraction.screen.copy()
    met = {name: diffraction.criterion_met(name) for name in samples.doped}
    table["xrd_criterion_met"] = table["sample"].map(met)
    return table


def reflection_table(diffraction: Diffraction) -> pd.DataFrame:
    """All fitted peaks: position and width in degrees, height in counts."""
    rows = [
        {"sample": sample, "peak": name} | asdict(peak)
        for sample, fitted in diffraction.fits.items()
        for name, peak in fitted.items()
    ]
    units = {
        "position": "position_deg",
        "position_error": "position_error_deg",
        "fwhm": "fwhm_deg",
        "height": "height_counts",
        "area": "area_counts_deg",
    }
    return pd.DataFrame(rows).rename(columns=units)


def lattice_table(diffraction: Diffraction) -> pd.DataFrame:
    """Lattice parameters of every sample in angstrom."""
    rows = [{"sample": s} | asdict(lattice) for s, lattice in diffraction.lattice.items()]
    units = {"a": "a_angstrom", "c": "c_angstrom", "a_error": "a_error_angstrom"}
    return pd.DataFrame(rows).rename(columns=units)


def lattice_slopes(diffraction: Diffraction, samples: SampleSet) -> pd.DataFrame:
    """Slope of `a` with content, its standard error, and its range over all treatments."""
    column = "slope_angstrom_per_mol_pct"
    spread = diffraction.treatments.groupby("dopant")[column]
    rows = []
    for dopant in samples.selected:
        line = linregress(
            samples.contents, [diffraction.lattice[s].a for s in samples.series(dopant)]
        )
        slopes = spread.get_group(dopant)
        rows.append(
            {
                "dopant": dopant,
                column: line.slope,
                "slope_error_angstrom_per_mol_pct": line.stderr,
                "smallest_slope_all_treatments": slopes.min(),
                "largest_slope_all_treatments": slopes.max(),
                "treatments": len(slopes),
            }
        )
    return pd.DataFrame(rows)


def intercept_table(diffraction: Diffraction) -> pd.DataFrame:
    """Apparent zero-area intercept of every integrated peak and analysis in mol%."""
    columns = ["dopant", "peak_deg", "analysis", "intercept_mol_pct"]
    return diffraction.areas[columns].dropna().drop_duplicates(ignore_index=True)


def tolerance_table(cells: Electrochemistry, settings: dict[str, Any]) -> pd.DataFrame:
    """Empirical tolerance from the pairs in use and from two other choices of pairs."""
    without = settings["tolerance"]["sensitivity_without"]
    return pd.DataFrame(
        [
            {
                "samples": label,
                "pairs": result.pairs,
                "sd_mAh_g": result.sd,
                "tolerance_mAh_g": result.value,
            }
            for label, result in (
                ("pairs in use", cells.tolerance),
                (f"without {without}", cells.tolerance_reduced),
                ("all recorded pairs", cells.tolerance_recorded),
            )
        ]
    )


def capacity_changes(cells: Electrochemistry, samples: SampleSet) -> pd.DataFrame:
    """First 0.1C discharge of both cells and the class of the change against undoped.

    `change_mAh_g` compares cell B with the undoped cell B. The two class columns use the tolerance
    from the pairs in use and the reduced one.
    """
    first = cells.metrics[B_FIRST_DISCHARGE]
    change = (first - first[samples.undoped]).drop(samples.undoped)
    table = pd.DataFrame(
        {
            B_FIRST_DISCHARGE: first,
            "A_minus_B_mAh_g": cells.differences,
            "pair_used": cells.pair_used,
            "change_mAh_g": change.reindex(first.index),
        }
    )
    for column, limit in (
        ("class", cells.tolerance.value),
        ("class_reduced_tolerance", cells.tolerance_reduced.value),
    ):
        table[column] = change.map(lambda x, limit=limit: classify(x, limit))
    return table.reset_index()


def write_tables(
    out: Path,
    samples: SampleSet,
    settings: dict[str, Any],
    cells: Electrochemistry,
    diffraction: Diffraction,
) -> None:
    """Write Tables S5 and S6 and the values of Notes S1 and S2 as CSV files."""
    electrochemistry = settings["electrochemistry"]
    write_table(table_s5(samples, diffraction), table_path(out, "S5"))
    write_table(table_s6(cells), table_path(out, "S6"))
    write_table(table_s6_change(cells, samples), table_path(out, "S6", "change"))
    notes = {
        ("S1", "extra_peaks"): screen_table(diffraction, samples),
        ("S1", "intercepts"): intercept_table(diffraction),
        ("S1", "reflections"): reflection_table(diffraction),
        ("S1", "lattice"): lattice_table(diffraction),
        ("S1", "lattice_slopes"): lattice_slopes(diffraction, samples),
        ("S1", "lattice_treatments"): diffraction.treatments,
        ("S2", "tolerance"): tolerance_table(cells, electrochemistry),
        ("S2", "capacity_change"): capacity_changes(cells, samples),
    }
    for (number, suffix), frame in notes.items():
        write_table(frame, note_path(out, number, suffix))

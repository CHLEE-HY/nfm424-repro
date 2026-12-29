"""Capacities, efficiencies, retention and the empirical tolerance from the two cells per powder.

Cell A is the cycling cell and cell B the rate cell. Capacities are in mAh per gram of active
material and ratios in percent.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nfm424 import layout
from nfm424.experiment.constants import ATOMIC_WEIGHT, COULOMB_PER_MAH, FARADAY
from nfm424.experiment.samples import SampleSet
from nfm424.io import read_table

DISCHARGE = "discharge_capacity_mAh_g"
CHARGE = "charge_capacity_mAh_g"
EFFICIENCY = "coulombic_efficiency_pct"
EXPORT, SUMMARY = "cycler export", "laboratory summary"
FIRST_RATE = "0.1C"

# Metric names used by the tables and figures: A is the cycling cell, B the rate cell.
A_DISCHARGE = "A_0.1C_discharge_mAh_g"
A_RETENTION = "A_retention_pct"
B_DISCHARGE = "B_0.1C_discharge_mAh_g"  # reported cycle
B_FIRST_DISCHARGE = "B_0.1C_first_discharge_mAh_g"  # always the first cycle
B_RECOVERY = "B_recovery_pct"


def cycle_metric(cycle: int) -> str:
    """Return the metric name of the discharge capacity of cell A at a 0.5C cycle."""
    return f"A_cycle_{cycle}_discharge_mAh_g"


def rate_metric(step: str) -> str:
    """Return the metric name of the discharge capacity of cell B at a rate such as "10C"."""
    return f"B_{step}_discharge_mAh_g"


@dataclass(frozen=True)
class Records:
    """Tables of `data/electrochem`, described in docs/data_format.md."""

    profiles: pd.DataFrame
    cycling: pd.DataFrame
    rate: pd.DataFrame
    summary: pd.DataFrame
    graph: pd.DataFrame


def load_records(data: Path) -> Records:
    """Read the electrochemical input tables below the data folder."""
    folder = data / layout.ELECTROCHEM
    return Records(
        profiles=read_table(folder / "voltage_profiles.csv"),
        cycling=read_table(folder / "cycling.csv"),
        rate=read_table(folder / "rate_capability.csv"),
        summary=read_table(folder / "cycling_summary.csv"),
        graph=read_table(folder / "cycling_graph.csv"),
    )


def rate_protocol(rate: pd.DataFrame, repeats: int) -> list[str]:
    """Rates of the rate test in order, without the final return to the first rate.

    Raises
    ------
    ValueError
        If samples differ in protocol, the test does not start at 0.1C, or a rate does not have
        `repeats` consecutive cycles.
    """
    protocols = {tuple(part) for _, part in rate.groupby("sample")["c_rate"]}
    if len(protocols) != 1:
        raise ValueError(f"rate_capability.csv holds {len(protocols)} different protocols")
    sequence = protocols.pop()
    steps = list(sequence[:-1:repeats])
    if steps[0] != FIRST_RATE or sequence != (*np.repeat(steps, repeats), steps[0]):
        raise ValueError(f"unexpected rate protocol: {sequence}")
    return steps


def curve_end_points(profiles: pd.DataFrame, cell: str) -> pd.DataFrame:
    """Capacity at the end of each curve of a cell; columns are (rate, "charge"/"discharge")."""
    part = profiles[profiles["cell"] == cell]
    ends = part.groupby(["sample", "c_rate", "step"], sort=False)["capacity_mAh_g"].last()
    return ends.unstack(["c_rate", "step"])


def cycling_cell_metrics(records: Records, samples: SampleSet, settings: dict) -> pd.DataFrame:
    """Metrics of cell A; empty where no measurement exists or a rule excludes it.

    Parameters
    ----------
    records : Records
        Input tables.
    samples : SampleSet
        Samples to evaluate.
    settings : dict
        Section `electrochemistry` of the settings.
    """
    ends = curve_end_points(records.profiles, "A").reindex(samples.names)
    table = pd.DataFrame(index=pd.Index(samples.names, name="sample"))
    first_cycle = ends[FIRST_RATE].copy()
    first_cycle.loc[settings["excluded_first_cycle_cell_a"]["samples"]] = np.nan
    table["A_0.1C_charge_mAh_g"] = first_cycle["charge"]
    table[A_DISCHARGE] = first_cycle["discharge"]
    table["A_0.1C_ICE_pct"] = 100 * first_cycle["discharge"] / first_cycle["charge"]
    table["A_0.2C_discharge_mAh_g"] = ends["0.2C", "discharge"]
    table["A_0.5C_curve_discharge_mAh_g"] = ends["0.5C", "discharge"]

    last_cycle = settings["retention_cycles"]
    cycles = records.cycling.pivot(index="cycle", columns="sample", values=DISCHARGE)
    cycles = cycles.reindex(range(1, last_cycle + 1))
    if cycles.isna().any(axis=None):
        raise ValueError(f"cycling.csv: cycles 1 to {last_cycle} are incomplete")
    first = cycles.loc[1].reindex(samples.names)
    last = cycles.loc[last_cycle].reindex(samples.names)
    from_summary = settings["cycling_from_summary"]["samples"]
    printed = records.summary.set_index("sample").loc[from_summary]
    first.loc[from_summary] = printed["first_discharge_mAh_g"]
    offset = (first - table["A_0.5C_curve_discharge_mAh_g"]).abs()
    if (offset >= settings["max_link_difference"]).any():
        raise ValueError(f"cycle 1 and the 0.5C curve differ: {offset.idxmax()}")

    # The summary is rounded; the curve gives cycle 1 with full precision.
    first.loc[from_summary] = table.loc[from_summary, "A_0.5C_curve_discharge_mAh_g"]
    last.loc[from_summary] = first.loc[from_summary] * printed["retention_pct"] / 100
    retention = 100 * last / first
    retention.loc[from_summary] = printed["retention_pct"]
    table[cycle_metric(1)] = first
    table[cycle_metric(last_cycle)] = last
    table[A_RETENTION] = retention
    table["cycling_source"] = [SUMMARY if s in from_summary else EXPORT for s in samples.names]
    return table


def rate_cell_metrics(records: Records, samples: SampleSet, settings: dict) -> pd.DataFrame:
    """Metrics of cell B from the first cycle at each rate.

    `B_0.1C_discharge_mAh_g` is the reported 0.1C capacity, for which the settings may name another
    cycle; `B_0.1C_first_discharge_mAh_g` is always the first cycle.
    """
    repeats = settings["cycles_per_rate"]
    steps = rate_protocol(records.rate, repeats)
    cycles = records.rate.set_index(["sample", "cycle"])
    discharge = cycles[DISCHARGE].unstack().loc[samples.names]
    first_cycle = {step: 1 + repeats * i for i, step in enumerate(steps)}
    opening = cycles.xs(1, level="cycle").loc[samples.names]

    table = pd.DataFrame(index=discharge.index)
    # Files without a charge column give the efficiency, from which the charge follows.
    derived = 100 * opening[DISCHARGE] / opening[EFFICIENCY]
    table["B_0.1C_charge_mAh_g"] = opening[CHARGE].fillna(derived)
    chosen = settings["reported_first_rate_cycle"]
    table[B_DISCHARGE] = [discharge.loc[s, chosen.get(s, 1)] for s in samples.names]
    table["B_0.1C_ICE_pct"] = opening[EFFICIENCY]
    for step in steps[1:]:
        table[rate_metric(step)] = discharge[first_cycle[step]]
    final = discharge[discharge.columns.max()]
    table[B_RECOVERY] = 100 * final / discharge[1]
    table[B_FIRST_DISCHARGE] = discharge[1]
    return table


def relative_change(values: pd.Series, reference: str) -> pd.Series:
    """Change of every sample against the reference sample in percent."""
    return 100 * (values / values[reference] - 1)


@dataclass(frozen=True)
class Tolerance:
    """Empirical tolerance of the 0.1C capacity.

    Attributes
    ----------
    pairs : int
        Number of samples with both cells.
    sd : float
        Sample standard deviation of the difference between cells A and B in mAh/g.
    value : float
        Tolerance in mAh/g.
    """

    pairs: int
    sd: float
    value: float


def tolerance(differences: pd.Series, z: float) -> Tolerance:
    """Tolerance z x SD from the A-B differences; missing differences are left out."""
    used = differences.dropna()
    sd = float(np.std(used.to_numpy(), ddof=1))
    return Tolerance(len(used), sd, z * sd)


def classify(change: float, limit: float) -> str:
    """Class of a capacity change: "within" the limit, "increase" or "decrease"."""
    if abs(change) < limit:
        return "within"
    return "increase" if change > 0 else "decrease"


def dilution_benchmarks(capacity: float, samples: SampleSet, settings: dict) -> pd.DataFrame:
    """Capacity change expected when the dopant on the Ni site stores no charge.

    Parameters
    ----------
    capacity : float
        0.1C discharge capacity of the undoped sample in mAh/g.
    samples : SampleSet
        Gives the host composition and the contents.
    settings : dict
        Section `electrochemistry.dilution` of the settings.

    Returns
    -------
    DataFrame
        Index: content in mol% from 0. `two_electron`: each replaced Ni takes away the charge of
        `electrons_per_ni` electrons. `proportional`: the capacity follows the Ni content. Both
        are changes against the undoped sample in percent and include the change in molar mass.
    """
    content = np.array([0, *samples.contents])
    x, nickel = content / 100, samples.host["Ni"]["fraction"]
    metals = sum(site["fraction"] * ATOMIC_WEIGHT[e] for e, site in samples.host.items())
    molar_mass = ATOMIC_WEIGHT["Na"] + metals + 2 * ATOMIC_WEIGHT["O"]
    doped_mass = molar_mass + x * (ATOMIC_WEIGHT[settings["dopant"]] - ATOMIC_WEIGHT["Ni"])
    lost = x * settings["electrons_per_ni"] * FARADAY / COULOMB_PER_MAH  # mAh/mol
    remaining = {
        "two_electron": 1 - lost / (capacity * molar_mass),
        "proportional": 1 - x / nickel,
    }
    index = pd.Index(content, name="content_mol_pct")
    return pd.DataFrame(
        {name: 100 * (share * molar_mass / doped_mass - 1) for name, share in remaining.items()},
        index=index,
    )


@dataclass(frozen=True)
class Electrochemistry:
    """Input tables and everything derived from them.

    Attributes
    ----------
    records : Records
        Input tables.
    steps : list of str
        Rates of the rate test, such as "0.1C".
    metrics : DataFrame
        One row per sample; the columns are those of Table S6 plus the first 0.1C cycle.
    differences : Series
        First 0.1C discharge of cell A minus that of cell B in mAh/g for every recorded pair.
    pair_used : Series
        Whether a pair enters the tolerance; false for samples excluded by the settings.
    tolerance, tolerance_reduced, tolerance_recorded : Tolerance
        From the pairs in use, without the sample named in the settings, and from every recorded
        pair.
    """

    records: Records
    steps: list[str]
    metrics: pd.DataFrame
    differences: pd.Series
    pair_used: pd.Series
    tolerance: Tolerance
    tolerance_reduced: Tolerance
    tolerance_recorded: Tolerance


def analyse(data: Path, samples: SampleSet, settings: dict[str, Any]) -> Electrochemistry:
    """Read the electrochemical tables and compute all metrics.

    Parameters
    ----------
    data : Path
        Data folder.
    samples : SampleSet
        Samples to evaluate.
    settings : dict
        Section `electrochemistry` of the settings.
    """
    records = load_records(data)
    metrics = cycling_cell_metrics(records, samples, settings).join(
        rate_cell_metrics(records, samples, settings)
    )
    recorded = curve_end_points(records.profiles, "A")[FIRST_RATE, "discharge"]
    differences = recorded.reindex(samples.names) - metrics[B_FIRST_DISCHARGE]
    used = differences[metrics[A_DISCHARGE].notna()]
    rule = settings["tolerance"]
    return Electrochemistry(
        records=records,
        steps=rate_protocol(records.rate, settings["cycles_per_rate"]),
        metrics=metrics,
        differences=differences,
        pair_used=metrics[A_DISCHARGE].notna(),
        tolerance=tolerance(used, rule["z"]),
        tolerance_reduced=tolerance(used.drop(rule["sensitivity_without"]), rule["z"]),
        tolerance_recorded=tolerance(differences, rule["z"]),
    )

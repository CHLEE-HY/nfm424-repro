"""Metrics, sample-specific rules, tolerance and dilution benchmarks."""

import numpy as np
import pandas as pd
import pytest

from nfm424.experiment import electrochemistry as ec
from nfm424.io import MissingInputError


@pytest.fixture
def cells(data, samples, settings):
    return ec.analyse(data, samples, settings["electrochemistry"])


def test_only_the_named_sample_reports_the_third_cycle(cells, samples):
    first, reported = cells.metrics[ec.B_FIRST_DISCHARGE], cells.metrics[ec.B_DISCHARGE]
    assert first["Ge3"] - reported["Ge3"] == pytest.approx(10)  # two cycles of 5 mAh/g
    others = [s for s in samples.names if s != "Ge3"]
    pd.testing.assert_series_equal(first[others], reported[others], check_names=False)


def test_rate_metrics_use_the_first_cycle_at_each_rate(cells, samples):
    row = cells.metrics.loc[samples.undoped]
    assert cells.steps == ["0.1C", "0.2C", "0.5C", "1C", "2C", "3C", "5C", "7C", "10C"]
    assert row[ec.rate_metric("0.2C")] == pytest.approx(150 - 5 * 3)
    assert row[ec.rate_metric("10C")] == pytest.approx(150 - 5 * 24)
    assert row[ec.B_RECOVERY] == pytest.approx(100)


def test_missing_charge_follows_from_the_efficiency(data, samples, settings):
    records = ec.load_records(data)
    records.rate["charge_capacity_mAh_g"] = np.nan
    table = ec.rate_cell_metrics(records, samples, settings["electrochemistry"])
    assert table.loc["Ti3", "B_0.1C_charge_mAh_g"] == pytest.approx(149 / 0.8)


def test_retention(cells):
    assert cells.metrics.loc["Ti3", ec.A_RETENTION] == pytest.approx(71)
    assert cells.metrics.loc["Ti3", "cycling_source"] == ec.EXPORT


def test_printed_retention_gives_the_last_cycle(cells):
    row = cells.metrics.loc["Mg5"]
    assert row["cycling_source"] == ec.SUMMARY
    assert row[ec.A_RETENTION] == 71
    assert row[ec.cycle_metric(30)] == pytest.approx(0.71 * row[ec.cycle_metric(1)])


def test_cycle_file_of_another_cell_is_refused(data, samples, settings):
    records = ec.load_records(data)
    changed = records.cycling["sample"] == "Zr5"
    records.cycling.loc[changed, ec.DISCHARGE] += 1
    with pytest.raises(ValueError, match="Zr5"):
        ec.cycling_cell_metrics(records, samples, settings["electrochemistry"])


def test_missing_measurement_stays_empty(data, samples, settings):
    records = ec.load_records(data)
    profiles = records.profiles
    lost = (profiles["sample"] == "Ti3") & (profiles["c_rate"] == "0.1C")
    records = ec.Records(
        profiles[~lost], records.cycling, records.rate, records.summary, records.graph
    )
    table = ec.cycling_cell_metrics(records, samples, settings["electrochemistry"])
    assert table.loc["Ti3", ["A_0.1C_charge_mAh_g", ec.A_DISCHARGE, "A_0.1C_ICE_pct"]].isna().all()
    assert table.loc["Ti3", "A_0.2C_discharge_mAh_g"] > 0


def test_excluded_pair_is_reported_but_not_used(cells, samples):
    assert not cells.pair_used[samples.undoped]
    assert np.isfinite(cells.differences[samples.undoped])
    assert np.isnan(cells.metrics.loc[samples.undoped, ec.A_DISCHARGE])
    assert cells.tolerance.pairs == 24
    assert cells.tolerance_reduced.pairs == 23
    assert cells.tolerance_recorded.pairs == 25


def test_tolerance_is_z_times_the_sample_standard_deviation():
    result = ec.tolerance(pd.Series([1.0, 3.0, np.nan]), z=2)
    assert result.pairs == 2
    assert result.sd == pytest.approx(np.sqrt(2))
    assert result.value == pytest.approx(2 * np.sqrt(2))


def test_classes():
    assert [ec.classify(x, 5) for x in (-6, -5, 4.9, 5, 6)] == [
        "decrease",
        "decrease",
        "within",
        "increase",
        "increase",
    ]


def test_unexpected_rate_protocol_is_refused():
    rate = pd.DataFrame({"sample": "x", "c_rate": ["0.1C", "0.1C", "0.2C", "0.1C"]})
    assert ec.rate_protocol(rate.iloc[[0, 2, 3]], repeats=1) == ["0.1C", "0.2C"]
    with pytest.raises(ValueError, match="protocol"):
        ec.rate_protocol(rate, repeats=2)


def test_dilution_benchmarks(samples, settings):
    rule = settings["electrochemistry"]["dilution"] | {"dopant": "Ni"}  # no change in mass
    table = ec.dilution_benchmarks(120.0, samples, rule)
    assert (table.loc[0] == 0).all()
    assert table.loc[5, "proportional"] == pytest.approx(-100 * 0.05 / 0.4)
    slope = table["two_electron"] / table.index
    assert slope[3] == pytest.approx(slope[7])
    # The share lost is inversely proportional to the capacity of the undoped sample.
    half = ec.dilution_benchmarks(60.0, samples, rule)
    assert half.loc[7, "two_electron"] == pytest.approx(2 * table.loc[7, "two_electron"])


def test_missing_table_names_the_file(tmp_path):
    with pytest.raises(MissingInputError, match="voltage_profiles.csv"):
        ec.load_records(tmp_path)

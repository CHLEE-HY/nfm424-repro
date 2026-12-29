"""Synthetic tests for the descriptor, validation and design contracts."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfm424.io import MissingInputError, write_table
from nfm424.layout import IMPROVED, NOT_IMPROVED, NOT_MENTIONED
from nfm424.model.classifiers import folds, held_out
from nfm424.model.design import DOSE, objective, site_of, swarm
from nfm424.model.outcomes import no_gain, wilson
from nfm424.model.samples import Sample, outcomes, read_samples
from nfm424.model.screening import Ensemble, split_gain
from nfm424.model.settings import AXES, FEATURES, Settings
from nfm424.model.validation import auc_interval


@pytest.fixture
def settings():
    cfg = Settings.load(Path(__file__).resolve().parents[2] / "configs/model.toml")
    return replace(cfg, workers=1, bootstrap=12)


def test_outcome_priority():
    labels = pd.DataFrame(
        [[IMPROVED, NOT_IMPROVED], [NOT_MENTIONED, IMPROVED], [NOT_MENTIONED, NOT_MENTIONED]]
    )
    assert np.allclose(outcomes(labels), [0, 1, np.nan], equal_nan=True)


def test_missing_table(tmp_path):
    with pytest.raises(MissingInputError, match=r"absent.csv.*docs/data_format.md"):
        read_samples(tmp_path / "absent.csv")


def test_population_and_medians(tmp_path):
    frame = pd.DataFrame({name: np.ones(5) for name in FEATURES})
    frame["id"] = ["a", "b", "c", "d", "e"]
    frame["dopant"] = ["Ca", "Ca + F", "B", "B", "-"]
    frame["cations"] = ["Ca", "Ca", "B", "B", ""]
    frame["family"] = ["NCM", "NCM", "NCM", "NFM", "NCM"]
    frame["alkali"] = ["Li", "Li", "Li", "Na", "Li"]
    frame["host_formula"] = ""
    frame["D06"] = [np.nan, 0.012, 0.04, 0.09, 0.0]
    frame["D13"] = [np.nan, 1.4, 1.6, 1.8, 1.2]
    frame[AXES] = IMPROVED
    frame.loc[2, AXES] = NOT_MENTIONED
    rows = read_samples(write_table(frame, tmp_path / "sample.csv"))
    li = Sample.prepare(rows, "Li")
    assert li.groups.tolist() == ["a", "b"]
    assert li.rows.element.notna().tolist() == [True, False]
    assert li.rows.D06.iloc[0] == pytest.approx(0.026)
    assert li.rows.D13.iloc[0] == pytest.approx(1.5)
    assert Sample.prepare(rows, "Li", "Na").rows.D06.iloc[0] == pytest.approx(0.04)
    assert pd.isna(rows.D06.iloc[0])


def test_grouped_predictions_and_paired_bootstrap(settings):
    ids = np.repeat(np.arange(24), 2)
    y = np.tile([0, 1], 24)
    x = np.column_stack([ids, y])
    assignment = folds(ids, y, 4, settings.seed)
    assert np.array_equal(assignment[::2], assignment[1::2])
    assert np.array_equal(assignment, folds(ids, y, 4, settings.seed))
    assert np.bincount(assignment).tolist() == [12] * 4
    pred = held_out("Logistic regression", 1.0, x, y, assignment, settings)
    assert auc_interval(y, pred, ids, settings) == pytest.approx((1, 1, 1))
    assert auc_interval(y, pred, ids, settings, pred) == pytest.approx((0, 0, 0))
    assert np.isnan(auc_interval(np.ones(len(y)), pred, ids, settings)).all()


def test_gain_by_split_uses_every_node():
    f = "f" + str(FEATURES.index("D13"))
    nodes = pd.DataFrame(
        {
            "Feature": [f] * 5 + ["Leaf", "f0"],
            "Split": [1.2, 1.2, 1.5, 1.5, 1.5, np.nan, 1.5],
            "Gain": [7, 6, 9, 1, 2, 50, 50],
        }
    )
    assert list(split_gain(nodes, "D13").items()) == [(1.2, 13), (1.5, 12)]


class LinearScore:
    def predict_proba(self, x):
        p = x[:, DOSE]
        return np.column_stack([1 - p, p])


def test_grid_fraction_and_constrained_search(settings):
    model = Ensemble([LinearScore(), LinearScore()])
    base = np.zeros((2, len(FEATURES)))
    grid = np.array([[2.0, 4.0], [3.0, 6.0]])
    assert np.allclose(objective(model, base, grid), grid / 100)
    args = (model, base, np.array([True, False]), settings)
    x, p = swarm(*args)
    assert np.array_equal(p, swarm(*args)[1])
    assert x[0] == settings.search.x_mol_pct[1]
    assert p[0] == pytest.approx(x[0] / 100)
    assert p[1] == 0
    assert (base == 0).all()


def test_radius_and_valence():
    assert site_of(2, 0.98, 0.61, 1.1) == "Na⁺"
    assert site_of(2, 0.68, 0.61, 1.1) == "Ni²⁺"
    assert site_of(4, 0.5, 0.61, 1.1) == "Mn⁴⁺"
    assert site_of(5, 0.6, 0.61, 1.1) == "-"


def test_only_judged_known_compositions_enter_strata():
    f = pd.DataFrame(
        {
            "family": ["NCM"] * 4,
            "host_formula": ["a", "b", "c", None],
            "D07": [1] * 4,
            "D03": [2, 3, 4, 4],
            "D13": [1.1] * 4,
        }
    )
    for col in AXES:
        f[col] = [IMPROVED, NOT_MENTIONED, NOT_IMPROVED, IMPROVED]
    stats = no_gain(f, 1.3)
    assert stats.known.tolist()[:4] == [1, 1, 0, 0]
    assert stats.share.tolist()[:2] == [0, 100]
    assert stats.share.isna().sum() == 6
    assert wilson(0, 2)[0] == pytest.approx(0)

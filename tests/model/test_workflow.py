"""Exercise the classifiers and transfer analyses on made-up paper groups."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from nfm424.model.classifiers import compare
from nfm424.model.samples import Sample
from nfm424.model.settings import FEATURES, TREE, Settings
from nfm424.model.validation import transfer


def test_synthetic_paper_experiment():
    cfg = Settings.load(Path(__file__).resolve().parents[2] / "configs/model.toml")
    cfg = replace(
        cfg,
        grids={TREE: [1, 3], "Logistic regression": [1.0]},
        repeats=2,
        inner_folds=2,
        outer_folds=3,
        learning_repeats=2,
        bootstrap=10,
        workers=1,
        trees={"n_estimators": 6},
        host_families=["A", "B"],
    )
    rng = np.random.default_rng(cfg.seed)
    # Every paper reports a pair of experiments with opposite labels.
    papers = np.repeat(np.arange(60), 2)
    labels = np.tile([0, 1], 60)
    rows = pd.DataFrame(rng.normal(size=(len(papers), len(FEATURES))), columns=FEATURES)
    rows["id"] = papers
    rows["family"] = np.where(papers % 2 == 0, "A", "B")
    rows["alkali"] = np.where(papers < 48, "Li", "Na")
    rows["outcome"] = labels
    rows["D02"] = labels
    li = Sample.prepare(rows, "Li")
    sodium = Sample.prepare(rows, "Na")
    combined = Sample.prepare(rows, "Li", "Na")
    depth, outputs = compare(combined, cfg)
    assert len(outputs["fig_S3a"]) == cfg.repeats * len(cfg.grids)
    for counts in outputs["table_S3"].counts:
        assert sum(counts) == cfg.outer_folds * cfg.repeats
    predictions, tables = transfer(li, sodium, combined, depth, cfg)
    assert predictions.shape == li.y.shape
    assert tables["table_S4"].auc.eq(1).all()
    assert tables["table_S4_holdout"].test.sum() == len(li.rows)
    assert tables["table_S4_learning"].papers.tolist() == [12, 12, 12, 32]

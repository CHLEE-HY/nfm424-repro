"""Single-alkali models and paper-level comparisons for Figure S4."""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nfm424.model import classifiers, design, validation
from nfm424.model.samples import Sample
from nfm424.model.settings import TREE, Settings


def learning_curve(pooled: Sample, sodium: Sample, settings: dict, cfg: Settings) -> pd.DataFrame:
    """Estimate AUC on held-out Li papers across training set sizes.

    Whole papers are subsampled after joint imputation for Li. Na training
    uses the sodium-only medians. Uncertainty is the sample standard deviation.
    """
    li = Sample(pooled.rows.loc[pooled.rows.alkali.eq("Li")].reset_index(drop=True))
    count = sodium.rows.id.nunique()
    plans = [("Li_random", m * count) for m in settings["sample_multipliers"]]
    plans.extend([("Li_full", None), ("Li_Na_mix", count), ("Na", count)])
    labels = {"Li_random": "random", "Li_full": "random", "Li_Na_mix": "na_like", "Na": "na"}
    jobs = [(pool, n, r) for pool, n in plans for r in range(cfg.learning_repeats)]
    trials = Parallel(n_jobs=cfg.workers, prefer="threads")(
        delayed(validation.learning_trial)(r, pool, li, sodium, settings["depth"], cfg, n)
        for pool, n, r in jobs
    )
    frame = pd.DataFrame(
        [(labels[pool], *trial) for (pool, _, _), trial in zip(jobs, trials, strict=True)],
        columns=["mode", "papers", "auc", "neg_rows"],
    )
    return pd.DataFrame(
        [
            dict(
                mode=mode,
                papers=n,
                auc=g.auc.mean(),
                sd=g.auc.std(),
                neg_rows=g.neg_rows.mean(),
                reps=len(g),
            )
            for (mode, n), g in frame.groupby(["mode", "papers"])
        ]
    )


def evaluate(data: Path, rows: pd.DataFrame, pooled: Sample, settings: dict, cfg: Settings) -> dict:
    """Evaluate the two single-alkali fits using the shared training routines.

    Returns
    -------
    dict
        Training class counts, learning curves, grouped AUC intervals and
        unconstrained maximum probabilities on the concentration grid in mol%.
    """
    samples = {a: Sample.prepare(rows, a) for a in ("Li", "Na")}
    counts = [(a, int((s.y == 1).sum()), int((s.y == 0).sum())) for a, s in samples.items()]
    host = design.sodium_host(data, cfg.hosts[cfg.target])
    candidates = design.candidates(rows, host, cfg)
    base = design.base_rows(candidates, host)
    grid_mol_pct = np.tile(cfg.search.grid, (len(base), 1))
    maxima = pd.DataFrame({"el": candidates.element})
    auc = []
    depth = settings["depth"]
    for alk, sample in samples.items():
        assignment = classifiers.folds(sample.groups, sample.y, cfg.outer_folds, cfg.seed)
        score = classifiers.held_out(TREE, depth, sample.x, sample.y, assignment, cfg)
        auc.append((alk, *validation.auc_interval(sample.y, score, sample.groups, cfg)))
        model = classifiers.fit(TREE, depth, sample.x, sample.y, cfg)
        maxima[alk] = design.objective(model, base, grid_mol_pct).max(axis=1)
    return {
        "S4b": pd.DataFrame(counts, columns=["training", "positive", "negative"]),
        "S4c": learning_curve(pooled, samples["Na"], settings, cfg),
        "S4d": pd.DataFrame(auc, columns=["model", "auc", "low", "high"]),
        "S4e": maxima,
    }

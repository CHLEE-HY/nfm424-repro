"""Paper bootstrap, cross-alkali transfer and learning curves for Table S4."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from .classifiers import fit, folds, held_out
from .samples import Sample
from .settings import CI_PERCENTILES, TREE, Settings

# Independent random streams for held-out Li papers and training subsamples.
HOLDOUT_OFFSET = 500
SUBSAMPLE_OFFSET = 600
POOLS = ("Li_random", "Li_Na_mix", "Na", "Li_full")


def auc_interval(
    y: np.ndarray,
    score: np.ndarray,
    groups: np.ndarray,
    cfg: Settings,
    reference: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Estimate AUC or paired AUC difference with a 95% paper bootstrap.

    Each sampled paper contributes all its rows, preserving multiplicity.
    Single-class replicates do not define an AUC and are discarded.
    """
    rng = np.random.default_rng(cfg.seed)
    ids = np.unique(groups)
    positions = {paper: np.flatnonzero(groups == paper) for paper in ids}

    def measure(index: np.ndarray) -> float:
        if np.unique(y[index]).size < 2:
            return np.nan
        auc = roc_auc_score(y[index], score[index])
        if reference is not None:
            auc -= roc_auc_score(y[index], reference[index])
        return auc

    values = []
    for _ in range(cfg.bootstrap):
        picked = rng.choice(ids, size=len(ids), replace=True)
        value = measure(np.concatenate([positions[g] for g in picked]))
        if np.isfinite(value):
            values.append(value)
    lo, hi = np.percentile(values, CI_PERCENTILES) if values else (np.nan, np.nan)
    return measure(np.arange(len(y))), lo, hi


def _holdout(li: Sample, depth: int, cfg: Settings) -> pd.DataFrame:
    x, y, g = li.x, li.y, li.groups
    rows = []
    for family in cfg.host_families:
        test = li.rows.family.eq(family).to_numpy()
        if not test.any():
            continue
        model = fit(TREE, depth, x[~test], y[~test], cfg)
        auc, lo, hi = auc_interval(y[test], model.predict_proba(x[test])[:, 1], g[test], cfg)
        rows.append(
            dict(
                held_out=family,
                training=(~test).sum(),
                test=test.sum(),
                test_negative=(y[test] == 0).sum(),
                auc=auc,
                lower=lo,
                upper=hi,
            )
        )
    return pd.DataFrame(rows)


def learning_trial(
    run: int,
    pool: str,
    li: Sample,
    sodium: Sample,
    depth: int,
    cfg: Settings,
    papers: int | None = None,
) -> tuple[int, float, int]:
    """Sample whole papers and return paper count, AUC and negative training rows."""
    x, y, groups = li.x, li.y, li.groups
    test = folds(groups, y, cfg.outer_folds, cfg.seed + HOLDOUT_OFFSET + run) == 0
    negative = pd.Series(y[~test] == 0).groupby(groups[~test]).any()
    n = papers or sodium.rows.id.nunique()
    if pool == "Li_full":
        n = len(negative)
    n_negative = len(np.unique(sodium.groups[sodium.y == 0]))
    rng = np.random.default_rng([cfg.seed, SUBSAMPLE_OFFSET, run, n, POOLS.index(pool)])
    if pool == "Na":
        train_x, train_y = sodium.x, sodium.y
    else:
        if pool == "Li_Na_mix":
            # Match Na paper counts by label composition, using only Li samples.
            chosen = np.concatenate(
                [
                    rng.choice(negative.index[negative], n_negative, replace=False),
                    rng.choice(negative.index[~negative], n - n_negative, replace=False),
                ]
            )
        elif pool == "Li_full":
            chosen = negative.index.to_numpy()
        else:
            chosen = rng.choice(negative.index.to_numpy(), n, replace=False)
        train = np.isin(groups, chosen) & ~test
        train_x, train_y = x[train], y[train]
    model = fit(TREE, depth, train_x, train_y, cfg)
    return n, roc_auc_score(y[test], model.predict_proba(x[test])[:, 1]), int((train_y == 0).sum())


def transfer(
    li: Sample, sodium: Sample, pooled: Sample, depth: int, cfg: Settings
) -> tuple[np.ndarray, dict[str, pd.DataFrame]]:
    """Evaluate within-alkali, cross-alkali, sample-size and host transfer.

    Returns
    -------
    numpy.ndarray
        Li scores for held-out papers, in input row order.
    dict
        AUC intervals and sample counts for Table S4. Learning curves use
        Li rows with content imputed on the pooled Li and Na population.
    """
    populations = {"Li": li, "Na": sodium}
    rows = []
    for train, test in (("Na", "Na"), ("Li", "Li"), ("Li", "Na"), ("Na", "Li")):
        source, target = populations[train], populations[test]
        if train == test:
            assignment = folds(source.groups, source.y, cfg.outer_folds, cfg.seed)
            score = held_out(TREE, depth, source.x, source.y, assignment, cfg)
            if train == "Li":
                predictions = score
        else:
            model = fit(TREE, depth, source.x, source.y, cfg)
            score = model.predict_proba(target.x)[:, 1]
        auc, lo, hi = auc_interval(target.y, score, target.groups, cfg)
        rows.append(
            dict(
                training=train,
                test=test,
                scope="CV" if train == test else "cross",
                pool=len(source.rows),
                negative=(source.y == 0).sum(),
                auc=auc,
                lower=lo,
                upper=hi,
            )
        )
    subset = Sample(pooled.rows.loc[pooled.rows.alkali.eq("Li")].reset_index(drop=True))
    learning = []
    for pool in POOLS:
        trials = Parallel(n_jobs=cfg.workers, prefer="threads")(
            delayed(learning_trial)(r, pool, subset, sodium, depth, cfg)
            for r in range(cfg.learning_repeats)
        )
        for n in sorted({n for n, _, _ in trials}):
            values = [a for papers, a, _ in trials if papers == n]
            learning.append(
                dict(
                    pool=pool,
                    papers=n,
                    auc=np.mean(values),
                    sd=np.std(values, ddof=1) if len(values) > 1 else np.nan,
                )
            )
    return predictions, {
        "table_S4": pd.DataFrame(rows),
        "table_S4_holdout": _holdout(li, depth, cfg),
        "table_S4_learning": pd.DataFrame(learning),
    }

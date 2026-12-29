"""Classifiers and paper-grouped nested cross-validation for Table S3."""

import os
from tempfile import gettempdir

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .samples import Sample
from .settings import DOPANT, FEATURES, TREE, Settings

PARAMETERS = {
    "Logistic regression": "C",
    "k-NN": "k",
    "SVM (RBF)": "C",
    "Random forest": "min leaf",
    "Extra trees": "min leaf",
    TREE: "max depth",
}
FORESTS = {"Random forest": RandomForestClassifier, "Extra trees": ExtraTreesClassifier}
INNER_SEED_STRIDE = 100
TIE_TOLERANCE = 1e-12
MAX_LOGISTIC_ITERATIONS = 5000


def fit(
    name: str, value: float, x: np.ndarray, y: np.ndarray, cfg: Settings, seed: int | None = None
) -> BaseEstimator:
    """Fit a classifier at a single grid value with class or sample weights.

    Parameters
    ----------
    name, value
        Model name and tuning parameter in the units specified in the grid.
    x, y
        Design matrix in descriptor order and binary outcome.
    cfg, seed
        Model settings and optional seed override for the ensemble.
    """
    state = cfg.seed if seed is None else seed
    if name == TREE:
        model = XGBClassifier(
            **cfg.trees, max_depth=int(value), random_state=state, n_jobs=1, verbosity=0
        )
        return model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    if name in FORESTS:
        return FORESTS[name](
            n_estimators=cfg.trees["n_estimators"],
            min_samples_leaf=int(value),
            class_weight="balanced",
            random_state=state,
            n_jobs=1,
        ).fit(x, y)
    if name == "Logistic regression":
        estimator = LogisticRegression(
            C=value, class_weight="balanced", max_iter=MAX_LOGISTIC_ITERATIONS
        )
    elif name == "k-NN":
        estimator = KNeighborsClassifier(n_neighbors=int(value), weights="distance")
    elif name == "SVM (RBF)":
        estimator = SVC(C=value, class_weight="balanced", probability=True, random_state=state)
    else:
        raise ValueError(f"Unsupported classifier {name}")
    return make_pipeline(StandardScaler(), estimator).fit(x, y)


def folds(groups: np.ndarray, y: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Assign intact papers to folds, stratifying by any negative outcome."""
    neg = pd.Series(y == 0).groupby(groups).any()
    rng = np.random.default_rng(seed)
    order = []
    for flag in (True, False):
        ids = np.array(sorted(neg.index[neg.values == flag]))
        rng.shuffle(ids)
        order.extend(ids)
    by_id = {paper: i % k for i, paper in enumerate(order)}
    return np.array([by_id[p] for p in groups])


def held_out(
    name: str, value: float, x: np.ndarray, y: np.ndarray, assignment: np.ndarray, cfg: Settings
) -> np.ndarray:
    """Predict each row once with its entire paper held out."""
    scores = np.zeros(len(y))
    for i in np.unique(assignment):
        test = assignment == i
        model = fit(name, value, x[~test], y[~test], cfg)
        scores[test] = model.predict_proba(x[test])[:, 1]
    return scores


def _nested(name: str, rep: int, sample: Sample, cfg: Settings) -> tuple[float, list[float]]:
    x, y, ids = sample.x, sample.y, sample.groups
    outer = folds(ids, y, cfg.outer_folds, cfg.seed + rep)
    scores = np.zeros(len(y))
    choices = []
    for i in range(cfg.outer_folds):
        train = outer != i
        inner = folds(ids[train], y[train], cfg.inner_folds, cfg.seed + INNER_SEED_STRIDE * rep + i)
        best, chosen = -np.inf, None
        for value in cfg.grids[name]:
            prediction = held_out(name, value, x[train], y[train], inner, cfg)
            auc = roc_auc_score(y[train], prediction)
            if auc > best + TIE_TOLERANCE:
                best, chosen = auc, value
        scores[~train] = fit(name, chosen, x[train], y[train], cfg).predict_proba(x[~train])[:, 1]
        choices.append(chosen)
    return roc_auc_score(y, scores), choices


def _points(name: str, auc: list[float]) -> list[dict]:
    mean, sd = np.mean(auc), np.std(auc, ddof=1)
    return [dict(model=name, repeat=i, auc=a, mean=mean, sd=sd) for i, a in enumerate(auc, 1)]


def compare(sample: Sample, cfg: Settings) -> tuple[int, dict[str, pd.DataFrame]]:
    """Estimate pooled held-out AUC for each classifier and each feature subset.

    Returns
    -------
    int
        Modal XGBoost depth across outer folds.
    dict
        Tables S3 and S3 inputs, plus both panels of Fig. S3. SD is over repeats.
    """
    jobs = [(name, rep) for name in cfg.grids for rep in range(cfg.repeats)]
    # Process workers bypass the Python GIL while fitting forests. The process
    # backend requires an ASCII temporary path for its resource tracker.
    temporary = os.environ.get("JOBLIB_TEMP_FOLDER") or gettempdir()
    backend = "processes" if temporary.isascii() else "threads"
    scores = Parallel(n_jobs=cfg.workers, prefer=backend)(
        delayed(_nested)(name, rep, sample, cfg) for name, rep in jobs
    )
    table, points = [], []
    for name, grid in cfg.grids.items():
        runs = [s for (classifier, _), s in zip(jobs, scores, strict=True) if classifier == name]
        auc = [a for a, _ in runs]
        picks = pd.Series([pick for _, choices in runs for pick in choices]).value_counts()
        table.append(
            dict(
                model=name,
                auc=np.mean(auc),
                sd=np.std(auc, ddof=1),
                parameter=PARAMETERS[name],
                grid=grid,
                counts=[int(picks.get(v, 0)) for v in grid],
                selected=picks.idxmax(),
                balanced=name != "k-NN",
            )
        )
        points.extend(_points(name, auc))
    ranked = pd.DataFrame(table).sort_values("auc", ascending=False, kind="stable")
    depth = int(ranked.loc[ranked.model == TREE, "selected"].iloc[0])
    # Fix depth and reuse the same outer folds to isolate the feature effect.
    inputs, repeated = [], []
    x, y, groups = sample.x, sample.y, sample.groups
    for label, size in [("all", len(FEATURES)), ("dop", len(DOPANT))]:
        predictions = Parallel(n_jobs=cfg.workers, prefer="threads")(
            delayed(held_out)(
                TREE, depth, x[:, :size], y, folds(groups, y, cfg.outer_folds, cfg.seed + rep), cfg
            )
            for rep in range(cfg.repeats)
        )
        auc = [roc_auc_score(y, p) for p in predictions]
        inputs.append(
            dict(scope=label, features=size, depth=depth, auc=np.mean(auc), sd=np.std(auc, ddof=1))
        )
        repeated.extend(_points(label, auc))
    return depth, {
        "table_S3": ranked.reset_index(drop=True),
        "table_S3_inputs": pd.DataFrame(inputs),
        "fig_S3a": pd.DataFrame(points).sort_values("mean", ascending=False, kind="stable"),
        "fig_S3b": pd.DataFrame(repeated),
    }

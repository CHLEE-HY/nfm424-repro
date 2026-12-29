"""Dopant frequencies and reported outcomes for Figures 4, S6 and S8."""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from nfm424.layout import IMPROVED, NOT_IMPROVED

from .classifiers import folds
from .hosts import ncm_rows
from .samples import Sample
from .screening import Screen
from .settings import AXES, HOST_ELEMENTS, PERCENT, WILSON_Z, Settings
from .validation import auc_interval

TOP_RANKS = 3
MIN_INTERVAL_ROWS = 5
# Marker areas in square points and separation in inches on a log-frequency axis.
POINT_AREAS = {True: (18, 34), False: (6, 14)}
POINTS_PER_INCH = 72
EDGE_WIDTH = 0.9
LOG_INCHES = 2.45 / np.log10(750 / 1.5)
LOG_STEP = 0.002
MARKER_CLEARANCE = 0.006
PACKING_FRACTION = 0.8


def frequencies(rows: pd.DataFrame, result: Screen, cfg: Settings) -> pd.DataFrame:
    """Count literature rows, counting each co-dopant once per sample."""
    counts, leaders = {}, {}
    for alkali in ("Li", "Na"):
        totals = counts[alkali] = Counter(
            e for group in rows.loc[rows.alkali == alkali, "ions"] for e in group
        )
        leaders[alkali] = [e for e, _ in totals.most_common() if e not in HOST_ELEMENTS][:TOP_RANKS]
    records = []
    for e in cfg.tested_elements:
        if e in result.ions.index:
            ion = result.ions.loc[e]
            records.append(
                dict(
                    element=e,
                    Li=counts["Li"][e],
                    Na=counts["Na"][e],
                    P_star=ion.constrained,
                    top_Li=e in leaders["Li"],
                    top_Na=e in leaders["Na"],
                    selected=ion.selected,
                )
            )
    return pd.DataFrame(
        records, columns=["element", "Li", "Na", "P_star", "top_Li", "top_Na", "selected"]
    )


def _positions(frame: pd.DataFrame) -> dict[str, float]:
    """Separate coincident symbols horizontally while preserving their actual counts."""
    radii = {}
    fixed = {}
    free = {}
    for row in frame.itertuples():
        area = POINT_AREAS[row.feasible][int(row.single >= MIN_INTERVAL_ROWS)]
        radii[row.element] = (np.sqrt(area) + (EDGE_WIDTH if row.feasible else 0)) / (
            2 * POINTS_PER_INCH
        )
        (fixed if row.feasible else free)[row.element] = (row.total, row.share)
    occupied = {}
    for e, (x, y) in fixed.items():
        occupied.setdefault(y, []).append((np.log10(x), radii[e], True))

    def priority(item):
        e, (x, y) = item
        hit = any(
            abs(np.log10(x) - q) * LOG_INCHES < radii[e] + r + MARKER_CLEARANCE
            for q, r, _ in occupied.get(y, [])
        )
        return y, not hit, x, e

    positions = {}
    for e, (x, y) in sorted(free.items(), key=priority):
        row = occupied.setdefault(y, [])

        def fits(p, e=e, row=row):
            return all(
                abs(p - q) * LOG_INCHES
                >= (radii[e] + r + MARKER_CLEARANCE if hard else PACKING_FRACTION * (radii[e] + r))
                for q, r, hard in row
            )

        log_x = np.log10(x)
        pos = next(
            log_x + shift * i * LOG_STEP
            for i in range(5000)
            for shift in (1, -1)
            if fits(log_x + shift * i * LOG_STEP)
        )
        positions[e] = 10**pos
        row.append((pos, radii[e], False))
    return positions


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for a binomial fraction, returned as percentages."""
    p, q = k / n, WILSON_Z**2 / n
    center = (p + q / 2) / (1 + q)
    half = WILSON_Z * np.sqrt((p * (1 - p) + q / 4) / n) / (1 + q)
    return PERCENT * max(0, center - half), PERCENT * min(1, center + half)


def single_dopants(
    rows: pd.DataFrame, li: Sample, oof: np.ndarray, result: Screen, cfg: Settings
) -> tuple[pd.DataFrame, pd.DataFrame, tuple]:
    """Compare frequency, out-of-fold empirical share and model predictions.

    The empirical share uses training-fold rows containing the same element,
    including co-doped rows. Test scores cover single-dopant records only.
    """
    counts = Counter(e for group in rows.loc[rows.alkali == "Li", "ions"] for e in group)
    frame = li.rows
    data = []
    y, ids = li.y, li.groups
    split = folds(ids, y, cfg.outer_folds, cfg.seed)
    lookup = np.zeros(len(y))
    for e, group in frame.groupby("element"):
        if e in HOST_ELEMENTS:
            continue
        n = len(group)
        k = int(group.outcome.sum())
        lo, hi = wilson(k, n)
        data.append(
            dict(
                element=e,
                total=counts[e],
                single=n,
                positive=k,
                share=PERCENT * k / n,
                lower=lo,
                upper=hi,
                feasible=e in result.feasible.index,
                selected=e in result.ions.index and result.ions.loc[e, "selected"],
            )
        )
        contains = frame.ions.map(lambda group, e=e: e in group).to_numpy()
        for j in range(cfg.outer_folds):
            test = (split == j) & frame.element.eq(e).to_numpy()
            train = (split != j) & contains
            lookup[test] = y[train].mean() if train.any() else y[split != j].mean()
    points = pd.DataFrame(data)
    points.insert(7, "position", points.element.map(_positions(points)).fillna(points.total))
    keep = frame.element.isin(points.element).to_numpy()
    predictors = {
        "Frequency": frame.element.map(counts).to_numpy(),
        "Improved share": lookup,
        "Model": oof,
    }
    records = []
    for name, score in predictors.items():
        auc, lo, hi = auc_interval(y[keep], score[keep], ids[keep], cfg)
        records.append(dict(auc=auc, lower=lo, upper=hi, score=name))
    paired = auc_interval(y[keep], oof[keep], ids[keep], cfg, lookup[keep])
    return points, pd.DataFrame(records), paired


def no_gain(frame: pd.DataFrame, split: float) -> pd.DataFrame:
    """Compute no-gain shares (%) and two-sided Fisher tests in each NCM stratum."""
    ncm = ncm_rows(frame)
    rows = []
    for axis in AXES:
        for label, mask in (("low", ncm.D13 < split), ("high", ncm.D13 >= split)):
            labels = []
            counts = []
            for valence, q in (("2+/3+", [2, 3]), ("4+", [4])):
                responses = ncm.loc[mask & ncm.D03.round().isin(q), axis]
                k, n = (
                    responses.eq(NOT_IMPROVED).sum(),
                    responses.isin([IMPROVED, NOT_IMPROVED]).sum(),
                )
                counts.append([k, n - k])
                labels.append(
                    dict(
                        axis_EN=f"{axis.title()} {label}",
                        valence=valence,
                        negative=k,
                        known=n,
                        share=PERCENT * k / n if n else np.nan,
                    )
                )
            p = fisher_exact(counts).pvalue if all(item["known"] for item in labels) else np.nan
            rows.extend(item | {"p": p} for item in labels)
    return pd.DataFrame(rows)

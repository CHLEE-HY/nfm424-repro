"""Settings and descriptor order for the classification and design models."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nfm424.io import load_config
from nfm424.layout import OUTCOME_COLUMNS

# Keep this order fixed across fitting, host substitution and TreeSHAP.
DOPANT = ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D19"]
STRUCTURE = ["D08", "D09", "D10", "D11", "D18"]
HOST = [*STRUCTURE, "D12", "D13", "D14", "D15", "D16", "D17"]
FEATURES = DOPANT + HOST
AXES = list(OUTCOME_COLUMNS)
HOST_ELEMENTS = {"Na", "Ni", "Fe", "Mn"}
TREE = "XGBoost"
PERCENT = 100
# The paper reports two-sided 95% intervals.
CI_PERCENTILES = (2.5, 97.5)
WILSON_Z = 1.959964


@dataclass(frozen=True)
class Search:
    """Substitution and particle-swarm parameters.

    Concentrations and grid steps are in mol%. Tolerance and the velocity
    limit are fractions of the layer radius and search range, respectively.
    """

    radius_tolerance: float
    exclude_cobalt: bool
    threshold: float
    grid_step: float
    x_mol_pct: list[float]
    low_score_search: list[float]
    particles: int
    iterations: int
    inertia: float
    cognitive: float
    social: float
    velocity_fraction: float

    @property
    def grid(self) -> np.ndarray:
        """Inclusive concentration grid in mol%."""
        lo, hi = self.x_mol_pct
        steps = round((hi - lo) / self.grid_step)
        if steps < 1 or not np.isclose(steps * self.grid_step, hi - lo):
            raise ValueError("The concentration range must contain a whole number of grid steps")
        return np.linspace(lo, hi, steps + 1).round(8)


@dataclass(frozen=True)
class Settings:
    """Reproducible training and design parameters from the model configuration."""

    seed: int
    workers: int
    outer_folds: int
    inner_folds: int
    repeats: int
    learning_repeats: int
    bootstrap: int
    ensemble_size: int
    host_families: list[str]
    tested_elements: list[str]
    tested_mol_pct: list[float]
    target: str
    grids: dict[str, list[float]]
    trees: dict[str, float]
    search: Search
    hosts: dict[str, str]

    @property
    def seeds(self) -> list[int]:
        """Seeds in averaging order, including the reference model last."""
        return [*range(1, self.ensemble_size), self.seed]

    @classmethod
    def load(cls, path: Path) -> "Settings":
        """Read the TOML file and validate the resampling and grid sizes."""
        options = load_config(path)
        cfg = cls(search=Search(**options.pop("search")), **options)
        if min(cfg.outer_folds, cfg.inner_folds, cfg.repeats, cfg.learning_repeats) < 2:
            raise ValueError("Use at least two folds and repeats to estimate variability")
        if len(set(cfg.seeds)) != cfg.ensemble_size or cfg.bootstrap < 1:
            raise ValueError("Use distinct ensemble seeds and positive resampling counts")
        if not np.isin(cfg.tested_mol_pct, cfg.search.grid).all():
            raise ValueError("The grid must include all experimental concentrations in mol%")
        return cfg

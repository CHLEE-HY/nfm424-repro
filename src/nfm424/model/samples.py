"""Select the model population and preserve the order of literature records."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nfm424.io import read_table
from nfm424.layout import IMPROVED, NOT_IMPROVED

from .settings import AXES, DOPANT, FEATURES, HOST


def read_samples(path: Path) -> pd.DataFrame:
    """Read the complete descriptor table before imputation.

    Returns
    -------
    pandas.DataFrame
        Doped rows, including rows without performance labels. The binary
        outcome combines the capacity, cycle life and rate labels. Blank
        features and unknown outcomes remain missing at this stage.
    """
    frame = read_table(path, dtype={"id": str})
    required = {"id", "alkali", "family", "host_formula", "dopant", "cations", *AXES, *FEATURES}
    if missing := required.difference(frame):
        raise ValueError(f"{path}: missing {sorted(missing)}. See docs/data_format.md")
    rows = frame.loc[frame.dopant.ne("-")].reset_index(drop=True)
    rows[FEATURES] = rows[FEATURES].astype(float)
    rows["ions"] = rows.cations.fillna("").str.split().map(tuple)
    # A single identified cation in a mixed row is still a co-dopant.
    rows["element"] = rows.dopant.where(rows.dopant.eq(rows.cations) & rows.cations.ne(""))
    rows["outcome"] = outcomes(rows[AXES])
    return rows


def outcomes(labels: pd.DataFrame) -> np.ndarray:
    """Return zero for any negative report, one for positive only and NaN otherwise."""
    return np.select(
        [labels.eq(NOT_IMPROVED).any(axis=1), labels.eq(IMPROVED).any(axis=1)],
        [0.0, 1.0],
        default=np.nan,
    )


@dataclass(frozen=True)
class Sample:
    """A training population with paper identifiers aligned to descriptor rows."""

    rows: pd.DataFrame

    @property
    def x(self) -> np.ndarray:
        """Design matrix with D06 expressed as a fraction of transition-metal sites."""
        return self.rows[FEATURES].to_numpy(float)

    @property
    def y(self) -> np.ndarray:
        """Binary improvement outcomes."""
        return self.rows.outcome.to_numpy(int)

    @property
    def groups(self) -> np.ndarray:
        """Paper identifiers in sample order."""
        return self.rows.id.to_numpy()

    @classmethod
    def prepare(cls, rows: pd.DataFrame, *alkalis: str) -> "Sample":
        """Filter incomplete dopant properties and impute before splitting.

        D06 uses all doped rows of the requested alkalis, including unlabelled
        rows. D08 through D15 and D18 use the corresponding host family medians.
        """
        scope = rows.alkali.isin(alkalis)
        keep = scope & rows.outcome.notna() & rows[DOPANT[:5]].notna().all(axis=1)
        frame = rows.loc[keep].copy()
        frame["D06"] = frame.D06.fillna(rows.loc[scope, "D06"].median())
        host_fields = HOST[:-2]
        medians = rows.groupby("family")[host_fields].median()
        for field in host_fields:
            frame[field] = frame[field].fillna(frame.family.map(medians[field]))
        if frame.empty or frame[FEATURES].isna().any().any():
            raise ValueError(f"Insufficient descriptors for {alkalis}. See docs/data_format.md")
        return cls(frame.reset_index(drop=True))

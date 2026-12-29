"""Synthetic input tables: smooth curves and peaks with arbitrary numbers, no measurements."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfm424.experiment.reflections import DOUBLET, k_alpha_2_position, pseudo_voigt
from nfm424.experiment.samples import load_settings
from nfm424.io import write_table

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "experiment.toml"
RATES = ("0.1C", "0.2C", "0.5C", "1C", "2C", "3C", "5C", "7C", "10C")
A_AXIS, C_AXIS = 2.97, 16.1  # angstrom
WAVELENGTH = 1.540593
PEAKS = {  # O3 reflection -> (h, k, l, height)
    "003": (0, 0, 3, 5000),
    "006": (0, 0, 6, 600),
    "101": (1, 0, 1, 600),
    "012": (0, 1, 2, 1200),
    "104": (1, 0, 4, 4500),
    "015": (0, 1, 5, 400),
    "107": (1, 0, 7, 700),
    "018": (0, 1, 8, 900),
    "110": (1, 1, 0, 800),
    "113": (1, 1, 3, 400),
}
NIO_PEAKS = ((37.23, 200), (43.26, 700))
EXTRA_PEAK = (24.4, "Ge")  # degrees, dopant


@pytest.fixture(scope="session")
def loaded():
    """Samples and settings of the repository configuration."""
    return load_settings(CONFIG)


@pytest.fixture
def samples(loaded):
    return loaded[0]


@pytest.fixture
def settings():
    """A fresh copy, so that a test may change it."""
    return load_settings(CONFIG)[1]


def peak(x, position, height, width=0.2):
    """Doublet of the diffraction model with equal sides and half Lorentzian share."""
    partner = k_alpha_2_position(position)
    return height * (
        pseudo_voigt(x, position, width, width, 0.5)
        + DOUBLET.k_alpha_2_ratio * pseudo_voigt(x, partner, width, width, 0.5)
    )


def bragg(h, k, index_l, a=A_AXIS, c=C_AXIS):
    inverse_d = np.sqrt(4 * (h * h + h * k + k * k) / (3 * a * a) + (index_l / c) ** 2)
    return 2 * np.degrees(np.arcsin(WAVELENGTH * inverse_d / 2))


def pattern(content=0, extra=False, seed=0, a=A_AXIS):
    """Pattern with the O3 reflections, NiO and, on request, one extra peak."""
    x = np.arange(10, 80, 0.02)
    y = np.full_like(x, 200.0)
    for h, k, index_l, height in PEAKS.values():
        y += peak(x, bragg(h, k, index_l, a), height)
    for position, height in NIO_PEAKS:
        y += peak(x, position, height)
    if extra:
        y += peak(x, EXTRA_PEAK[0], 100 * (content - 1))
    return x, y + np.random.default_rng(seed).normal(0, 4, len(x))


def first_capacity(index):
    return 150.0 - index


def write_electrochemistry(folder, samples):
    profiles, cycling, rate = [], [], []
    for i, name in enumerate(samples.names):
        capacity = first_capacity(i)
        for cell, steps in (("A", RATES[:3]), ("B", RATES[:1])):
            if cell == "B" and name != samples.undoped:
                continue
            for j, c_rate in enumerate(steps):
                # Cell A gives i % 3 mAh/g more than cell B at 0.1C.
                end = capacity - 10 * j + (i % 3 if cell == "A" and j == 0 else 0)
                for step, voltage in (("charge", (2.5, 4.2)), ("discharge", (4.2, 2.0))):
                    q = np.linspace(0, end * (1.25 if step == "charge" else 1), 20)
                    columns = {"sample": name, "cell": cell, "c_rate": c_rate, "step": step}
                    columns |= {"capacity_mAh_g": q, "voltage_V": np.linspace(*voltage, 20)}
                    profiles.append(pd.DataFrame(columns))
        for cycle in range(1, 31):
            row = {"sample": name, "cycle": cycle}
            value = (capacity - 20) * (1 - 0.01 * (cycle - 1))
            row |= {"charge_capacity_mAh_g": value * 1.01, "discharge_capacity_mAh_g": value}
            cycling.append(row | {"coulombic_efficiency_pct": 100 / 1.01})
        for cycle, c_rate in enumerate([*np.repeat(RATES, 3), RATES[0]], start=1):
            value = capacity if cycle == 28 else capacity - 5 * (cycle - 1)
            row = {"sample": name, "cycle": cycle, "c_rate": c_rate}
            row |= {"charge_capacity_mAh_g": value * 1.25, "discharge_capacity_mAh_g": value}
            rate.append(row | {"coulombic_efficiency_pct": 80.0})
    cycling = pd.DataFrame(cycling)
    printed = cycling["sample"].str.startswith("Mg")
    graph = cycling[printed]
    summary = graph[graph["cycle"] == 1][["sample", "discharge_capacity_mAh_g"]]
    summary = summary.rename(columns={"discharge_capacity_mAh_g": "first_discharge_mAh_g"})
    write_table(pd.concat(profiles), folder / "voltage_profiles.csv")
    write_table(cycling[~printed], folder / "cycling.csv")
    write_table(pd.DataFrame(rate), folder / "rate_capability.csv")
    write_table(summary.assign(retention_pct=71.0), folder / "cycling_summary.csv")
    columns = ["sample", "cycle", "discharge_capacity_mAh_g"]
    write_table(graph[columns], folder / "cycling_graph.csv")


def write_diffraction(folder, samples):
    parts = []
    for i, name in enumerate(samples.names):
        dopant, content = samples.split(name)
        x, y = pattern(content, extra=dopant == EXTRA_PEAK[1], seed=i)
        parts.append(pd.DataFrame({"sample": name, "two_theta_deg": x, "intensity_counts": y}))
    write_table(pd.concat(parts), folder / "patterns.csv")
    phases = pd.DataFrame({"dopant": [EXTRA_PEAK[1]], "phase": ["Na2GeO3"]})
    write_table(phases, folder / "assigned_phases.csv")


@pytest.fixture(scope="session")
def data(tmp_path_factory, loaded):
    """Folder with a complete synthetic input for the experimental part."""
    folder = tmp_path_factory.mktemp("data")
    write_electrochemistry(folder / "electrochem", loaded[0])
    write_diffraction(folder / "xrd", loaded[0])
    return folder


@pytest.fixture(scope="session")
def make_pattern():
    return pattern


@pytest.fixture(scope="session")
def config():
    return CONFIG

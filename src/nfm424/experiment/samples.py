"""Sample names, nominal compositions and the settings file of the experimental part."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nfm424.experiment.constants import IONIC_RADIUS
from nfm424.io import load_config


@dataclass(frozen=True)
class SampleSet:
    """The undoped powder and the doped series.

    Attributes
    ----------
    undoped : str
        Name of the undoped sample.
    selected, controls : tuple of str
        Dopants on the Mn site (4+) and on the Ni site (2+).
    contents : tuple of int
        Dopant contents in mol% of the transition-metal sites.
    host : dict
        Element -> {"fraction", "ion"} of the undoped transition-metal layer.
    """

    undoped: str
    selected: tuple[str, ...]
    controls: tuple[str, ...]
    contents: tuple[int, ...]
    host: dict[str, dict[str, Any]]

    @property
    def dopants(self) -> tuple[str, ...]:
        """All dopants, selected ones first."""
        return self.selected + self.controls

    @property
    def doped(self) -> list[str]:
        """All doped samples in the order of the dopants."""
        return [sample for dopant in self.dopants for sample in self.series(dopant)]

    @property
    def names(self) -> list[str]:
        """All samples, the undoped one first."""
        return [self.undoped, *self.doped]

    def series(self, dopant: str) -> list[str]:
        """Return the samples of one dopant by increasing content."""
        return [f"{dopant}{content}" for content in self.contents]

    def with_undoped(self, dopant: str) -> list[str]:
        """Return the undoped sample followed by the samples of one dopant."""
        return [self.undoped, *self.series(dopant)]

    def split(self, sample: str) -> tuple[str, int]:
        """Return dopant and content (mol%) of a sample; the undoped sample gives ("", 0)."""
        if sample == self.undoped:
            return "", 0
        return next((d, c) for d in self.dopants for c in self.contents if f"{d}{c}" == sample)

    def replaced(self, dopant: str) -> str:
        """Return the host element that a dopant nominally replaces."""
        return "Mn" if dopant in self.selected else "Ni"

    def formula(self, sample: str) -> str:
        """Return the nominal formula with the dopant next to the element it replaces."""
        dopant, content = self.split(sample)
        parts = []
        for element, site in self.host.items():
            if dopant and element == self.replaced(dopant):
                fraction = content / 100
                parts.append(f"{element}{site['fraction'] - fraction:.2f}{dopant}{fraction:.2f}")
            else:
                parts.append(f"{element}{site['fraction']}")
        return f"Na({''.join(parts)})O2"

    def layer_radius(self) -> float:
        """Return the mean ionic radius of the undoped transition-metal layer in angstrom."""
        return sum(site["fraction"] * IONIC_RADIUS[site["ion"]] for site in self.host.values())


def load_settings(path: Path) -> tuple[SampleSet, dict[str, Any]]:
    """Read `configs/experiment.toml`; returns the samples and all settings."""
    settings = load_config(path)
    samples = {k: tuple(v) if isinstance(v, list) else v for k, v in settings["samples"].items()}
    return SampleSet(**samples), settings

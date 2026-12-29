"""Peaks absent from the undoped pattern: detection, integrated area and apparent intercept."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit

from nfm424.experiment.constants import SIGMA_PER_MAD
from nfm424.experiment.reflections import Pattern

# Gaussian fit at a tested position, degrees 2-theta.
POSITION_RANGE = 0.17
MAXIMUM_SEARCH = 0.15
WIDTH_BOUNDS = (0.05, 0.6)  # full width at half maximum
WIDTH_STARTS = (0.12, 0.25, 0.4)  # the best of these starts is kept
MIN_EXCLUDED = 0.1  # smallest distance from the peak at which residuals count as noise
MIN_NOISE_POINTS = 20
MAX_EVALUATIONS = 20000


@dataclass(frozen=True)
class GaussianPeak:
    """Gaussian fitted at a tested position.

    Attributes
    ----------
    position : float
        Position in degrees 2-theta.
    fwhm : float
        Full width at half maximum in degrees.
    height : float
        Height above a linear background in counts.
    height_over_noise : float
        Height divided by the robust standard deviation of the residuals beside the peak.
    """

    position: float
    fwhm: float
    height: float
    height_over_noise: float


def window_area(pattern: Pattern, center: float, half_width: float) -> float:
    """Integrate a peak above the straight line that joins the ends of a window.

    Parameters
    ----------
    pattern : tuple of ndarray
        2-theta in degrees and intensity in counts.
    center, half_width : float
        Window in degrees.

    Returns
    -------
    float
        Area by the trapezoidal rule in counts x degrees; negative for a dip.
    """
    x, y = pattern
    inside = x[(x > center - half_width) & (x < center + half_width)]
    grid = np.concatenate([[center - half_width], inside, [center + half_width]])
    values = np.interp(grid, x, y)
    line = np.interp(grid, [grid[0], grid[-1]], [values[0], values[-1]])
    return float(trapezoid(values - line, grid))


def highest_point(pattern: Pattern, low: float, high: float) -> float:
    """Return the 2-theta of the highest reading in a range."""
    x, y = pattern
    inside = (x > low) & (x < high)
    return float(x[inside][np.argmax(y[inside])])


def fit_gaussian(pattern: Pattern, tested: float, low: float, high: float) -> GaussianPeak:
    """Fit a Gaussian with a linear background at a tested position.

    Parameters
    ----------
    pattern : tuple of ndarray
        2-theta in degrees and intensity in counts.
    tested : float
        Expected position in degrees.
    low, high : float
        Fitted range in degrees.
    """
    x, y = pattern
    inside = (x >= low) & (x <= high)
    x, y = x[inside], y[inside]

    def gaussian(q, height, position, width, base, slope):
        shape = np.exp(-4 * np.log(2) * (q - position) ** 2 / width**2)
        return height * shape + base + slope * (q - tested)

    level = np.median(y)
    height = max(1, y[np.abs(x - tested) < MAXIMUM_SEARCH].max() - level)
    bounds = (
        [0, tested - POSITION_RANGE, WIDTH_BOUNDS[0], -np.inf, -np.inf],
        [np.inf, tested + POSITION_RANGE, WIDTH_BOUNDS[1], np.inf, np.inf],
    )
    fits = []
    for width in WIDTH_STARTS:
        start = [height, tested, width, level, 0]
        fitted, _ = curve_fit(gaussian, x, y, p0=start, bounds=bounds, maxfev=MAX_EVALUATIONS)
        fits.append((np.sum((y - gaussian(x, *fitted)) ** 2), fitted))
    best = min(fits, key=lambda fit: fit[0])[1]
    height, position, width = best[:3]
    residual = y - gaussian(x, *best)
    beside = np.abs(x - position) > max(width, MIN_EXCLUDED)
    if beside.sum() > MIN_NOISE_POINTS:
        residual = residual[beside]
    noise = SIGMA_PER_MAD * np.median(np.abs(residual - np.median(residual)))
    return GaussianPeak(float(position), float(width), float(height), float(height / noise))

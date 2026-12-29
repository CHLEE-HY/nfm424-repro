"""Profile fits of single reflections and the hexagonal lattice parameters of the O3 phase.

Every reflection is fitted in its own 2-theta range with a linear background and a split
pseudo-Voigt profile that includes the K-alpha 2 partner. Angles are in degrees 2-theta and lattice
parameters in angstrom.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

from nfm424.experiment.constants import (
    CU_K_ALPHA_1,
    CU_K_ALPHA_2,
    K_ALPHA_2_RATIO,
    NIO_LATTICE_PARAMETER,
)

Pattern = tuple[np.ndarray, np.ndarray]  # 2-theta, intensity in counts

# Miller indices of the O3 reflections (space group R-3m, hexagonal axes).
O3_REFLECTIONS = {
    "003": (0, 0, 3),
    "006": (0, 0, 6),
    "101": (1, 0, 1),
    "012": (0, 1, 2),
    "104": (1, 0, 4),
    "015": (0, 1, 5),
    "107": (1, 0, 7),
    "018": (0, 1, 8),
    "110": (1, 1, 0),
    "113": (1, 1, 3),
}
NIO_REFLECTIONS = {"NiO111": 3, "NiO200": 4}  # h^2 + k^2 + l^2 of cubic NiO

# Fit procedure. Widths are half widths at half maximum in degrees.
SMOOTHING = (9, 2)  # points and order of the Savitzky-Golay filter that locates the maximum
MAXIMUM_SEARCH = 0.35  # degrees around the nominal position
POSITION_RANGE = 0.4  # degrees around the nominal position
WIDTH_START = (0.2, 0.15)  # left, right
WIDTH_MIN = 0.025
WIDTH_MAX = (1.2, 0.9)
WIDTH_LIMIT = (1.18, 0.89)  # a wider component is taken to have reached the bound
POSITION_MARGIN = 0.005  # degrees; a position closer to its bound has reached it
BACKGROUND_PERCENTILE = 10
SLOPE_MAX = 500  # counts per degree
MIN_HEIGHT = 10  # counts, start value
MIN_SCALE = 20  # counts
SOLVER = {"max_nfev": 1800, "xtol": 1e-9, "ftol": 1e-9, "gtol": 1e-9}

LATTICE_START = (2.96, 16.1)  # a, c
LATTICE_BOUNDS = ((2.8, 15.0), (3.2, 17.5))
ZERO_SHIFT_MAX = 0.6  # degrees, bound of a refined zero shift


@dataclass(frozen=True)
class ProfileModel:
    """Variant of the reflection profile.

    Attributes
    ----------
    name : str
        Label used in the output.
    k_alpha_2_ratio : float
        Intensity of the K-alpha 2 partner; 0 leaves it out.
    symmetric : bool
        Whether both sides share one width.
    """

    name: str
    k_alpha_2_ratio: float = K_ALPHA_2_RATIO
    symmetric: bool = False

    @property
    def size(self) -> int:
        """Number of parameters per component."""
        return 4 if self.symmetric else 5

    def component(self, parameters: np.ndarray, index: int) -> tuple[float, ...]:
        """Return height, position, left and right width and Lorentzian share of a component."""
        part = parameters[2 + self.size * index : 2 + self.size * (index + 1)]
        if self.symmetric:
            height, position, width, share = part
            return height, position, width, width, share
        return tuple(part)


DOUBLET = ProfileModel("split doublet")
SINGLE = ProfileModel("split single line", k_alpha_2_ratio=0)
SYMMETRIC = ProfileModel("symmetric doublet", symmetric=True)


@dataclass(frozen=True)
class Component:
    """A peak to be fitted: start value and bounds of its position in degrees."""

    name: str
    start: float
    low: float
    high: float


@dataclass(frozen=True)
class Reflection:
    """Fitted peak.

    Attributes
    ----------
    position, position_error : float
        Position and its standard error in degrees 2-theta.
    fwhm : float
        Full width at half maximum in degrees.
    height : float
        Height above the background in counts.
    area : float
        Integrated intensity, K-alpha 2 included, in counts x degrees.
    height_over_rmse : float
        Height divided by the root mean square residual of the fit.
    accepted : bool
        Whether the position enters the lattice parameters.
    """

    position: float
    position_error: float
    fwhm: float
    height: float
    area: float
    height_over_rmse: float
    accepted: bool


@dataclass(frozen=True)
class Lattice:
    """Lattice parameters `a` and `c`, standard error of `a`, and number of reflections used."""

    a: float
    c: float
    a_error: float
    reflections: int


def pseudo_voigt(x: np.ndarray, position: float, left: float, right: float, share: float):
    """Return a split pseudo-Voigt profile of unit height; `share` is the Lorentzian part."""
    z = (x - position) / np.where(x < position, left, right)
    return share / (1 + 4 * z * z) + (1 - share) * np.exp(-4 * np.log(2) * z * z)


def k_alpha_2_position(position: float) -> float:
    """Return the K-alpha 2 position that belongs to a K-alpha 1 position."""
    sine = np.sin(np.radians(position / 2)) * CU_K_ALPHA_2 / CU_K_ALPHA_1
    return 2 * np.degrees(np.arcsin(sine))


def nio_position(name: str) -> float:
    """Return the expected position of a NiO reflection."""
    sine = CU_K_ALPHA_1 * np.sqrt(NIO_REFLECTIONS[name]) / (2 * NIO_LATTICE_PARAMETER)
    return float(2 * np.degrees(np.arcsin(sine)))


def _maximum(x: np.ndarray, y: np.ndarray) -> float:
    return x[np.argmax(savgol_filter(y, *SMOOTHING))]


def _window(pattern: Pattern, name: str, settings: dict[str, Any]) -> tuple[float, float, float]:
    """Return the fitted range and the nominal position of a reflection."""
    if name in settings["reflections"]:
        return tuple(settings["reflections"][name])
    x, y = pattern
    nio = settings["nio_200"]
    near = (x >= nio["search"][0]) & (x <= nio["search"][1])
    nominal = _maximum(x[near], y[near])
    return nominal - nio["below"], nominal + nio["above"], nominal


def _components(
    name: str, dopant: str, start: float, nominal: float, settings: dict[str, Any]
) -> list[Component]:
    """Return the reflection and the neighbours that overlap it."""
    if name == "NiO200":
        nio = settings["nio_200"]
        return [Component(name, start, nominal - nio["max_shift"], nio["search"][1])]
    main = Component(name, start, nominal - POSITION_RANGE, nominal + POSITION_RANGE)
    overlaps = [
        Component(entry["name"], *entry["position"])
        for entry in settings["overlaps"]
        if entry["reflection"] == name and dopant in entry.get("dopants", [dopant])
    ]
    return [main, *overlaps]


def fit_reflection(
    pattern: Pattern, name: str, dopant: str, model: ProfileModel, settings: dict[str, Any]
) -> dict[str, Reflection]:
    """Fit one reflection together with the peaks that overlap it.

    Parameters
    ----------
    pattern : tuple of ndarray
        2-theta in degrees and intensity in counts.
    name : str
        Reflection such as "104", or "NiO200".
    dopant : str
        Dopant of the sample, which selects the overlapping components; "" for undoped.
    model : ProfileModel
        Profile variant.
    settings : dict
        Section `xrd` of the settings.

    Returns
    -------
    dict
        Component name -> fitted peak.
    """
    low, high, nominal = _window(pattern, name, settings)
    x, y = pattern
    inside = (x >= low) & (x <= high)
    x, y = x[inside], y[inside]
    near = (x > nominal - MAXIMUM_SEARCH) & (x < nominal + MAXIMUM_SEARCH)
    components = _components(name, dopant, _maximum(x[near], y[near]), nominal, settings)

    ratio, top = model.k_alpha_2_ratio, y.max()
    base = max(0, np.percentile(y, BACKGROUND_PERCENTILE))
    start, lower, upper = [base, 0], [0, -SLOPE_MAX], [top, SLOPE_MAX]
    for part in components:
        height = max(MIN_HEIGHT, np.interp(part.start, x, y) - base)
        if model.symmetric:
            start += [height, part.start, WIDTH_START[0], 0.5]
            lower += [0, part.low, WIDTH_MIN, 0]
            upper += [3 * top, part.high, WIDTH_MAX[0], 1]
        else:
            start += [height / (1 + ratio / 2), part.start, *WIDTH_START, 0.5]
            lower += [0, part.low, WIDTH_MIN, WIDTH_MIN, 0]
            upper += [3 * top, part.high, *WIDTH_MAX, 1]

    def profile(parameters: np.ndarray) -> np.ndarray:
        total = parameters[0] + parameters[1] * (x - nominal)
        for i in range(len(components)):
            height, position, *shape = model.component(parameters, i)
            partner = k_alpha_2_position(position)
            total = total + height * (
                pseudo_voigt(x, position, *shape) + ratio * pseudo_voigt(x, partner, *shape)
            )
        return total

    scale = max(MIN_SCALE, top)
    result = least_squares(
        lambda p: (profile(p) - y) / scale, start, bounds=(lower, upper), **SOLVER
    )
    freedom = max(1, len(x) - len(start))
    covariance = np.linalg.pinv(result.jac.T @ result.jac) * np.sum(result.fun**2) / freedom
    errors = np.sqrt(np.maximum(0, np.diag(covariance)))
    rmse = float(np.sqrt(np.mean((profile(result.x) - y) ** 2)))
    return {
        part.name: _reflection(
            part, model, model.component(result.x, i), errors[3 + model.size * i], rmse, settings
        )
        for i, part in enumerate(components)
    }


def _reflection(
    part: Component,
    model: ProfileModel,
    values: tuple[float, ...],
    position_error: float,
    rmse: float,
    settings: dict[str, Any],
) -> Reflection:
    """Derive width, area and acceptance from the fitted parameters of a component."""
    height, position, left, right, share = values
    fwhm = (left + right) / 2
    gaussian = np.sqrt(np.pi) / (2 * np.sqrt(np.log(2)))
    area = height * fwhm * (share * np.pi / 2 + (1 - share) * gaussian)
    at_bound = (
        min(abs(position - part.low), abs(position - part.high)) < POSITION_MARGIN
        or left > WIDTH_LIMIT[0]
        or (not model.symmetric and right > WIDTH_LIMIT[1])
    )
    strong = height / rmse >= settings["lattice"]["min_height_over_rmse"]
    return Reflection(
        position=float(position),
        position_error=float(position_error),
        fwhm=float(fwhm),
        height=float(height),
        area=float(area * (1 + model.k_alpha_2_ratio)),
        height_over_rmse=float(height / rmse),
        accepted=bool(part.name in O3_REFLECTIONS and strong and not at_bound),
    )


def fit_pattern(
    pattern: Pattern, dopant: str, settings: dict[str, Any], model: ProfileModel = DOUBLET
) -> dict[str, Reflection]:
    """Fit all O3 reflections, NiO (200) and the overlapping peaks of a pattern."""
    fitted = {}
    for name in (*settings["reflections"], "NiO200"):
        fitted |= fit_reflection(pattern, name, dopant, model, settings)
    return fitted


def refine_lattice(
    fitted: dict[str, Reflection],
    min_position_error: float,
    names: tuple[str, ...] | None = None,
    zero_shift: float = 0.0,
    displacement: bool = False,
    refine_zero: bool = False,
) -> Lattice:
    """Least-squares lattice parameters from the positions of the accepted O3 reflections.

    Parameters
    ----------
    fitted : dict
        Reflection name -> fitted peak.
    min_position_error : float
        Error in degrees added in quadrature to the standard error of every position.
    names : tuple of str, optional
        Reflections to use; all accepted ones by default.
    zero_shift : float
        Shift in degrees that is subtracted from the positions.
    displacement : bool
        Scale the shift with cos(theta) as for a sample displacement, relative to NiO (200).
    refine_zero : bool
        Refine a constant zero shift as a third parameter.
    """
    used = [k for k in O3_REFLECTIONS if fitted[k].accepted and (names is None or k in names)]
    positions = np.array([fitted[k].position for k in used])
    errors = np.array([fitted[k].position_error for k in used])
    errors = np.sqrt(errors**2 + min_position_error**2)
    shift = zero_shift
    if displacement:
        reference = np.cos(np.radians(nio_position("NiO200") / 2))
        shift = zero_shift * np.cos(np.radians(positions / 2)) / reference
    positions = positions - shift
    h, k, index_l = np.array([O3_REFLECTIONS[q] for q in used], float).T

    def residual(parameters: np.ndarray) -> np.ndarray:
        a, c = parameters[:2]
        inverse_d = np.sqrt(4 * (h * h + h * k + k * k) / (3 * a * a) + index_l**2 / (c * c))
        angle = 2 * np.degrees(np.arcsin(CU_K_ALPHA_1 * inverse_d / 2))
        offset = parameters[2] if refine_zero else 0
        return (angle + offset - positions) / errors

    start, (lower, upper) = LATTICE_START, LATTICE_BOUNDS
    if refine_zero:
        start = (*start, 0)
        lower, upper = (*lower, -ZERO_SHIFT_MAX), (*upper, ZERO_SHIFT_MAX)
    result = least_squares(residual, start, bounds=(lower, upper))
    freedom = max(1, len(used) - len(start))
    covariance = np.linalg.pinv(result.jac.T @ result.jac)
    covariance = covariance * max(1, np.sum(result.fun**2) / freedom)
    return Lattice(
        a=float(result.x[0]),
        c=float(result.x[1]),
        a_error=float(np.sqrt(covariance[0, 0])),
        reflections=len(used),
    )

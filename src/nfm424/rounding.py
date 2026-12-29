"""Rounding of reported values."""

from decimal import ROUND_HALF_UP, Decimal


def round_half_up(value: float, decimals: int) -> str:
    """Round half up in decimal arithmetic and return a fixed-point string.

    The built-in `round` rounds half to even on the binary value, which turns 0.125 into 0.12.

    Parameters
    ----------
    value : float
        Finite number.
    decimals : int
        Number of decimals to keep.

    Raises
    ------
    ValueError
        If `value` is infinite or not a number.
    """
    number = Decimal(str(value))
    if not number.is_finite():
        raise ValueError(f"not a finite number: {value!r}")
    rounded = number.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return f"{abs(rounded) if rounded == 0 else rounded:f}"

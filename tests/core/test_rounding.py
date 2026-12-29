"""Half-up rounding of reported values."""

import math

import pytest

from nfm424.rounding import round_half_up


@pytest.mark.parametrize(
    ("value", "decimals", "expected"),
    [(0.125, 2, "0.13"), (2.5, 0, "3"), (-2.5, 0, "-3"), (-0.04, 1, "0.0"), (7, 2, "7.00")],
)
def test_round_half_up(value, decimals, expected):
    assert round_half_up(value, decimals) == expected


def test_missing_values_are_refused():
    with pytest.raises(ValueError, match="not a finite number"):
        round_half_up(math.nan, 1)

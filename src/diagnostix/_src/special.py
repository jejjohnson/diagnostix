"""Special functions in functions of the array API standard, which has no erf."""

from __future__ import annotations

import math
from types import ModuleType
from typing import Any


__all__ = ["erf"]

#: Where the series hands over to the continued fraction.
_SPLIT = 2.0

#: The terms of the series and the depth of the continued fraction: both reach
#: an absolute error of 1e-15 on their side of the split, against SciPy.
_TERMS = 40
_DEPTH = 40


def erf(xp: ModuleType, x: Any) -> Any:
    """The error function, to an absolute error of 1e-15 in float64.

    erf(x) = (2/√π) e^(−x²) ∑ₙ 2ⁿ x²ⁿ⁺¹ / (1·3·…·(2n + 1)) for |x| < 2, a series of
    positive terms (Abramowitz and Stegun 7.1.6), and 1 − erfc(|x|) with the sign
    of x above, with erfc(x) = e^(−x²) / (√π (x + (1/2) / (x + 1 / (x + (3/2) /
    (x + …))))), the continued fraction of Laplace (A&S 7.1.14), evaluated from
    its 40th level up. Each branch sees an argument clipped to its own side, so
    neither overflows, and the gradient is that of the branch used.
    """
    inside = xp.abs(x) < _SPLIT
    # --- series, |x| < 2 ---
    near = xp.clip(x, -_SPLIT, _SPLIT)
    square = near * near
    term, total = near, near
    for n in range(1, _TERMS):
        term = term * (2.0 * square) / float(2 * n + 1)
        total = total + term
    series = (2.0 / math.sqrt(math.pi)) * xp.exp(-square) * total
    # --- continued fraction, |x| ≥ 2 ---
    far = xp.maximum(xp.abs(x), xp.full_like(x, _SPLIT))
    denominator = far
    for k in range(_DEPTH, 0, -1):
        denominator = far + (0.5 * k) / denominator
    tail = xp.exp(-far * far) / (math.sqrt(math.pi) * denominator)
    outside = xp.where(x < 0.0, tail - 1.0, 1.0 - tail)
    value = xp.where(inside, series, outside)
    # NaN stays NaN, whatever maximum does with it
    return xp.where(xp.isnan(x), x, value)

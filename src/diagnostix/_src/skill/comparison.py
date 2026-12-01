"""Whether one method's errors are smaller than another's by more than chance."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from jaxtyping import Float
from pipekit_array.arrays import floating_inputs, register_record

from diagnostix._src.reduce import require_axis
from diagnostix._src.skill.moments import root
from diagnostix._src.skill.significance import _pearson
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = [
    "DieboldMariano",
    "HalfwidthTest",
    "SignTest",
    "diebold_mariano",
    "halfwidth_test",
    "sign_test",
]

#: The standard normal quantile of 0.975: a two-sided level of 0.05.
Z_95 = 1.959963984540054


@dataclasses.dataclass(frozen=True, eq=False)
class DieboldMariano:
    """The Diebold–Mariano statistic, and what it is compared with.

    Attributes:
        statistic: S, positive where the first method's errors are larger.
        degrees_of_freedom: T − 1, of the Student-t that S follows where the
            methods are equally good. Static under JAX.
    """

    statistic: Float[Any, "..."]
    degrees_of_freedom: int


register_record(DieboldMariano, meta_fields=("degrees_of_freedom",))


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class SignTest:
    """The walk of which method was better, and the walk chance stays within.

    Attributes:
        walk: The number of cases so far in which the first method's error was
            larger, less those in which it was smaller.
        critical: z (number of cases so far)^½: the methods differ where
            |walk| exceeds it.
    """

    walk: Float[Any, "... case"]
    critical: Float[Any, "... case"]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class HalfwidthTest:
    """The difference of two mean losses, and the half-width of its interval.

    Attributes:
        difference: The mean loss of the first method less that of the second,
            positive where the first is worse.
        halfwidth: The half-width of the confidence interval of the difference:
            the methods differ where |difference| exceeds it.
    """

    difference: Float[Any, "..."]
    halfwidth: Float[Any, "..."]


def diebold_mariano(
    errors_a: ArrayLike,
    errors_b: ArrayLike,
    *,
    axis: int = -1,
    horizon: int = 1,
    power: float = 2.0,
    correction: bool = True,
) -> DieboldMariano:
    """The Diebold–Mariano statistic of two methods' errors on the same cases.

    With d = |a|ᵖ − |b|ᵖ over T cases and γₖ its autocovariance at lag k,

    S = d̄ / ((γ₀ + 2 ∑ₖ γₖ) / T)^½, over the lags k = 1 … h − 1,

    times ((T + 1 − 2h + h (h − 1)/T) / T)^½, the small-sample correction of Harvey,
    Leybourne and Newbold (1997).

    A forecast of h steps is wrong for h steps in a row, so its errors are
    correlated up to lag h − 1. For h = 1, S is the one-sample t statistic of d.

    There is no p-value here: it is ``2 * scipy.stats.t.sf(abs(s.statistic),
    s.degrees_of_freedom)``.

    Args:
        errors_a: a, the errors of the first method, in order along ``axis``.
            They are raw: the power is taken here.
        errors_b: b, those of the second, broadcast against ``errors_a``.
        axis: The axis of the cases, of both once broadcast.
        horizon: h ≥ 1, in cases.
        power: p > 0, of the loss |error|ᵖ.
        correction: Whether to apply the correction.

    Returns:
        The statistic, without ``axis``, and the degrees of freedom. NaN where
        every difference is the same, or the variance of the mean is estimated
        as negative, which these autocovariances can make it. A NaN error gives
        NaN: to drop a case would change which are h apart.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis, ``horizon`` is not between 1
            and T − 1, or ``power`` is not positive.

    Examples:
        >>> import numpy as np
        >>> a = np.asarray([1.0, 2.0, 1.0, 3.0])
        >>> b = np.asarray([1.0, 1.0, 1.0, 2.0])
        >>> out = diebold_mariano(a, b)
        >>> round(float(out.statistic), 6), out.degrees_of_freedom
        (1.632993, 3)
    """
    if not power > 0.0:
        msg = f"'power' must be positive, got {power}"
        raise ValidationError(msg)
    xp, (a, b) = floating_inputs(errors_a, errors_b)
    a, b = xp.broadcast_arrays(a, b)
    require_axis(a, axis)
    a, b = (xp.moveaxis(errors, axis, -1) for errors in (a, b))
    n = a.shape[-1]
    if not 1 <= horizon < n:
        msg = f"'horizon' must be between 1 and {n - 1}, got {horizon}"
        raise ValidationError(msg)
    # d = |a|ᵖ − |b|ᵖ
    d = xp.abs(a) ** power - xp.abs(b) ** power
    mean = xp.mean(d, axis=-1)
    c = d - mean[..., None]
    # γ₀ + 2 ∑ₖ γₖ
    variance = xp.mean(c**2, axis=-1)
    for lag in range(1, horizon):
        gamma = xp.sum(c[..., lag:] * c[..., :-lag], axis=-1) / n
        variance = variance + 2.0 * gamma
    # the variance of one value is the rounding of its mean
    varies = xp.max(d, axis=-1) > xp.min(d, axis=-1)
    defined = varies & (variance > 0)
    safe = xp.where(defined, variance, xp.ones_like(variance))
    factor = math.sqrt(n)
    if correction:
        factor *= math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = mean / xp.sqrt(safe) * factor
    return DieboldMariano(
        statistic=xp.where(defined, statistic, xp.full_like(statistic, xp.nan)),
        degrees_of_freedom=n - 1,
    )


def sign_test(
    errors_a: ArrayLike,
    errors_b: ArrayLike,
    *,
    axis: int = -1,
    z: float = Z_95,
) -> SignTest:
    """The sign test of two methods' errors on the same cases, as a random walk.

    walkₜ = ∑ₛ≤ₜ (1[|aₛ| > |bₛ|] − 1[|aₛ| < |bₛ|]), which is a walk of ±1 steps
    where the methods are equally good, so that it stays within z nₜ^½ with the
    probability of the level of z, nₜ the cases so far (DelSole and Tippett
    2016). It needs no distribution of the errors and no independence of the
    scores of the two methods, only of the cases.

    The walk counts up where the first method is worse, as `diebold_mariano`'s
    statistic is positive; xskillscore's ``sign_test`` counts the other way.

    Args:
        errors_a: a, the errors of the first method, in order along ``axis``.
        errors_b: b, those of the second, broadcast against ``errors_a``.
        axis: The axis of the cases, of both once broadcast.
        z: The standard normal quantile of the level, 1.96 for a two-sided 0.05;
            ``scipy.stats.norm.ppf(1 - alpha / 2)`` for another α.

    Returns:
        The walk and its critical value at each case, of the shape of both. A
        case where either error is NaN is not counted.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.

    References:
        DelSole and Tippett (2016), Forecast comparison based on random walks,
        Monthly Weather Review 144, 615–626.

    Examples:
        >>> out = sign_test([1.0, 2.0, 3.0, 1.0], [2.0, 1.0, 1.0, 0.5], z=1.0)
        >>> out.walk
        array([-1.,  0.,  1.,  2.])
        >>> float(out.critical[-1])  # 1.0 × 4^½
        2.0
    """
    xp, (a, b) = floating_inputs(errors_a, errors_b)
    a, b = xp.broadcast_arrays(a, b)
    require_axis(a, axis)
    a, b = (xp.moveaxis(xp.abs(errors), axis, -1) for errors in (a, b))
    worse = xp.astype(a > b, a.dtype)
    better = xp.astype(a < b, a.dtype)
    counted = xp.astype(~(xp.isnan(a) | xp.isnan(b)), a.dtype)
    walk = xp.cumulative_sum(worse - better, axis=-1)
    cases = xp.cumulative_sum(counted, axis=-1)
    critical = z * root(xp, cases)
    return SignTest(
        walk=xp.moveaxis(walk, -1, axis),
        critical=xp.moveaxis(critical, -1, axis),
    )


def halfwidth_test(
    errors_a: ArrayLike,
    errors_b: ArrayLike,
    *,
    axis: int = -1,
    power: float = 1.0,
    z: float = Z_95,
) -> HalfwidthTest:
    """The difference of two mean losses, and the half-width of its interval.

    With the losses Lₐ = |a|ᵖ and L_b = |b|ᵖ over the n cases, the difference is
    L̄ₐ − L̄_b and the half-width of its confidence interval is

    h = z (2 (1 − r))^½ s / n^½, s = ((s²ₐ + s²_b) / 2)^½,

    with r the correlation of the two losses and s² their variances (Jolliffe
    2007). The losses of two methods on the same cases are correlated, and r
    narrows the interval accordingly.

    Args:
        errors_a: a, the errors of the first method along ``axis``. They are
            raw: the power is taken here.
        errors_b: b, those of the second, broadcast against ``errors_a``.
        axis: The axis of the cases, of both once broadcast.
        power: p > 0, of the loss |error|ᵖ; 1 for the mean absolute error.
        z: The standard normal quantile of the level, 1.96 for a two-sided 0.05;
            ``scipy.stats.norm.ppf(1 - alpha / 2)`` for another α.

    Returns:
        The difference, positive where the first method is worse, and h, both
        without ``axis``. NaN where an error is, or the losses do not vary.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis, or ``power`` is not positive.

    References:
        Jolliffe (2007), Uncertainty and inference for verification measures,
        Weather and Forecasting 22, 637–650.

    Examples:
        >>> out = halfwidth_test([1.0, 3.0, 2.0, 4.0], [1.0, 1.0, 2.0, 2.0], z=1.0)
        >>> float(out.difference), round(float(out.halfwidth), 6)
        (1.0, 0.455296)
    """
    if not power > 0.0:
        msg = f"'power' must be positive, got {power}"
        raise ValidationError(msg)
    xp, (a, b) = floating_inputs(errors_a, errors_b)
    a, b = xp.broadcast_arrays(a, b)
    require_axis(a, axis)
    a, b = (xp.moveaxis(xp.abs(errors) ** power, axis, -1) for errors in (a, b))
    n = a.shape[-1]
    difference = xp.mean(a, axis=-1) - xp.mean(b, axis=-1)
    variance_a = xp.mean((a - xp.mean(a, axis=-1, keepdims=True)) ** 2, axis=-1)
    variance_b = xp.mean((b - xp.mean(b, axis=-1, keepdims=True)) ** 2, axis=-1)
    r = _pearson(xp, a, b)
    # h = z (2 (1 − r))^½ s / n^½
    spread = root(xp, 0.5 * (variance_a + variance_b))
    halfwidth = z * root(xp, 2.0 * (1.0 - r)) * spread / math.sqrt(n)
    return HalfwidthTest(difference=difference, halfwidth=halfwidth)

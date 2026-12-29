"""Effective sample sizes, a test of a correlation, and corrections of p-values."""

from __future__ import annotations

import dataclasses
from types import ModuleType
from typing import Any, Literal

import numpy as np
from jaxtyping import Float
from pipekit_array.arrays import constants_like, floating_inputs, register_record

from diagnostix._src.reduce import require_axis
from diagnostix._src.skill.moments import ratio_or_inf, root
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = [
    "CorrelationTest",
    "adjust_pvalues",
    "correlation_test",
    "effective_sample_size",
]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class CorrelationTest:
    """A correlation, and the t statistic that says whether it differs from 0.

    Attributes:
        correlation: r, Pearson's or Spearman's.
        statistic: t = r (ν / (1 − r²))^½.
        degrees_of_freedom: ν = n − 2, or n_eff − 2, of the Student-t that t
            follows where the true correlation is 0.
    """

    correlation: Float[Any, "..."]
    statistic: Float[Any, "..."]
    degrees_of_freedom: Float[Any, "..."]


def effective_sample_size(
    x: ArrayLike,
    other: ArrayLike | None = None,
    *,
    axis: int = -1,
) -> Any:
    """The number of independent samples a series of correlated ones is worth.

    n_eff = n (1 − ρ) / (1 + ρ), with ρ = ρ₁(x) the lag-one autocorrelation of x
    for its mean, or ρ = ρ₁(x) ρ₁(x′) for the correlation of x with another
    series x′ (Bretherton et al. 1999). ρ₁ is Pearson's correlation of the n − 1
    values with the next ones. White noise is worth about n samples, and an
    AR(1) of ρ = 0.9 about n/19.

    It is not rounded down or clipped to [0, n], as xskillscore does.

    Args:
        x: The series along ``axis``.
        other: x′, broadcast against ``x``; only x if not given.
        axis: The axis of the samples, in order.

    Returns:
        n_eff, without ``axis``. NaN where a series is constant, or a value NaN.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis, or fewer than 3 samples.

    References:
        Bretherton, Widmann, Dymnikov, Wallace and Bladé (1999), The effective
        number of spatial degrees of freedom of a time-varying field, Journal of
        Climate 12, 1990–2009.

    Examples:
        >>> trend = [1.0, 2.0, 4.0, 3.0, 5.0, 6.0]  # worth about one sample
        >>> round(float(effective_sample_size(trend)), 6)
        1.058824
        >>> x = [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0]
        >>> round(float(effective_sample_size(x, x)), 6)
        6.951724
    """
    given = () if other is None else (other,)
    xp, (a, *b) = floating_inputs(x, *given)
    a, *b = xp.broadcast_arrays(a, *b)
    require_axis(a, axis)
    a, *b = (xp.moveaxis(one, axis, -1) for one in (a, *b))
    n = a.shape[-1]
    if n < 3:
        msg = f"an effective sample size needs at least 3 samples, got {n}"
        raise ValidationError(msg)
    rho = _lag_one(xp, a)
    if b:
        rho = rho * _lag_one(xp, b[0])
    # n_eff = n (1 − ρ) / (1 + ρ)
    return float(n) * (1.0 - rho) / (1.0 + rho)


def correlation_test(
    a: ArrayLike,
    b: ArrayLike,
    *,
    axis: int = -1,
    effective: bool = False,
    rank: bool = False,
) -> CorrelationTest:
    """A correlation and its t statistic, from n or from the effective n.

    t = r (ν / (1 − r²))^½, with ν = n − 2, or ν = n_eff − 2 with n_eff the
    `effective_sample_size` of a and b, for series whose samples are not
    independent. With ``rank``, r is Spearman's: Pearson's of the ranks, ties
    sharing the mean of theirs.

    There is no p-value here: it is ``2 * scipy.stats.t.sf(abs(out.statistic),
    out.degrees_of_freedom)``.

    Args:
        a: The first series along ``axis``.
        b: The second, broadcast against ``a``.
        axis: The axis of the samples.
        effective: Whether ν comes from the effective sample size, which needs
            the samples in order.
        rank: Whether r is Spearman's. The ranks compare every pair of samples,
            n² per series.

    Returns:
        r, t and ν, without ``axis``. NaN where a series is constant, or a value
        NaN. t is ±∞ where r = ±1, and NaN where ν ≤ 0: too few effective
        samples for a test.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis, or fewer than 3 samples.

    Examples:
        >>> out = correlation_test([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0])
        >>> round(float(out.correlation), 12), round(float(out.statistic), 6)
        (0.8, 1.885618)
        >>> float(out.degrees_of_freedom)
        2.0
    """
    xp, (x, y) = floating_inputs(a, b)
    x, y = xp.broadcast_arrays(x, y)
    require_axis(x, axis)
    x, y = (xp.moveaxis(one, axis, -1) for one in (x, y))
    n = x.shape[-1]
    if n < 3:
        msg = f"a correlation test needs at least 3 samples, got {n}"
        raise ValidationError(msg)
    # the effective n of the series themselves, also for their ranks
    if effective:
        samples = effective_sample_size(x, y, axis=-1)
    if rank:
        x, y = _ranks(xp, x), _ranks(xp, y)
    # rounding can put r an ulp outside, where 1 − r² has the wrong sign
    r = xp.clip(_pearson(xp, x, y), -1.0, 1.0)
    if not effective:
        samples = xp.full_like(r, float(n))
    dof = samples - 2.0
    # t = r (ν / (1 − r²))^½
    statistic = r * root(xp, ratio_or_inf(xp, dof, (1.0 - r) * (1.0 + r)))
    statistic = xp.where(dof > 0, statistic, xp.full_like(statistic, xp.nan))
    return CorrelationTest(correlation=r, statistic=statistic, degrees_of_freedom=dof)


def adjust_pvalues(
    p: ArrayLike,
    *,
    method: Literal["bonferroni", "holm", "fdr_bh"],
    axis: int | None = None,
) -> Any:
    """The p-values of a family of m tests, adjusted for testing them together.

    With the p-values sorted, p₍₁₎ ≤ … ≤ p₍ₘ₎, Bonferroni's is min(1, m pᵢ),
    Holm's is maxⱼ≤ᵢ min(1, (m − j + 1) p₍ⱼ₎), and Benjamini and Hochberg's, which
    bounds the false discovery rate rather than the chance of any false
    rejection, is minⱼ≥ᵢ min(1, m p₍ⱼ₎ / j). A test is rejected at level α where
    its adjusted p-value is ≤ α; they are statsmodels' ``multipletests``.

    The p-values come in, so the p-values stay the caller's (jejjohnson/
    geostack#355): each of ``diebold_mariano``, `correlation_test` and the other
    statistics gives the ``scipy.stats`` line for one.

    Args:
        p: The p-values, in [0, 1].
        method: ``"bonferroni"``, ``"holm"`` or ``"fdr_bh"``.
        axis: The axis of a family; every value is one family if not given.

    Returns:
        The adjusted p-values, of the shape of ``p``. A NaN makes its family NaN.

    Raises:
        BackendError: If ``p`` is a DataArray or of another library.
        ValidationError: If ``method`` is none of these, or there is no such axis.

    Examples:
        >>> p = [0.01, 0.04, 0.03, 0.2]
        >>> adjust_pvalues(p, method="bonferroni")
        array([0.04, 0.16, 0.12, 0.8 ])
        >>> adjust_pvalues(p, method="holm")
        array([0.04, 0.09, 0.09, 0.2 ])
        >>> adjust_pvalues(p, method="fdr_bh").round(4)
        array([0.04  , 0.0533, 0.0533, 0.2   ])
    """
    if method not in ("bonferroni", "holm", "fdr_bh"):
        msg = f"'method' must be 'bonferroni', 'holm' or 'fdr_bh', got {method!r}"
        raise ValidationError(msg)
    xp, (values,) = floating_inputs(p)
    shape = values.shape
    if axis is None:
        values = xp.reshape(values, (-1,))
        family = -1
    else:
        require_axis(values, axis)
        family = axis
    moved = xp.moveaxis(values, family, -1)
    m = moved.shape[-1]
    one = xp.ones_like(moved)
    if method == "bonferroni":
        adjusted = xp.minimum(float(m) * moved, one)
    else:
        order = xp.argsort(moved, axis=-1)
        ordered = xp.take_along_axis(moved, order, axis=-1)
        position = constants_like(np.arange(1.0, m + 1.0), moved, xp)
        if method == "holm":
            # maxⱼ≤ᵢ (m − j + 1) p₍ⱼ₎
            scaled = _running(xp, (float(m) + 1.0 - position) * ordered, xp.maximum)
        else:
            # minⱼ≥ᵢ m p₍ⱼ₎ / j
            scaled = float(m) * ordered / position
            scaled = xp.flip(
                _running(xp, xp.flip(scaled, axis=-1), xp.minimum), axis=-1
            )
        scaled = xp.minimum(scaled, one)
        # back to the order of the tests
        adjusted = xp.take_along_axis(scaled, xp.argsort(order, axis=-1), axis=-1)
    unknown = xp.any(xp.isnan(moved), axis=-1, keepdims=True)
    adjusted = xp.where(unknown, xp.full_like(adjusted, xp.nan), adjusted)
    return xp.reshape(xp.moveaxis(adjusted, -1, family), shape)


def _lag_one(xp: ModuleType, x: Any) -> Any:
    """ρ₁, Pearson's correlation of x₁ … xₙ₋₁ with x₂ … xₙ, along the last axis."""
    return _pearson(xp, x[..., :-1], x[..., 1:])


def _pearson(xp: ModuleType, x: Any, y: Any) -> Any:
    """Pearson's r along the last axis, NaN where either is constant."""
    x = x - xp.mean(x, axis=-1, keepdims=True)
    y = y - xp.mean(y, axis=-1, keepdims=True)
    variance_x = xp.mean(x * x, axis=-1)
    variance_y = xp.mean(y * y, axis=-1)
    defined = (variance_x > 0.0) & (variance_y > 0.0)
    one = xp.ones_like(variance_x)
    # a root of each, because the product of two small variances underflows
    scale_x = xp.sqrt(xp.where(defined, variance_x, one))
    scale_y = xp.sqrt(xp.where(defined, variance_y, one))
    r = xp.mean(x * y, axis=-1) / (scale_x * scale_y)
    return xp.where(defined, r, xp.full_like(r, xp.nan))


def _ranks(xp: ModuleType, x: Any) -> Any:
    """The rank of each value along the last axis, 1 to n, ties sharing their mean."""
    other = x[..., None, :]
    below = xp.sum(xp.astype(other < x[..., None], x.dtype), axis=-1)
    equal = xp.sum(xp.astype(other == x[..., None], x.dtype), axis=-1)
    ranks = below + 0.5 * (equal + 1.0)
    return xp.where(xp.isnan(x), x, ranks)


def _running(xp: ModuleType, x: Any, combine: Any) -> Any:
    """The running maximum or minimum along the last axis, in log₂ n steps."""
    n = x.shape[-1]
    shift = 1
    while shift < n:
        # each value against the one ``shift`` before it, or itself at the start
        before = xp.concat([x[..., :shift], x[..., :-shift]], axis=-1)
        x = combine(x, before)
        shift *= 2
    return x

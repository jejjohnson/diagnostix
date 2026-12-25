"""Scores of a forecast given as a distribution: a Gaussian, or a CDF on a grid."""

from __future__ import annotations

import math
from typing import Any

from pipekit_array.arrays import floating_inputs
from pipekit_array.kernels import elementwise

from diagnostix._src.reduce import require_axis
from diagnostix._src.skill.moments import Axis, paired_inputs
from diagnostix._src.special import erf
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = ["coverage_gaussian", "crps_gaussian", "crps_quadrature", "pit_gaussian"]


@elementwise()
def crps_gaussian(mean: ArrayLike, std: ArrayLike, observed: ArrayLike) -> Any:
    """The CRPS of a Gaussian forecast, in closed form.

    CRPS(N(μ, σ²), y) = σ [z (2Φ(z) − 1) + 2φ(z) − 1/√π], z = (y − μ)/σ, with φ
    and Φ the standard normal density and distribution (Gneiting et al. 2005).
    It is the limit of `crps` for an ensemble of many members drawn from the
    Gaussian, without their sampling noise, and |y − μ| for σ = 0.

    Args:
        mean: μ, in the unit of the field.
        std: σ ≥ 0, in the same unit, broadcast against ``mean``.
        observed: y, broadcast against both.

    Returns:
        The score of each case, in the unit of the field, 0 for perfect: a NumPy
        array, or a DataArray where an argument is one. NaN where σ < 0 or an
        argument is NaN.

    Raises:
        BackendError: If an argument is of an unknown library.

    References:
        Gneiting, Raftery, Westveld and Goldman (2005), Calibrated probabilistic
        forecasting using ensemble model output statistics and minimum CRPS
        estimation, Monthly Weather Review 133, 1098–1118.

    Examples:
        >>> round(float(crps_gaussian(0.0, 1.0, 0.0)), 12)  # (√2 − 1)/√π
        0.233694977255
        >>> crps_gaussian([0.0, 0.0], [0.0, 2.0], [3.0, 0.0])
        array([3.        , 0.46738995])
    """
    xp, (mu, sigma, y) = floating_inputs(mean, std, observed)
    mu, sigma, y = xp.broadcast_arrays(mu, sigma, y)
    spread = sigma > 0.0
    safe = xp.where(spread, sigma, xp.ones_like(sigma))
    z = (y - mu) / safe
    # z (2Φ(z) − 1) + 2φ(z) − 1/√π, with 2Φ(z) − 1 = erf(z/√2)
    density = xp.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    shape = z * erf(xp, z / math.sqrt(2.0)) + 2.0 * density - 1.0 / math.sqrt(math.pi)
    score = xp.where(spread, safe * shape, xp.abs(y - mu))
    return xp.where(sigma >= 0.0, score, xp.full_like(score, xp.nan))


@elementwise()
def pit_gaussian(mean: ArrayLike, std: ArrayLike, observed: ArrayLike) -> Any:
    """The probability integral transform of a Gaussian forecast.

    p = Φ((y − μ)/σ), the probability the forecast gave to a value below the one
    observed. Over many cases p is uniform on [0, 1] for an honest forecast. Its
    histogram is U-shaped where σ is too small, a hump where it is too large, and
    sloped where μ is biased.

    σ is the spread of the observation, not only of the state: against an
    instrument with noise it is (σ_state² + σ_noise²)^½.

    Args:
        mean: μ, in the unit of the field.
        std: σ ≥ 0, in the same unit, broadcast against ``mean``.
        observed: y, broadcast against both.

    Returns:
        p of each case, in [0, 1]: a NumPy array, or a DataArray where an argument
        is one. For σ = 0 it is the step 0, ½ or 1 for y below, at or above μ, and
        far in the tails it rounds to 0 or 1. NaN where σ < 0 or an argument is
        NaN.

    Raises:
        BackendError: If an argument is of an unknown library.

    References:
        Gneiting, Balabdaoui and Raftery (2007), Probabilistic forecasts,
        calibration and sharpness, Journal of the Royal Statistical Society B 69,
        243–268.

    Examples:
        >>> pit_gaussian([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -3.0, 3.0])
        array([0.5, 0. , 1. ])
        >>> round(float(pit_gaussian(1.0, 2.0, 3.0)), 12)  # Φ(1)
        0.841344746069
    """
    xp, (mu, sigma, y) = floating_inputs(mean, std, observed)
    mu, sigma, y = xp.broadcast_arrays(mu, sigma, y)
    spread = sigma > 0.0
    safe = xp.where(spread, sigma, xp.ones_like(sigma))
    z = (y - mu) / safe
    # 2Φ(z) − 1 = erf(z/√2), and its limit sign(y − μ) for σ = 0
    central = xp.where(spread, erf(xp, z / math.sqrt(2.0)), xp.sign(y - mu))
    pit = 0.5 * (1.0 + central)
    return xp.where(sigma >= 0.0, pit, xp.full_like(pit, xp.nan))


def coverage_gaussian(
    mean: ArrayLike,
    std: ArrayLike,
    observed: ArrayLike,
    *,
    level: float = 0.9,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The share of observations inside the central interval of a Gaussian forecast.

    cov = ∑ w [|2p − 1| ≤ level] / ∑ w, with p = Φ((y − μ)/σ) of `pit_gaussian`,
    which is the share with |y − μ| ≤ z σ for the z that holds ``level`` of a
    standard normal. It is the level for an honest forecast, and less where σ is
    too small. `coverage` is the same for an ensemble.

    σ is the spread of the observation, not only of the state: against an
    instrument with noise it is (σ_state² + σ_noise²)^½.

    Args:
        mean: μ, in the unit of the field.
        std: σ ≥ 0, in the same unit, broadcast against ``mean``. For σ = 0 only
            an observation equal to the mean is inside, below a level of 1.
        observed: y, broadcast against both.
        level: The probability of the interval, in (0, 1].
        weights: w ≥ 0 of each case, broadcast; 1 if not given.
        valid: Which cases to use (True = use), broadcast. A NaN or a σ < 0 in a
            valid case gives NaN.
        axis: The axis or axes of the cases to pool; every one if not given.

    Returns:
        The coverage, without the pooled axes. Its gradient is 0.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If ``level`` is not in (0, 1], or there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> y = [-2.0, -1.0, 0.0, 1.0]
        >>> float(coverage_gaussian(0.0, 1.0, y, level=0.9))  # |y| ≤ 1.645
        0.75
        >>> float(coverage_gaussian(0.0, 1.0, y, level=0.5))  # |y| ≤ 0.674
        0.25
    """
    if not 0.0 < level <= 1.0:
        msg = f"'level' must be in (0, 1], got {level}"
        raise ValidationError(msg)
    given = () if weights is None else (weights,)
    xp, (mu, sigma, y, *w) = floating_inputs(
        mean, std, observed, *given, params=(valid,)
    )
    pit = pit_gaussian(mu, sigma, y)
    # |2p − 1| ≤ level, and NaN where p is
    hit = xp.where(
        xp.abs(2.0 * pit - 1.0) <= level, xp.ones_like(pit), xp.zeros_like(pit)
    )
    inside = xp.where(xp.isnan(pit), xp.full_like(pit, xp.nan), hit)
    _, inside, _, cells = paired_inputs(
        inside, inside, w[0] if w else None, valid, axis
    )
    return cells.mean(inside)


def crps_quadrature(
    cdf: ArrayLike,
    nodes: ArrayLike,
    observed: ArrayLike,
    *,
    axis: int = -1,
) -> Any:
    """The continuous ranked probability score of a CDF given on a grid of nodes.

    CRPS = ∫ (F(x) − 1[x ≥ y])² dx, by the trapezoid rule on the nodes x₁ < … < xₙ
    with y added as a node: F is linear between nodes, so its value at y is
    interpolated, and the step of 1[x ≥ y] falls on a node rather than inside an
    interval. Below x₁ the forecast is taken as F = 0 and above xₙ as F = 1, so
    an observation outside the grid adds its distance to it.

    Args:
        cdf: F at each node, along ``axis``, from 0 to 1.
        nodes: x, ascending, in the unit of the field: 1-D along ``axis``, or of
            the shape of ``cdf``.
        observed: y, broadcast against ``cdf`` without ``axis``.
        axis: The axis of the nodes.

    Returns:
        The score of each case, in the unit of the field, 0 for a step at y. NaN
        where F, a node or y is.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis, fewer than 2 nodes, or
            ``nodes`` is neither 1-D nor of the shape of ``cdf``.

    Examples:
        >>> import numpy as np
        >>> x = np.linspace(-1.0, 1.0, 3)
        >>> float(crps_quadrature([0.0, 0.5, 1.0], x, 0.0))  # (0 + ¼)/2 twice
        0.25
        >>> float(crps_quadrature([0.0, 0.5, 1.0], x, 5.0))  # ⅛ + ⅝ + (5 − 1)
        4.75
    """
    xp, (f, x, y) = floating_inputs(cdf, nodes, observed)
    require_axis(f, axis)
    if x.ndim != 1:
        if tuple(x.shape) != tuple(f.shape):
            msg = f"'nodes' must be 1-D or of the shape of 'cdf', got {x.shape}"
            raise ValidationError(msg)
        x = xp.moveaxis(x, axis, -1)
    f = xp.moveaxis(f, axis, -1)
    n = f.shape[-1]
    if n < 2 or x.shape[-1] != n:
        msg = f"'nodes' must hold the {n} ≥ 2 nodes of 'cdf', got {x.shape}"
        raise ValidationError(msg)
    f, x, y = xp.broadcast_arrays(f, x, y[..., None])
    lower, upper = x[..., :-1], x[..., 1:]
    f_lower, f_upper = f[..., :-1], f[..., 1:]
    # c, y held inside each interval [a, b]
    cut = xp.minimum(xp.maximum(y[..., :-1], lower), upper)
    width = upper - lower
    safe = xp.where(width > 0.0, width, xp.ones_like(width))
    # F(c) = F(a) + (F(b) − F(a)) (c − a)/(b − a)
    f_cut = f_lower + (f_upper - f_lower) * (cut - lower) / safe
    # below y: ∫ F²; above y: ∫ (1 − F)²; each by the trapezoid rule
    below = 0.5 * (cut - lower) * (f_lower**2 + f_cut**2)
    above = 0.5 * (upper - cut) * ((1.0 - f_cut) ** 2 + (1.0 - f_upper) ** 2)
    inside = xp.sum(below + above, axis=-1)
    # outside the grid, F = 0 below x₁ and 1 above xₙ, against 1[x ≥ y]
    first, last, y = x[..., 0], x[..., -1], y[..., 0]
    zero = xp.zeros_like(first)
    return inside + xp.maximum(first - y, zero) + xp.maximum(y - last, zero)

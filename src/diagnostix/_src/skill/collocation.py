"""The errors of three measurements of one quantity, without knowing the truth."""

from __future__ import annotations

import dataclasses
from typing import Any

from jaxtyping import Float
from pipekit_array.arrays import (
    boolean_like,
    divide_or_nan,
    floating_inputs,
    register_record,
    used_weights,
)

from diagnostix._src.reduce import require_axis
from diagnostix._typing import ArrayLike


__all__ = ["TripleCollocation", "triple_collocation"]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class TripleCollocation:
    """The error variance, sensitivity and signal share of three measurements.

    Each field holds x, y and z in that order on its first axis.

    Attributes:
        error_variance: σ²ₓ, σ²ᵧ, σ²_z, each in the square of its own unit.
        sensitivity: βₓ, βᵧ, β_z relative to that of x, so βₓ = 1: what y and z
            give for a change of x by 1.
        snr: R²ₓ, R²ᵧ, R²_z in [0, 1]: the share of each one's variance that is
            signal.
    """

    error_variance: Float[Any, "3 ..."]
    sensitivity: Float[Any, "3 ..."]
    snr: Float[Any, "3 ..."]


def triple_collocation(
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    *,
    axis: int = 0,
    valid: ArrayLike | None = None,
) -> TripleCollocation:
    """The error variance of each of three measurements of one unknown signal.

    Each is a line of the signal t plus an error, x = αₓ + βₓ t + εₓ and likewise
    for y and z, with errors of mean 0, uncorrelated with t and with each other.
    With C the sample covariance over the N valid cases (Cₓᵧ = cov(x, y)),

    σ²ₓ = Cₓₓ − Cₓᵧ Cₓ_z / Cᵧ_z,
    σ²ᵧ = Cᵧᵧ − Cₓᵧ Cᵧ_z / Cₓ_z,
    σ²_z = C_zz − Cₓ_z Cᵧ_z / Cₓᵧ,

    βᵧ/βₓ = Cᵧ_z / Cₓ_z, β_z/βₓ = Cᵧ_z / Cₓᵧ, and R²ₓ = Cₓᵧ Cₓ_z / (Cₓₓ Cᵧ_z),
    likewise for y and z.

    Args:
        x: The first measurement, with the N cases along ``axis``.
        y: The second, of the same quantity in any unit, broadcast against x.
        z: The third, broadcast against both.
        axis: The axis of the cases, of all three once broadcast.
        valid: Which cases to use (True = use), broadcast; a case counts for all
            three or for none. A NaN in a valid case gives NaN.

    Returns:
        The three estimates, without ``axis``. All are NaN where two of the
        three do not covary (a covariance of 0: no common signal), or fewer than
        two cases are valid. A sampling error can make an error variance
        negative; it is returned as it is.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    References:
        Stoffelen (1998), Toward the true near-surface wind speed: error
        modeling and calibration using triple collocation, JGR Oceans 103(C4),
        7755–7766. McColl et al. (2014), Extended triple collocation, GRL 41,
        6229–6236, for R².

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> t, e = rng.standard_normal(100_000), rng.standard_normal((3, 100_000))
        >>> # error variances of 0.09, 1 and 0.9025; y in units twice as small
        >>> out = triple_collocation(
        ...     t + 0.3 * e[0], 2.0 * t + e[1], t + 0.95 * e[2]
        ... )
        >>> np.round(out.error_variance, 2), np.round(out.sensitivity, 1)
        (array([0.09, 1.01, 0.91]), array([1., 2., 1.]))
        >>> np.round(out.snr, 2)  # β² var(t) / (β² var(t) + σ²)
        array([0.92, 0.8 , 0.52])

        Two measurements that do not covary carry no common signal:

        >>> a = np.asarray([1.0, -1.0, 1.0, -1.0])
        >>> b = np.asarray([1.0, 1.0, -1.0, -1.0])
        >>> triple_collocation(a, b, a + b).error_variance
        array([nan, nan, nan])
    """
    xp, (a, b, c) = floating_inputs(x, y, z, params=(valid,))
    m = () if valid is None else (boolean_like(valid, a, xp),)
    a, b, c, *rest = xp.broadcast_arrays(a, b, c, *m)
    require_axis(a, axis)
    mask = rest.pop() if m else None
    if mask is not None:
        # before any product: 0 times the derivative of a NaN is NaN
        a, b, c = (xp.where(mask, v, xp.zeros_like(v)) for v in (a, b, c))
    used = used_weights(xp, a, None, mask)
    count = xp.sum(used, axis=axis, keepdims=True, dtype=a.dtype)

    def total(values: Any, *, keepdims: bool = False) -> Any:
        return xp.sum(used * values, axis=axis, keepdims=keepdims, dtype=a.dtype)

    # u − ū, over the valid cases
    a, b, c = (v - divide_or_nan(total(v, keepdims=True), count, xp) for v in (a, b, c))
    degrees = xp.squeeze(count, axis=axis) - 1.0

    # C_uv = ∑ m (u − ū)(v − v̄) / (N − 1)
    def covariance(u: Any, v: Any) -> Any:
        return divide_or_nan(total(u * v), degrees, xp)

    cxx, cyy, czz = covariance(a, a), covariance(b, b), covariance(c, c)
    cxy, cxz, cyz = covariance(a, b), covariance(a, c), covariance(b, c)
    defined = (cxy != 0) & (cxz != 0) & (cyz != 0)
    # every denominator below is one of these, or a variance that is not 0
    # where they are not, so they are 1 elsewhere for a finite gradient
    one = xp.ones_like(cxy)
    sxy, sxz, syz = (xp.where(defined, v, one) for v in (cxy, cxz, cyz))
    sxx, syy, szz = (xp.where(defined, v, one) for v in (cxx, cyy, czz))
    # σ²ₓ = Cₓₓ − Cₓᵧ Cₓ_z / Cᵧ_z, and likewise
    error_variance = xp.stack(
        [cxx - cxy * cxz / syz, cyy - cxy * cyz / sxz, czz - cxz * cyz / sxy]
    )
    # βₓ = Cₓᵧ / Cₓᵧ = 1 (NaN with the others), βᵧ = Cᵧ_z / Cₓ_z, β_z = Cᵧ_z / Cₓᵧ
    sensitivity = xp.stack([cxy / sxy, cyz / sxz, cyz / sxy])
    # R²ₓ = Cₓᵧ Cₓ_z / (Cₓₓ Cᵧ_z), and likewise
    snr = xp.stack(
        [
            cxy * cxz / (sxx * syz),
            cxy * cyz / (syy * sxz),
            cxz * cyz / (szz * sxy),
        ]
    )

    def undefined_as_nan(values: Any) -> Any:
        return xp.where(defined, values, xp.full_like(values, xp.nan))

    return TripleCollocation(
        error_variance=undefined_as_nan(error_variance),
        sensitivity=undefined_as_nan(sensitivity),
        snr=undefined_as_nan(snr),
    )

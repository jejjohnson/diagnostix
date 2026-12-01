"""Pointwise scores of a prediction against its reference."""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

from jaxtyping import Float
from pipekit_array.arrays import divide_or_nan, register_record

from diagnostix._src.reduce import require_axis
from diagnostix._src.skill.moments import (
    Axis,
    Cells,
    paired_inputs,
    ratio_or_inf,
    root,
)
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = [
    "RMSESkill",
    "bias",
    "correlation",
    "mae",
    "mape",
    "median_absolute_error",
    "nrmse_score",
    "r2_score",
    "regression_slope",
    "rmse",
    "rmse_skill",
    "smape",
]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class RMSESkill:
    """The RMSE summary of a mapping: its score, its stability, and its maps.

    Attributes:
        score_per_time: 1 − RMSE/RMS over space at each time.
        rmse_per_cell: The RMSE over time at each cell, in the unit of the
            fields.
        score: µ = 1 − RMSE/RMS over space and time, the leaderboard score.
        stability: σₜ, the standard deviation over time of ``score_per_time``
            (ddof 0).
    """

    score_per_time: Float[Any, "... time"]
    rmse_per_cell: Float[Any, "..."]
    score: Float[Any, "..."]
    stability: Float[Any, "..."]


def rmse(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The root mean square error.

    (∑ m w (ŷ − y)² / ∑ m w)^½, with m the validity, 1 or 0.

    Its gradient at a perfect prediction is 0.

    Args:
        prediction: ŷ, of any shape and unit.
        reference: y, broadcast against ``prediction``.
        weights: w ≥ 0, broadcast against both; 1 if not given. Cell areas come
            from ``gridax.area_weights``.
        valid: Which cells to use (True = use), broadcast against both. A NaN in
            a valid cell gives NaN.
        axis: The axis or axes to pool; every one if not given. The score over
            space and time is not the mean over time of the scores over space.

    Returns:
        The score, in the unit of the fields, NaN where no weight counts.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> import numpy as np
        >>> y = np.asarray([1.0, 2.0, np.nan])
        >>> score = rmse([1.0, 5.0, 3.0], y, weights=[8, 1, 1], valid=~np.isnan(y))
        >>> round(float(score), 12)  # (9 / 9)^½
        1.0
    """
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    return root(xp, cells.mean((p - r) ** 2))


def mae(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The mean absolute error.

    ∑ m w |ŷ − y| / ∑ m w, with m the validity, 1 or 0.

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        weights: w, as in `rmse`.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        The score, in the unit of the fields, NaN where no weight counts.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> float(mae([1.0, 5.0], [2.0, 2.0]))
        2.0
    """
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    return cells.mean(xp.abs(p - r))


def bias(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The mean error, positive where the prediction is too large.

    ∑ m w (ŷ − y) / ∑ m w, with m the validity, 1 or 0.

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        weights: w, as in `rmse`.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        The score, in the unit of the fields, NaN where no weight counts.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> float(bias([1.0, 5.0], [2.0, 2.0]))
        1.0
    """
    _, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    return cells.mean(p - r)


def correlation(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The linear correlation of a prediction and its reference.

    ⟨(ŷ − ⟨ŷ⟩)(y − ⟨y⟩)⟩ / (⟨(ŷ − ⟨ŷ⟩)²⟩ ⟨(y − ⟨y⟩)²⟩)^½, with ⟨·⟩ the weighted mean
    over the same valid cells of both.

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        weights: w, as in `rmse`.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        The correlation, NaN where either field is constant.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> round(float(correlation([1.0, 2.0, 4.0], [5.0, 4.0, 2.0])), 12)
        -1.0
    """
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    variance_p, variance_r = cells.variance(p), cells.variance(r)
    defined = (variance_p > 0) & (variance_r > 0)
    one = xp.ones_like(variance_p)
    # a root of each, because the product of two small variances underflows
    scale_p = xp.sqrt(xp.where(defined, variance_p, one))
    scale_r = xp.sqrt(xp.where(defined, variance_r, one))
    p = p - cells.mean(p, keepdims=True)
    r = r - cells.mean(r, keepdims=True)
    value = cells.mean(p * r) / (scale_p * scale_r)
    return xp.where(defined, value, xp.full_like(value, xp.nan))


def r2_score(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The share of the reference's variance that the prediction explains.

    R² = 1 − ⟨(ŷ − y)²⟩ / ⟨(y − ⟨y⟩)²⟩, with ⟨·⟩ the weighted mean over the same
    valid cells. 1 is perfect, and 0 is as good as the mean of the reference.

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        weights: w, as in `rmse`.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        R². Where the reference is constant, 1 for a perfect prediction and −∞
        otherwise.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> round(float(r2_score([1.0, 2.0, 6.0], [1.0, 2.0, 3.0])), 12)
        -3.5
    """
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    return 1.0 - ratio_or_inf(xp, cells.mean((p - r) ** 2), cells.variance(r))


def nrmse_score(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    normalise: Literal["std", "rms"] = "std",
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """1 minus the root mean square error over the size of the reference.

    1 − RMSE / σ, with σ the standard deviation of the reference, or its root
    mean square, over the same valid cells. 1 is perfect.

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        normalise: ``"std"``, or ``"rms"``, which counts the mean of the
            reference as signal.
        weights: w, as in `rmse`.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        The score. Where σ is 0, 1 for a perfect prediction and −∞ otherwise.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If ``normalise`` is neither, or there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> float(nrmse_score([3.0, -3.0], [4.0, -4.0]))
        0.75
    """
    if normalise not in ("std", "rms"):
        msg = f"'normalise' must be 'std' or 'rms', got {normalise!r}"
        raise ValidationError(msg)
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    square = cells.variance(r) if normalise == "std" else cells.mean(r**2)
    error = root(xp, cells.mean((p - r) ** 2))
    return 1.0 - ratio_or_inf(xp, error, root(xp, square))


def median_absolute_error(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The weighted median of the absolute error, robust to a few wild cells.

    With the errors |ŷ − y| sorted, e₍₁₎ ≤ … ≤ e₍ₙ₎, and their weights wᵢ, each sits
    at the share cᵢ = (∑ⱼ≤ᵢ wⱼ − wᵢ/2) / ∑ⱼ wⱼ of the weight, and the median is
    the interpolation of e at c = ½. With equal weights it is NumPy's median:
    the middle error, or the mean of the two middle ones.

    dask has no ``take_along_axis``, so it is not one of the libraries this runs
    on.

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        weights: w, as in `rmse`. A cell of weight 0 does not count.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        The score, in the unit of the fields, NaN where no weight counts.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> float(median_absolute_error([1.0, 2.0, 30.0], [1.0, 1.0, 1.0]))
        1.0
        >>> float(
        ...     median_absolute_error([1.0, 2.0, 30.0, 4.0], [1.0, 1.0, 1.0, 1.0])
        ... )
        2.0
    """
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    error, used = _pooled_last(cells, xp.abs(p - r))
    counted = used > 0.0
    unknown = xp.any(counted & xp.isnan(error), axis=-1)
    # a cell that does not count sorts last, and has no weight
    infinite = xp.full_like(error, xp.inf)
    key = xp.where(counted & ~xp.isnan(error), error, infinite)
    order = xp.argsort(key, axis=-1)
    error = xp.take_along_axis(key, order, axis=-1)
    used = xp.take_along_axis(used, order, axis=-1)
    total = xp.sum(used, axis=-1, keepdims=True)
    # cᵢ = (∑ⱼ≤ᵢ wⱼ − wᵢ/2) / ∑ⱼ wⱼ
    share = divide_or_nan(xp.cumulative_sum(used, axis=-1) - 0.5 * used, total, xp)
    above = xp.sum(xp.astype(share < 0.5, xp.int64), axis=-1, keepdims=True)
    last = error.shape[-1] - 1
    high = xp.clip(above, 0, last)
    low = xp.clip(above - 1, 0, last)
    e_low = xp.take_along_axis(error, low, axis=-1)[..., 0]
    e_high = xp.take_along_axis(error, high, axis=-1)[..., 0]
    c_low = xp.take_along_axis(share, low, axis=-1)[..., 0]
    c_high = xp.take_along_axis(share, high, axis=-1)[..., 0]
    # e = e₍ₗ₎ + (½ − cₗ) / (cₕ − cₗ) (e₍ₕ₎ − e₍ₗ₎), or e₍ₕ₎ where they meet
    apart = c_high > c_low
    gap = xp.where(apart, c_high - c_low, xp.ones_like(c_high))
    fraction = xp.where(apart, (0.5 - c_low) / gap, xp.ones_like(gap))
    # the two are finite where they are apart; elsewhere ∞ − ∞ is not taken
    zero = xp.zeros_like(gap)
    step = xp.where(apart, e_high, zero) - xp.where(apart, e_low, zero)
    median = xp.where(apart, e_low + fraction * step, e_high)
    undefined = unknown | ~(total[..., 0] > 0.0)
    return xp.where(undefined, xp.full_like(median, xp.nan), median)


def mape(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The mean absolute percentage error, as a fraction.

    ∑ m w |ŷ − y| / |y| / ∑ m w, with m the validity, 1 or 0. Times 100 it is in
    percent. A reference of 0 makes it ∞, unless the prediction is 0 too.

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        weights: w, as in `rmse`.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        The score, without unit, NaN where no weight counts.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> float(mape([1.5, 3.0], [2.0, 2.0]))  # (¼ + ½)/2
        0.375
    """
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    return cells.mean(ratio_or_inf(xp, xp.abs(p - r), xp.abs(r)))


def smape(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The symmetric mean absolute percentage error, as a fraction in [0, 1].

    ∑ m w |ŷ − y| / (|ŷ| + |y|) / ∑ m w, with m the validity, 1 or 0; a cell where
    both are 0 is perfect. This is xskillscore's form; twice it is the form with
    the mean of |ŷ| and |y| below, in [0, 2].

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        weights: w, as in `rmse`.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        The score, without unit, NaN where no weight counts.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> float(smape([3.0, 0.0], [1.0, 0.0]))  # (2/4 + 0)/2
        0.25
    """
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    return cells.mean(ratio_or_inf(xp, xp.abs(p - r), xp.abs(p) + xp.abs(r)))


def regression_slope(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The slope of the prediction on the reference, by weighted least squares.

    β = ⟨(ŷ − ⟨ŷ⟩)(y − ⟨y⟩)⟩ / ⟨(y − ⟨y⟩)²⟩, with ⟨·⟩ the weighted mean over the
    same valid cells: 1 for a prediction of the right amplitude, below 1 for one
    that is too smooth.

    Args:
        prediction: ŷ, as in `rmse`.
        reference: y, as in `rmse`.
        weights: w, as in `rmse`.
        valid: Which cells to use, as in `rmse`.
        axis: The axis or axes to pool, as in `rmse`.

    Returns:
        β, in the unit of ŷ over that of y. NaN where the reference is constant.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> float(regression_slope([1.0, 2.0, 3.0], [0.0, 2.0, 4.0]))
        0.5
    """
    xp, p, r, cells = paired_inputs(prediction, reference, weights, valid, axis)
    variance = cells.variance(r)
    p = p - cells.mean(p, keepdims=True)
    r = r - cells.mean(r, keepdims=True)
    defined = variance > 0.0
    safe = xp.where(defined, variance, xp.ones_like(variance))
    slope = cells.mean(p * r) / safe
    return xp.where(defined, slope, xp.full_like(slope, xp.nan))


def rmse_skill(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    space_axes: int | tuple[int, ...] = (-2, -1),
    time_axis: int = 0,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
) -> RMSESkill:
    """The RMSE scores of a mapping, as the ocean data challenges report them.

    µ = 1 − RMSE/RMS over every cell and time, and σₜ the standard deviation
    (ddof 0) over time of 1 − RMSE/RMS over space at each time: how good a map
    is, and how steadily. Each is `nrmse_score` with ``normalise="rms"``; the
    RMSE map is `rmse` over time.

    Args:
        prediction: ŷ, of shape (…, time, …, space, …).
        reference: y, as in `rmse`.
        space_axes: The axis or axes of space.
        time_axis: The axis of time, not one of ``space_axes``.
        weights: w, as in `rmse`, such as cell areas.
        valid: Which cells to use, as in `rmse`.

    Returns:
        The four: the per-time score without ``space_axes``, the RMSE map
        without ``time_axis``, and µ and σₜ without either. σₜ is NaN where a
        time has no valid cell.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If an axis does not exist, or time is one of space.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> import numpy as np
        >>> y = np.asarray([[1.0, -1.0], [2.0, -2.0]])  # (time, x)
        >>> out = rmse_skill(y + 0.5, y, space_axes=-1)
        >>> out.score_per_time, out.rmse_per_cell
        (array([0.5 , 0.75]), array([0.5, 0.5]))
        >>> round(float(out.score), 12), float(out.stability)
        (0.683772233983, 0.125)
    """
    space = (space_axes,) if isinstance(space_axes, int) else tuple(space_axes)
    xp, p, _, _ = paired_inputs(prediction, reference, weights, valid, None)
    ndim = p.ndim
    for one in (*space, time_axis):
        require_axis(p, one)
    space = tuple(sorted({one % ndim for one in space}))
    time = time_axis % ndim
    if time in space:
        msg = f"'time_axis' must not be one of 'space_axes', got {time_axis}"
        raise ValidationError(msg)
    options = {"weights": weights, "valid": valid}
    per_time = nrmse_score(
        prediction, reference, normalise="rms", axis=space, **options
    )
    per_cell = rmse(prediction, reference, axis=time, **options)
    score = nrmse_score(
        prediction, reference, normalise="rms", axis=(time, *space), **options
    )
    # σₜ, ddof 0, along the time axis of the per-time score
    along = time - sum(one < time for one in space)
    centred = per_time - xp.mean(per_time, axis=along, keepdims=True)
    stability = root(xp, xp.mean(centred**2, axis=along))
    return RMSESkill(
        score_per_time=per_time,
        rmse_per_cell=per_cell,
        score=score,
        stability=stability,
    )


def _pooled_last(cells: Cells, values: Any) -> tuple[Any, Any]:
    """The values and the weights used, with the pooled axes as one last axis."""
    xp = cells.xp
    used = cells.used
    if cells.axis is None:
        return xp.reshape(values, (-1,)), xp.reshape(used, (-1,))
    named = (cells.axis,) if isinstance(cells.axis, int) else tuple(cells.axis)
    pooled = sorted({one % values.ndim for one in named})
    kept = [one for one in range(values.ndim) if one not in pooled]
    shape = (*(values.shape[one] for one in kept), -1)

    def moved(a: Any) -> Any:
        return xp.reshape(xp.permute_dims(a, (*kept, *pooled)), shape)

    return moved(values), moved(used)

"""Percentile climatologies: a quantile of the days around each slot of the year."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import numpy as np
from pipekit_array.arrays import Groups, reduction_inputs, table_like

from diagnostix._src.climate.climatology import Climatology, slot_groups
from diagnostix._src.climate.window import check_window
from diagnostix._src.reduce import require_axis
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = ["percentile_climatology"]

#: Slots sorted in one go: enough for few calls, few enough that the samples
#: gathered for them take about the memory of x (a day in 366, 11-day window).
_BLOCK = 32


def percentile_climatology(
    x: ArrayLike,
    slot: ArrayLike,
    *,
    q: float = 0.9,
    half_window: int = 5,
    n_slots: int = 366,
    axis: int = -1,
    valid: ArrayLike | None = None,
    base: ArrayLike | None = None,
) -> Climatology:
    """A quantile of the samples in a window around each slot of the year.

    c_q(d) = quantile_q { x(t) : |d(t) − d| ≤ h } over the valid samples of the
    base period, with the difference of slots taken round the year and the
    quantile interpolated linearly between samples, as `numpy.quantile` does.
    Hobday et al. (2016) take q = 0.9 and h = 5 days, then smooth over 31 days
    with `smooth_climatology`. dask has no ``take_along_axis``, so compute a dask
    array first.

    Args:
        x: Samples of any unit, along ``axis``.
        slot: The slot of each sample, 1 … ``n_slots``, as in `climatology`.
        q: The quantile, 0 to 1.
        half_window: h, in slots; the window is 2h + 1 slots.
        n_slots: The number of slots.
        axis: The axis of the samples.
        valid: Which samples to use (True = use), broadcast against ``x``. A NaN
            in a valid sample gives NaN.
        base: Which samples are in the base period, concrete booleans, one per
            sample; all if not given.

    Returns:
        The quantile of each slot as ``mean``, NaN where the window has no valid
        sample, and as ``count`` the number of valid samples of the slot itself,
        so that `smooth_climatology` weights it as it does a mean.

    Raises:
        BackendError: If ``x`` or ``valid`` is a DataArray or of another library.
        ValidationError: As `climatology`, or if ``q`` is not in 0 to 1, or the
            window is longer than the year.
        ValueError: If ``valid`` is not boolean.

    References:
        Hobday et al. (2016), https://doi.org/10.1016/j.pocean.2015.12.014

    Examples:
        >>> import numpy as np
        >>> slot = np.asarray([1, 2, 3, 4, 1, 2, 3, 4])
        >>> x = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        >>> out = percentile_climatology(x, slot, q=0.5, half_window=0, n_slots=4)
        >>> out.mean
        array([2., 3., 4., 5.])
        >>> percentile_climatology(x, slot, q=1.0, half_window=1, n_slots=4).mean
        array([7., 6., 7., 7.])
    """
    if not 0.0 <= q <= 1.0:
        msg = f"'q' must be in 0 to 1, got {q}"
        raise ValidationError(msg)
    # a NumPy scalar would make float32 samples float64
    q = float(q)
    if half_window < 0:
        msg = f"'half_window' must be at least 0, got {half_window}"
        raise ValidationError(msg)
    groups = slot_groups(slot, n_slots, base)
    check_window(2 * half_window + 1, n_slots, periodic=True)
    xp, samples, _, use = reduction_inputs(x, None, valid)
    require_axis(samples, axis)
    count = groups.count(samples, axis=axis, valid=use)
    samples = xp.moveaxis(samples, axis, -1)
    use = None if use is None else xp.moveaxis(use, axis, -1)
    near, inside = _window_table(groups, half_window)
    parts = []
    for first in range(0, n_slots, _BLOCK):
        block = slice(first, first + _BLOCK)
        parts.append(_quantile(xp, samples, use, near[block], inside[block], q))
    quantile = xp.concat(parts, axis=-1)
    return Climatology(
        mean=xp.moveaxis(quantile, -1, axis), count=count, n_slots=n_slots
    )


def _window_table(groups: Groups, half: int) -> tuple[np.ndarray, np.ndarray]:
    """The samples in the window of each slot, padded to the largest number.

    Args:
        groups: The samples of each slot.
        half: Half of the window.

    Returns:
        The indices, (slots, K), and which of them are samples and not padding.
    """
    shifts = range(-half, half + 1)
    index = np.concatenate([np.roll(groups.index, s, axis=0) for s in shifts], -1)
    inside = np.concatenate([np.roll(groups.member, s, axis=0) for s in shifts], -1)
    width = max(int(inside.sum(axis=-1).max()), 1)
    if inside.shape[-1] == 0:
        # no sample in the base period
        return np.zeros((len(index), 1), dtype=np.int64), np.zeros((len(index), 1)) > 0
    # the samples of the window before its padding
    order = np.argsort(~inside, axis=-1, kind="stable")[:, :width]
    return (
        np.take_along_axis(index, order, axis=-1),
        np.take_along_axis(inside, order, axis=-1),
    )


def _quantile(
    xp: ModuleType, x: Any, use: Any, near: np.ndarray, inside: np.ndarray, q: float
) -> Any:
    """The quantile of the samples ``near`` each slot, over the last axis of x."""
    index = table_like(near.reshape(-1), x, xp)
    shape = (*x.shape[:-1], *near.shape)
    values = xp.reshape(xp.take(x, index, axis=-1), shape)
    counted = xp.broadcast_to(table_like(inside, x, xp), shape)
    if use is not None:
        counted = counted & xp.reshape(xp.take(use, index, axis=-1), shape)
    broken = xp.any(counted & xp.isnan(values), axis=-1)
    # the samples that do not count sort last
    known = counted & ~xp.isnan(values)
    ordered = xp.sort(xp.where(known, values, xp.full_like(values, xp.inf)), axis=-1)
    number = xp.sum(xp.astype(known, xp.int32), axis=-1, keepdims=True)
    rank = table_like(np.arange(near.shape[-1]), x, xp)
    ordered = xp.where(rank < number, ordered, xp.zeros_like(ordered))
    # h = q (n − 1), between the samples ⌊h⌋ and ⌊h⌋ + 1
    last = xp.where(number > 0, number - 1, xp.zeros_like(number))
    position = q * xp.astype(last, x.dtype)
    lower = xp.astype(xp.floor(position), xp.int32)
    upper = xp.minimum(lower + 1, last)
    below = xp.take_along_axis(ordered, lower, axis=-1)
    above = xp.take_along_axis(ordered, upper, axis=-1)
    fraction = position - xp.astype(lower, x.dtype)
    # x₍ₗ₎ + (h − l) (x₍ₗ₊₁₎ − x₍ₗ₎)
    quantile = (below + fraction * (above - below))[..., 0]
    undefined = (number[..., 0] == 0) | broken
    return xp.where(undefined, xp.full_like(quantile, xp.nan), quantile)

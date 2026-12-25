"""Events of a series: runs of days in a state, what each was like, and its errors."""

from __future__ import annotations

import dataclasses
from types import ModuleType
from typing import Any

import numpy as np
from jaxtyping import Bool, Float, Int
from pipekit_array.arrays import (
    boolean_like,
    divide_or_nan,
    floating_inputs,
    namespace_of,
    register_record,
    table_like,
)

from diagnostix._src.climate.anomaly import anomaly
from diagnostix._src.climate.climatology import Climatology
from diagnostix._src.reduce import require_axis
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = ["EventErrors", "Events", "event_errors", "events", "runs"]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class Events:
    """The properties of each event of a series, on a last axis of K events.

    Series have different numbers of events, so a series with fewer than K is
    padded with NaN, and with False in ``censored``.

    Attributes:
        onset: t⁰, the index of the first sample.
        end: The index of the last sample, itself in the event.
        duration: D = end − onset + 1, in samples.
        peak: maxₜ i(t), the largest intensity, in the unit of x.
        mean_intensity: The mean of i(t) over the event, in the unit of x.
        censored: Whether the event touches an end of the record, so that its
            onset or its end is not known.
    """

    onset: Float[Any, "... K"]
    end: Float[Any, "... K"]
    duration: Float[Any, "... K"]
    peak: Float[Any, "... K"]
    mean_intensity: Float[Any, "... K"]
    censored: Bool[Any, "... K"]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class EventErrors:
    """Forecast minus reference for each reference event, NaN where it is missed.

    Attributes:
        onset: t⁰ of the forecast event minus the reference's, in samples; a late
            onset is positive.
        duration: The difference of the durations, in samples.
        peak: The difference of the peak intensities.
        mean_intensity: The difference of the mean intensities.
        match: The position of the matched forecast event, −1 for a miss.
    """

    onset: Float[Any, "... K"]
    duration: Float[Any, "... K"]
    peak: Float[Any, "... K"]
    mean_intensity: Float[Any, "... K"]
    match: Int[Any, "... K"]


def runs(
    mask: ArrayLike,
    *,
    min_length: int = 5,
    max_gap: int = 2,
    valid: ArrayLike | None = None,
    axis: int = -1,
) -> Any:
    """The event that each sample belongs to: long runs, with short gaps bridged.

    A run of True of at least ``min_length`` samples is an event. Then two events
    with at most ``max_gap`` samples between them become one, gap included. The
    defaults are the marine heatwaves of Hobday et al. (2016) on daily samples: a
    run too short to be an event extends none.

    Args:
        mask: Whether each sample is in the state, boolean, along ``axis``.
        min_length: The shortest run that counts, in samples, at least 1.
        max_gap: The longest gap that is bridged, in samples; 0 bridges none.
        valid: Which samples are known (True = known), broadcast against
            ``mask``. An unknown sample is in no run, and no gap that holds one is
            bridged.
        axis: The axis of the samples.

    Returns:
        Labels of the shape of ``mask``, int32: 0 outside the events, and 1, 2, …
        for the events of each series in order.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If ``min_length`` or ``max_gap`` is too small, or there is
            no such axis.
        ValueError: If ``mask`` or ``valid`` is not boolean.

    References:
        Hobday et al. (2016), https://doi.org/10.1016/j.pocean.2015.12.014

    Examples:
        >>> import numpy as np
        >>> hot = np.asarray([1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1]) > 0
        >>> runs(hot, min_length=2, max_gap=1)
        array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 2, 2], dtype=int32)
        >>> runs(hot, min_length=3, max_gap=0)
        array([1, 1, 1, 0, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0], dtype=int32)
    """
    if min_length < 1:
        msg = f"'min_length' must be at least 1, got {min_length}"
        raise ValidationError(msg)
    if max_gap < 0:
        msg = f"'max_gap' must be at least 0, got {max_gap}"
        raise ValidationError(msg)
    xp = namespace_of(mask, valid)
    ref = next((a for a in (mask, valid) if not isinstance(a, list | tuple)), None)
    ref = np.asarray(mask) if ref is None else ref
    state = boolean_like(mask, ref, xp, name="mask")
    known = None
    if valid is not None:
        known = boolean_like(valid, ref, xp)
        state, known = xp.broadcast_arrays(state, known)
        state = state & known
    require_axis(state, axis)
    state = xp.moveaxis(state, axis, -1)
    event = _long_runs(xp, state, min_length)
    if max_gap > 0:
        unknown = None if known is None else ~xp.moveaxis(known, axis, -1)
        event = event | _short_gaps(xp, event, unknown, max_gap)
    before = xp.concat([xp.zeros_like(event[..., :1]), event[..., :-1]], axis=-1)
    starts = xp.astype(event & ~before, xp.int32)
    # the k-th start opens event k
    labels = xp.cumulative_sum(starts, axis=-1, dtype=xp.int32)
    labels = xp.where(event, labels, xp.zeros_like(labels))
    return xp.moveaxis(labels, -1, axis)


def events(
    x: ArrayLike,
    labels: ArrayLike,
    climatology: Climatology,
    slot: ArrayLike,
    *,
    max_events: int | None = None,
    axis: int = -1,
) -> Events:
    """The onset, end, duration and intensity of each event of each series.

    The intensity i(t) = x(t) − x̄(d(t)) is the departure from the mean
    climatology, not from the threshold that made the events.

    Args:
        x: Samples of any unit, along ``axis``.
        labels: The event of each sample, integers of the shape of ``x``: 0 for
            none, from `runs`.
        climatology: x̄, the mean climatology, with its slots on the same axis.
        slot: The slot of each sample, as for `anomaly`, concrete integers.
        max_events: K, the number of events to hold; the largest label if not
            given, which needs concrete labels, so pass it under ``jax.jit``. A
            series with more events loses the later ones.
        axis: The axis of the samples.

    Returns:
        The properties, with ``axis`` replaced by a last axis of K events.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: As `anomaly`, or if ``labels`` is not of integers of the
            shape of ``x``.

    Examples:
        >>> import numpy as np
        >>> from diagnostix.climate import climatology
        >>> x = np.asarray([0.0, 2.0, 4.0, 0.0, 0.0, 3.0])
        >>> month = np.ones(6, dtype=int)
        >>> flat = climatology(np.zeros(6), month, n_slots=12)
        >>> out = events(x, runs(x > 1.0, min_length=1), flat, month)
        >>> out.onset, out.duration, out.peak
        (array([1.]), array([5.]), array([4.]))
        >>> out = events(x, runs(x > 1.0, min_length=1, max_gap=0), flat, month)
        >>> out.mean_intensity, out.censored
        (array([3., 3.]), array([False,  True]))
    """
    xp = namespace_of(x, labels, climatology.mean)
    intensity = anomaly(x, climatology, slot, axis=axis)
    if isinstance(labels, list | tuple | np.ndarray):
        labels = table_like(np.asarray(labels), intensity, xp)
    if not xp.isdtype(labels.dtype, "integral") or labels.shape != intensity.shape:
        msg = (
            f"'labels' must be integers of the shape {tuple(intensity.shape)} of 'x', "
            f"got {labels.dtype} of shape {tuple(labels.shape)}"
        )
        raise ValidationError(msg)
    if max_events is None:
        max_events = int(xp.max(labels)) if 0 not in labels.shape else 0
    intensity = xp.moveaxis(intensity, axis, -1)
    labels = xp.moveaxis(labels, axis, -1)
    n = intensity.shape[-1]
    index = xp.astype(table_like(np.arange(n), intensity, xp), intensity.dtype)
    index = xp.broadcast_to(index, intensity.shape)
    columns = [
        _one_event(xp, intensity, labels == k, index) for k in range(1, max_events + 1)
    ]
    if not columns:
        none = intensity[..., :0]
        return Events(none, none, none, none, none, none > 0)
    return Events(*(xp.stack(parts, axis=-1) for parts in zip(*columns, strict=True)))


def event_errors(
    forecast: Events, reference: Events, *, min_overlap: int = 1
) -> EventErrors:
    """The errors of the forecast events that match the reference's.

    Two events match when they share at least ``min_overlap`` samples, and each is
    the one that the other shares most samples with, the earlier of equals. So an
    event has at most one match, and of two forecast events inside one reference
    event the shorter has none.

    Args:
        forecast: The events of the forecast, from `events`.
        reference: The events of the reference, of the same series; repeat it for
            each member of an ensemble.
        min_overlap: The fewest shared samples of a match, at least 1.

    Returns:
        The errors, on the events of the reference. The forecast events in no
        ``match`` are the false alarms.

    Raises:
        BackendError: If the two are of different libraries.
        ValidationError: If ``min_overlap`` is less than 1, or the two are not of as
            many series.

    Examples:
        >>> import numpy as np
        >>> from diagnostix.climate import climatology
        >>> month = np.ones(8, dtype=int)
        >>> flat = climatology(np.zeros(8), month, n_slots=12)
        >>> def found(x):
        ...     return events(x, runs(x > 0, min_length=2), flat, month)
        >>> truth = np.asarray([0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        >>> out = event_errors(found(np.roll(truth, 1) * 2.0), found(truth))
        >>> out.onset, out.duration, out.peak
        (array([1.]), array([0.]), array([2.]))
    """
    if min_overlap < 1:
        msg = f"'min_overlap' must be at least 1, got {min_overlap}"
        raise ValidationError(msg)
    xp, (first, last, start, stop) = floating_inputs(
        forecast.onset, forecast.end, reference.onset, reference.end
    )
    if first.shape[:-1] != start.shape[:-1]:
        msg = (
            "'forecast' and 'reference' must have the events of the same series, got "
            f"shapes {tuple(first.shape)} and {tuple(start.shape)}"
        )
        raise ValidationError(msg)
    if 0 in (first.shape[-1], start.shape[-1]):
        missed = xp.full_like(start, xp.nan)
        none = xp.astype(xp.full_like(start, -1), xp.int32)
        return EventErrors(missed, missed, missed, missed, none)
    # shared samples, (..., K of the forecast, K of the reference)
    shared = xp.minimum(last[..., :, None], stop[..., None, :])
    shared = shared - xp.maximum(first[..., :, None], start[..., None, :]) + 1.0
    shared = xp.where(shared >= min_overlap, shared, xp.zeros_like(shared))
    of_reference = xp.argmax(shared, axis=-2)
    of_forecast = xp.argmax(shared, axis=-1)
    order = table_like(np.arange(start.shape[-1]), start, xp)
    order = xp.broadcast_to(order, of_reference.shape)
    mutual = xp.take_along_axis(of_forecast, of_reference, axis=-1) == order
    found = mutual & (xp.max(shared, axis=-2) > 0)

    def error(name: str) -> Any:
        _, (ours, theirs) = floating_inputs(
            getattr(forecast, name), getattr(reference, name)
        )
        difference = xp.take_along_axis(ours, of_reference, axis=-1) - theirs
        return xp.where(found, difference, xp.full_like(difference, xp.nan))

    return EventErrors(
        onset=error("onset"),
        duration=error("duration"),
        peak=error("peak"),
        mean_intensity=error("mean_intensity"),
        match=xp.where(found, of_reference, xp.full_like(of_reference, -1)),
    )


def _long_runs(xp: ModuleType, state: Any, length: int) -> Any:
    """The samples of ``state`` in a run of at least ``length``, on the last axis.

    An opening: a run of ``length`` ends where the last ``length`` samples are all
    True, and each such end marks the ``length`` samples up to it.
    """
    if length == 1:
        return state
    n = state.shape[-1]
    if length > n:
        return xp.zeros_like(state)
    # cₜ, the number of True before t, so that a sum over a window is a difference
    total = _counted(xp, state)
    full = total[..., length:] - total[..., :-length] == length
    # `full` starts at the first sample of its window
    pad = xp.zeros_like(state[..., : length - 1])
    marks = _counted(xp, xp.concat([pad, full, pad], axis=-1))
    return marks[..., length:] - marks[..., :-length] > 0


def _counted(xp: ModuleType, state: Any) -> Any:
    """The number of True before each sample, and at the end of all of them."""
    ones = xp.astype(state, xp.int32)
    total = xp.cumulative_sum(ones, axis=-1, dtype=xp.int32)
    return xp.concat([xp.zeros_like(ones[..., :1]), total], axis=-1)


def _short_gaps(xp: ModuleType, event: Any, unknown: Any, max_gap: int) -> Any:
    """The samples between two events at most ``max_gap`` apart."""
    before = _counted(xp, event)
    between = (before[..., 1:] > 0) & (before[..., 1:] < before[..., -1:])
    gap = ~event & between & ~_long_runs(xp, ~event, max_gap + 1)
    if unknown is None:
        return gap
    # an unknown sample closes the whole of its gap, at most max_gap samples
    closed = gap & unknown
    edge = xp.zeros_like(closed[..., :1])
    for _ in range(max_gap - 1):
        left = xp.concat([edge, closed[..., :-1]], axis=-1)
        right = xp.concat([closed[..., 1:], edge], axis=-1)
        closed = gap & (closed | left | right)
    return gap & ~closed


def _one_event(
    xp: ModuleType, intensity: Any, inside: Any, index: Any
) -> tuple[Any, ...]:
    """The fields of `Events` for the event whose samples are ``inside``."""
    n = intensity.shape[-1]
    dtype = intensity.dtype
    exists = xp.any(inside, axis=-1)
    infinite = xp.full_like(intensity, xp.inf)
    zero = xp.zeros_like(intensity)
    onset = xp.min(xp.where(inside, index, infinite), axis=-1)
    end = xp.max(xp.where(inside, index, -infinite), axis=-1)
    peak = xp.max(xp.where(inside, intensity, -infinite), axis=-1)
    number = xp.sum(xp.astype(inside, dtype), axis=-1, dtype=dtype)
    # ī = (1 / D) ∑ₜ i(t)
    total = xp.sum(xp.where(inside, intensity, zero), axis=-1, dtype=dtype)
    mean = divide_or_nan(total, number, xp)
    nan = xp.full_like(onset, xp.nan)
    onset, end, peak = (xp.where(exists, a, nan) for a in (onset, end, peak))
    censored = exists & ((onset == 0) | (end == n - 1))
    return onset, end, end - onset + 1.0, peak, mean, censored

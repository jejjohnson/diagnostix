"""Percentile climatologies, and the events of a series and their errors."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from _backends import (
    EAGER_KINDS,
    assert_backends_agree,
    assert_refuses_dataarrays,
    needs_jax,
)
from hypothesis import given, strategies as st
from pipekit_array.testing import (
    assert_finite_gradient,
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
)

from diagnostix import ValidationError
from diagnostix.climate import (
    Climatology,
    Events,
    climatology,
    event_errors,
    events,
    percentile_climatology,
    runs,
    smooth_climatology,
)


NAN = np.nan
EVENT_FIELDS = [f.name for f in dataclasses.fields(Events)]


def window_quantile(
    x: np.ndarray, slot: np.ndarray, q: float, half: int, n_slots: int
) -> np.ndarray:
    """`numpy.quantile` over the window of each slot, one slot at a time."""
    out = np.full(n_slots, NAN)
    for d in range(1, n_slots + 1):
        apart = np.abs(slot - d)
        near = np.minimum(apart, n_slots - apart) <= half
        chosen = x[near & ~np.isnan(x)]
        if chosen.size:
            out[d - 1] = np.quantile(chosen, q)
    return out


def scanned_runs(state: np.ndarray, known: np.ndarray, length: int, gap: int) -> Any:
    """`runs` by its definition, one sample at a time."""
    found: list[list[int]] = []
    start = None
    for t, on in enumerate([*(state & known), False]):
        if on and start is None:
            start = t
        elif not on and start is not None:
            if t - start >= length:
                found.append([start, t - 1])
            start = None
    joined: list[list[int]] = []
    for first, last in found:
        if joined:
            between = slice(joined[-1][1] + 1, first)
            if first - joined[-1][1] - 1 <= gap and known[between].all():
                joined[-1][1] = last
                continue
        joined.append([first, last])
    labels = np.zeros(state.size, dtype=np.int32)
    for k, (first, last) in enumerate(joined, start=1):
        labels[first : last + 1] = k
    return labels


def flat(n: int) -> tuple[Climatology, np.ndarray]:
    """A climatology of 0 in one slot, and the slot of each of n samples."""
    slot = np.ones(n, dtype=np.int64)
    return climatology(np.zeros(n), slot, n_slots=1), slot


class TestPercentileClimatology:
    @pytest.mark.parametrize(("q", "half"), [(0.9, 5), (0.1, 0), (0.5, 40), (1.0, 2)])
    def test_numpy_quantile_over_the_window(self, q: float, half: int) -> None:
        rng = np.random.default_rng(0)
        slot = np.tile(np.arange(1, 91), 6)
        x = rng.normal(size=(3, slot.size))
        out = percentile_climatology(x, slot, q=q, half_window=half, n_slots=90)
        expected = np.stack([window_quantile(row, slot, q, half, 90) for row in x])
        # one interpolation in float64: rounding only
        assert_matches_oracle(out.mean, expected, rtol=1e-12, atol=1e-14)
        assert (out.count == 6).all()

    def test_uneven_slots_and_missing_samples(self) -> None:
        rng = np.random.default_rng(1)
        # no sample in slots 21 to 30, so slot 25 has none in its window
        slot = rng.integers(1, 21, size=300)
        x = rng.normal(size=(2, 300))
        valid = rng.random(x.shape) > 0.3
        seen = np.where(valid, x, NAN)
        out = percentile_climatology(
            seen, slot, q=0.9, half_window=2, n_slots=30, valid=valid
        )
        expected = np.stack([window_quantile(row, slot, 0.9, 2, 30) for row in seen])
        # one interpolation in float64: rounding only
        assert_matches_oracle(out.mean, expected, rtol=1e-12, atol=1e-14)
        assert np.isnan(out.mean[:, 24]).all()
        count = climatology(seen, slot, n_slots=30, valid=valid).count
        assert_matches_oracle(out.count, count, rtol=0.0)

    def test_base_excludes_its_complement(self) -> None:
        slot = np.tile(np.arange(1, 13), 4)
        early = np.arange(48) < 24
        x = np.random.default_rng(2).normal(size=48)
        out = percentile_climatology(
            np.where(early, x, 1e9), slot, half_window=1, n_slots=12, base=early
        )
        expected = percentile_climatology(
            x[early], slot[early], half_window=1, n_slots=12
        )
        assert_matches_oracle(out.mean, expected.mean, rtol=0.0)
        empty = percentile_climatology(
            x, slot, half_window=1, n_slots=12, base=np.zeros(48, dtype=bool)
        )
        assert np.isnan(empty.mean).all() and (empty.count == 0).all()

    def test_a_nan_in_a_valid_sample_gives_nan_in_its_window(self) -> None:
        slot = np.tile(np.arange(1, 13), 2)
        x = np.arange(24.0)
        x[3] = NAN
        out = percentile_climatology(x, slot, half_window=1, n_slots=12)
        assert np.flatnonzero(np.isnan(out.mean)).tolist() == [2, 3, 4]

    def test_float32_stays_float32(self) -> None:
        x = np.arange(24, dtype=np.float32)
        slot = np.tile(np.arange(1, 13), 2)
        out = percentile_climatology(
            x, slot, q=np.float64(0.9), half_window=1, n_slots=12
        )
        assert out.mean.dtype == np.float32

    def test_samples_on_the_first_axis_and_smoothing(self) -> None:
        slot = np.tile(np.arange(1, 13), 5)
        x = np.random.default_rng(3).normal(size=(60, 4))
        out = percentile_climatology(x, slot, half_window=1, n_slots=12, axis=0)
        expected = percentile_climatology(x.T, slot, half_window=1, n_slots=12)
        assert_matches_oracle(out.mean, expected.mean.T, rtol=0.0)
        assert smooth_climatology(out, 3, axis=0).mean.shape == (12, 4)

    def test_backends(self) -> None:
        slot = np.tile(np.arange(1, 41), 3)
        x = np.random.default_rng(4).normal(size=(2, 120))
        valid = np.random.default_rng(5).random(x.shape) > 0.2

        def fn(x: Any, valid: Any) -> Any:
            out = percentile_climatology(
                x, slot, half_window=2, n_slots=40, valid=valid
            )
            return out.mean, out.count

        # float32 rounding of values of order 1 to 10
        assert_backends_agree(fn, x, valid, kinds=EAGER_KINDS, atol32=1e-6)
        assert_refuses_dataarrays(fn, x, valid)

    @needs_jax
    def test_transforms_and_gradients(self) -> None:
        slot = np.tile(np.arange(1, 7), 4)
        x = np.random.default_rng(6).normal(size=(3, 24))

        def fn(x: Any) -> Any:
            return percentile_climatology(x, slot, half_window=1, n_slots=6).mean

        assert_traces(fn, x)
        assert_grad_matches_fd(fn, x[0])
        valid = np.ones(24, dtype=bool)
        valid[[0, 5]] = False
        assert_finite_gradient(
            lambda x: (
                percentile_climatology(
                    x, slot, half_window=1, n_slots=6, valid=valid
                ).mean
            ),
            np.where(valid, x[0], NAN),
        )

    def test_bad_arguments(self) -> None:
        x, slot = np.zeros(12), np.arange(1, 13)
        with pytest.raises(ValidationError, match="'q' must be in 0 to 1"):
            percentile_climatology(x, slot, q=90, n_slots=12)
        with pytest.raises(ValidationError, match="'half_window' must be at least 0"):
            percentile_climatology(x, slot, half_window=-1, n_slots=12)
        with pytest.raises(ValidationError, match="must not exceed the period"):
            percentile_climatology(x, slot, half_window=6, n_slots=12)
        with pytest.raises(ValidationError, match="no axis 1"):
            percentile_climatology(x, slot, half_window=1, n_slots=12, axis=1)


class TestRuns:
    def test_short_runs_go_and_short_gaps_are_bridged(self) -> None:
        #                    5 days,       2 off, 5 days,     3 off,  4 days
        hot = np.asarray([1] * 5 + [0] * 2 + [1] * 5 + [0] * 3 + [1] * 4) > 0
        labels = runs(hot)
        assert labels.dtype == np.int32
        assert labels.tolist() == [1] * 12 + [0] * 7
        # a short run beyond a short gap extends no event
        hot = np.asarray([1] * 5 + [0] + [1] * 4 + [0] * 4) > 0
        assert runs(hot).tolist() == [1] * 5 + [0] * 9

    @given(
        st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=40),
        st.integers(1, 6),
        st.integers(0, 5),
    )
    def test_the_definition(
        self, days: list[tuple[bool, bool]], length: int, gap: int
    ) -> None:
        state, unknown = np.asarray(days).T
        # most samples are known
        known = ~(unknown & np.roll(unknown, 1))
        out = runs(state, min_length=length, max_gap=gap, valid=known)
        expected = scanned_runs(state, known, length, gap)
        assert out.tolist() == expected.tolist()
        everything = np.ones_like(known)
        out = runs(state, min_length=length, max_gap=gap)
        expected = scanned_runs(state, everything, length, gap)
        assert out.tolist() == expected.tolist()

    def test_an_unknown_day_is_not_bridged(self) -> None:
        hot = np.asarray([1, 1, 0, 0, 1, 1]) > 0
        known = np.asarray([1, 1, 1, 0, 1, 1]) > 0
        assert runs(hot, min_length=2).tolist() == [1] * 6
        assert runs(hot, min_length=2, valid=known).tolist() == [1, 1, 0, 0, 2, 2]

    def test_axis_and_backends(self) -> None:
        rng = np.random.default_rng(0)
        hot, known = rng.random((4, 60)) > 0.4, rng.random((4, 60)) > 0.05

        def fn(hot: Any, known: Any) -> Any:
            return runs(hot, min_length=3, max_gap=2, valid=known)

        expected = fn(hot, known)
        out = runs(hot.T, min_length=3, max_gap=2, valid=known.T, axis=0)
        assert (expected == out.T).all()
        assert_backends_agree(fn, hot, known, kinds=EAGER_KINDS)
        assert_refuses_dataarrays(fn, hot, known)
        assert runs(hot[0].tolist(), min_length=3).shape == (60,)

    @needs_jax
    def test_transforms(self) -> None:
        hot = np.random.default_rng(1).random((3, 40)) > 0.4
        assert_traces(lambda hot: runs(hot, min_length=3), hot)

    def test_bad_arguments(self) -> None:
        hot = np.ones(4, dtype=bool)
        with pytest.raises(ValidationError, match="'min_length' must be at least 1"):
            runs(hot, min_length=0)
        with pytest.raises(ValidationError, match="'max_gap' must be at least 0"):
            runs(hot, max_gap=-1)
        with pytest.raises(ValueError, match="'mask' must be boolean"):
            runs(np.ones(4))
        with pytest.raises(ValidationError, match="no axis 1"):
            runs(hot, axis=1)


class TestEvents:
    def test_planted_heatwaves_are_recovered(self) -> None:
        # ten years of an annual cycle, with two heatwaves in the last
        slot = np.tile(np.arange(1, 366), 10)
        cycle = 15.0 + 5.0 * np.cos(2.0 * np.pi * slot / 365.0)
        x = cycle + np.random.default_rng(0).normal(scale=0.1, size=slot.size)
        early = np.arange(slot.size) < 9 * 365
        first, second = 9 * 365 + 40, 9 * 365 + 200
        x[first : first + 12] = cycle[first : first + 12] + 3.0
        x[second : second + 7] = cycle[second : second + 7] + np.asarray(
            [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]
        )
        mean = climatology(x, slot, n_slots=365, base=early)
        mean = smooth_climatology(mean, 31)
        p90 = percentile_climatology(x, slot, n_slots=365, base=early)
        p90 = smooth_climatology(p90, 31)
        labels = runs(x > p90.mean[slot - 1])
        late = np.where(early, 0, labels)
        out = events(x, runs(late > 0), mean, slot)
        assert out.onset.tolist() == [first, second]
        assert out.duration.tolist() == [12.0, 7.0]
        # 31 days take (31² − 1) / 24 of the curvature off the cycle, at most 0.06,
        # and the noise of the climatology is 0.1 / √(9 × 31)
        assert_matches_oracle(out.peak, np.asarray([3.0, 4.0]), rtol=0.0, atol=0.08)
        expected = np.asarray([3.0, 16.0 / 7.0])
        assert_matches_oracle(out.mean_intensity, expected, rtol=0.0, atol=0.08)
        assert not out.censored.any()

    def test_a_series_with_fewer_events_is_padded(self) -> None:
        x = np.asarray([[2.0, 0.0, 3.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
        clim, slot = flat(5)
        labels = runs(x > 0, min_length=1, max_gap=0)
        shared = Climatology(np.zeros((2, 1)), np.ones((2, 1), np.int32), 1)
        out = events(x, labels, shared, slot)
        assert_matches_oracle(out.onset, np.asarray([[0.0, 2.0], [1.0, NAN]]), rtol=0)
        assert_matches_oracle(out.end, np.asarray([[0.0, 3.0], [1.0, NAN]]), rtol=0)
        assert_matches_oracle(out.peak, np.asarray([[2.0, 3.0], [1.0, NAN]]), rtol=0)
        mean = np.asarray([[2.0, 2.0], [1.0, NAN]])
        assert_matches_oracle(out.mean_intensity, mean, rtol=0)
        assert out.censored.tolist() == [[True, False], [False, False]]
        moved = Climatology(shared.mean.T, shared.count.T, 1)
        other = events(x.T, labels.T, moved, slot, axis=0)
        assert_matches_oracle(other.peak, out.peak, rtol=0)
        assert events(x[1], labels[1], clim, slot, max_events=3).onset.shape == (3,)

    def test_no_events(self) -> None:
        clim, slot = flat(4)
        out = events(np.zeros(4), np.zeros(4, dtype=int), clim, slot)
        assert out.onset.shape == (0,) and out.censored.dtype == bool

    def test_backends_and_transforms(self) -> None:
        x = np.random.default_rng(1).normal(size=(3, 16)) + 0.3
        labels = runs(x > 0, min_length=2, max_gap=1)
        _, slot = flat(16)
        k = int(labels.max())

        def fn(x: Any, labels: Any) -> Any:
            clim = climatology(x * 0.0, slot, n_slots=1)
            out = events(x, labels, clim, slot, max_events=k)
            return out.onset, out.duration, out.peak, out.mean_intensity, out.censored

        # float32 rounding of values of order 1 to 10
        assert_backends_agree(fn, x, labels, kinds=EAGER_KINDS, atol32=1e-6)
        assert_refuses_dataarrays(
            lambda x: fn(x, labels),
            x,
        )
        assert_traces(fn, x, labels)

    @needs_jax
    def test_gradients(self) -> None:
        x = np.asarray([0.0, 1.0, 3.0, 2.0, 0.0, 1.0, 2.5])
        labels = runs(x > 0, min_length=2, max_gap=0)
        clim, slot = flat(7)

        def fn(x: Any) -> Any:
            out = events(x, labels, clim, slot, max_events=2)
            return out.peak + out.mean_intensity

        assert_grad_matches_fd(fn, x)

    def test_labels_that_are_not(self) -> None:
        clim, slot = flat(4)
        with pytest.raises(ValidationError, match="'labels' must be integers"):
            events(np.zeros(4), np.zeros(4), clim, slot)
        with pytest.raises(ValidationError, match=r"of the shape \(4,\)"):
            events(np.zeros(4), np.zeros(3, dtype=int), clim, slot)


def found(x: np.ndarray) -> Events:
    clim, slot = flat(x.size)
    return events(x, runs(x > 0, min_length=2, max_gap=0), clim, slot)


class TestEventErrors:
    def test_identical_events_have_no_error(self) -> None:
        ours = found(np.asarray([0.0, 1, 2, 0, 0, 3, 4, 5, 0]))
        out = event_errors(ours, ours)
        for name in ("onset", "duration", "peak", "mean_intensity"):
            assert getattr(out, name).tolist() == [0.0, 0.0]
        assert out.match.tolist() == [0, 1]

    def test_planted_shifts(self) -> None:
        reference = found(np.asarray([0.0, 1, 2, 1, 0, 0, 0, 3, 3, 0, 0, 1, 1]))
        # two days late and half a degree weaker, missed, and one day longer
        forecast = found(np.asarray([0.0, 0, 0, 1.5, 1, 0, 0, 0, 0, 0, 2, 2, 2]))
        out = event_errors(forecast, reference)
        assert out.match.tolist() == [0, -1, 1]
        assert_matches_oracle(out.onset, np.asarray([2.0, NAN, -1.0]), rtol=0)
        assert_matches_oracle(out.duration, np.asarray([-1.0, NAN, 1.0]), rtol=0)
        assert_matches_oracle(out.peak, np.asarray([-0.5, NAN, 1.0]), rtol=0)
        # the first pair shares one day only
        out = event_errors(forecast, reference, min_overlap=2)
        assert out.match.tolist() == [-1, -1, 1]

    def test_one_match_for_an_event_that_was_split(self) -> None:
        reference = found(np.asarray([0.0, 1, 1, 1, 1, 1, 1, 0]))
        forecast = found(np.asarray([0.0, 1, 1, 0, 1, 1, 1, 0]))
        assert event_errors(forecast, reference).match.tolist() == [1]
        assert event_errors(reference, forecast).match.tolist() == [-1, 0]

    def test_no_events_in_the_forecast(self) -> None:
        reference = found(np.asarray([0.0, 1, 1, 0]))
        out = event_errors(found(np.zeros(4)), reference)
        assert out.match.tolist() == [-1] and np.isnan(out.onset).all()

    def test_backends_and_transforms(self) -> None:
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=(2, 3, 16)) + 0.4
        _, slot = flat(16)
        labels = [runs(z > 0, min_length=2) for z in (x, y)]
        k = max(int(a.max()) for a in labels)

        def fn(x: Any, y: Any, a: Any, b: Any) -> Any:
            clim = climatology(x * 0.0, slot, n_slots=1)
            ours = events(x, a, clim, slot, max_events=k)
            theirs = events(y, b, clim, slot, max_events=k)
            out = event_errors(ours, theirs)
            return out.onset, out.duration, out.peak, out.mean_intensity, out.match

        # float32 rounding of values of order 1 to 10
        assert_backends_agree(fn, x, y, *labels, kinds=EAGER_KINDS, atol32=1e-6)
        assert_traces(fn, x, y, *labels)

    @pytest.mark.parametrize("any_event", [True, False])
    def test_other_series(self, any_event: bool) -> None:
        slot = np.ones(8, dtype=int)
        flat = climatology(np.zeros(8), slot, n_slots=12)
        x = np.asarray([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        one = events(x, runs(x > 0, min_length=2), flat, slot)
        two = Events(*(np.stack([getattr(one, f)] * 2) for f in EVENT_FIELDS))
        if not any_event:
            two = Events(*(getattr(two, f)[..., :0] for f in EVENT_FIELDS))
        for pair in ((two, one), (one, two)):
            with pytest.raises(ValidationError, match="of the same series"):
                event_errors(*pair)

    def test_bad_overlap(self) -> None:
        ours = found(np.asarray([0.0, 1, 1, 0]))
        with pytest.raises(ValidationError, match="'min_overlap' must be at least 1"):
            event_errors(ours, ours, min_overlap=0)

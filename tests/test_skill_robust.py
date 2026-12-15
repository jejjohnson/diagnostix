"""Robust and relative point scores, and the regression slope."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from _backends import (
    EAGER_KINDS,
    assert_backends_agree,
    assert_refuses_dataarrays,
    needs_jax,
)
from pipekit_array.testing import (
    assert_finite_gradient,
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
)

from diagnostix import ValidationError
from diagnostix.skill import (
    correlation,
    mape,
    median_absolute_error,
    regression_slope,
    smape,
)


def xskillscore() -> tuple[ModuleType, ModuleType]:
    """xskillscore and xarray, or a skip where they are missing."""
    with warnings.catch_warnings():
        # properscoring has an invalid escape sequence in a docstring
        warnings.simplefilter("ignore", SyntaxWarning)
        xs = pytest.importorskip("xskillscore")
    return xs, pytest.importorskip("xarray")


def noise(seed: int, *shape: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape)


def weighted_median(values: Any, weights: Any) -> float:
    """The interpolated weighted median, one element at a time."""
    order = np.argsort(values)
    e, w = np.asarray(values)[order], np.asarray(weights)[order]
    keep = w > 0
    e, w = e[keep], w[keep]
    share = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(0.5, share, e))


def numpy_scores(p: Any, r: Any, w: Any) -> dict[str, float]:
    """Each score of two 1-D samples from its formula."""
    anomaly_p = p - np.average(p, weights=w)
    anomaly_r = r - np.average(r, weights=w)
    return {
        "median_absolute_error": weighted_median(np.abs(p - r), w),
        "mape": np.average(np.abs(p - r) / np.abs(r), weights=w),
        "smape": np.average(np.abs(p - r) / (np.abs(p) + np.abs(r)), weights=w),
        "regression_slope": np.average(anomaly_p * anomaly_r, weights=w)
        / np.average(anomaly_r**2, weights=w),
    }


SCORES: dict[str, Callable[..., Any]] = {
    "median_absolute_error": median_absolute_error,
    "mape": mape,
    "smape": smape,
    "regression_slope": regression_slope,
}


@pytest.mark.parametrize("name", SCORES)
class TestRobust:
    def test_numpy(self, name: str) -> None:
        p, r = noise(0, 2, 3, 21)
        r = 2.0 + r
        p = r + 0.5 * p
        w = np.random.default_rng(1).random((3, 21))
        expected = [numpy_scores(*one)[name] for one in zip(p, r, w, strict=True)]
        score = SCORES[name]
        assert_matches_oracle(score(p, r, weights=w, axis=-1), expected, rtol=1e-12)
        pooled = numpy_scores(p.ravel(), r.ravel(), np.ones(63))[name]
        assert float(score(p, r)) == pytest.approx(pooled, rel=1e-12)
        moved = score(np.moveaxis(p, 1, 0), np.moveaxis(r, 1, 0), axis=(1, 0))
        assert float(moved) == pytest.approx(pooled, rel=1e-12)

    @pytest.mark.validation
    def test_xskillscore(self, name: str) -> None:
        xs, xr = xskillscore()
        p, r = noise(2, 2, 3, 30)
        r = 2.0 + r
        p = r + 0.5 * p
        a = xr.DataArray(r, dims=("y", "x"))
        b = xr.DataArray(p, dims=("y", "x"))
        if name == "regression_slope":
            # linslope(a, b) is the slope of b on a
            expected = xs.linslope(a, b, dim="x")
        else:
            expected = getattr(xs, name)(a, b, dim="x")
        out = SCORES[name](p, r, axis=-1)
        assert_matches_oracle(out, expected.values, rtol=1e-12)

    def test_gaps_are_the_score_of_what_is_left(self, name: str) -> None:
        p, r, w = noise(3, 3, 40)
        r, w = 2.0 + r, np.abs(w)
        valid = np.arange(40) % 3 != 0
        score = SCORES[name]
        expected = score(p[valid], r[valid], weights=w[valid])
        for hole in (np.nan, np.inf, 1e6):
            q = np.where(valid, p, hole), np.where(valid, r, hole)
            got = score(*q, weights=w, valid=valid)
            assert_matches_oracle(got, expected, rtol=1e-12)

    def test_a_nan_in_a_valid_cell_and_no_cell(self, name: str) -> None:
        p, r = noise(4, 2, 4, 6)
        r = 2.0 + r
        p[1, 2] = np.nan
        out = SCORES[name](p, r, axis=-1)
        assert np.isnan(out[1])
        assert np.isfinite(np.delete(out, 1)).all()
        assert np.isnan(SCORES[name](p, r, weights=0.0))

    @pytest.mark.slow
    def test_backends_and_precision(self, name: str) -> None:
        def of(p: Any, r: Any, w: Any, m: Any) -> Any:
            return SCORES[name](p, r, weights=w, valid=m, axis=-1)

        rng = np.random.default_rng(5)
        p, r, w = 1.0 + rng.random((3, 2, 12))
        m = rng.random((2, 12)) > 0.2
        kinds = EAGER_KINDS if name == "median_absolute_error" else None
        assert_backends_agree(of, p, r, w, m, rtol32=2e-5, kinds=kinds)
        assert_traces(of, p[None], r[None], w[None], m[None])
        assert_refuses_dataarrays(lambda p, r, w: of(p, r, w, m), p, r, w)
        assert_grad_matches_fd(lambda p: of(p, r, w, m), p, rtol=1e-5)
        assert_grad_matches_fd(lambda r: of(p, r, w, m), r, rtol=1e-5)

    @needs_jax
    def test_gradient_beside_a_gap(self, name: str) -> None:
        p, r = noise(6, 2, 3, 6)
        r = 2.0 + r
        valid = np.arange(6) != 2
        p, r = (np.where(valid, a, np.nan) for a in (p, r))

        def of(p: Any) -> Any:
            return SCORES[name](p, r, valid=valid, axis=-1)

        assert_finite_gradient(of, p)

    def test_errors(self, name: str) -> None:
        p, r = noise(7, 2, 5)
        with pytest.raises(ValidationError, match="no axis 1"):
            SCORES[name](p, r, axis=1)
        with pytest.raises(ValueError, match="'valid' must be boolean"):
            SCORES[name](p, r, valid=np.ones(5))


class TestCases:
    def test_the_median_of_equal_weights_is_numpy_s(self) -> None:
        for n in (1, 2, 5, 6):
            p, r = noise(10 + n, 2, n)
            expected = np.median(np.abs(p - r))
            assert float(median_absolute_error(p, r)) == pytest.approx(expected)

    def test_the_median_ignores_a_wild_cell(self) -> None:
        r = noise(20, 9)
        p = r + 0.1
        p[0] += 1e6
        assert float(median_absolute_error(p, r)) == pytest.approx(0.1, rel=1e-9)

    def test_a_zero_reference(self) -> None:
        assert float(mape([0.0, 1.0], [0.0, 2.0])) == 0.25
        assert float(mape([1.0, 1.0], [0.0, 2.0])) == np.inf
        assert float(smape([0.0, 1.0], [0.0, 3.0])) == 0.25

    def test_the_slope_is_correlation_times_the_ratio_of_spreads(self) -> None:
        p, r = noise(21, 2, 50)
        expected = float(correlation(p, r)) * p.std() / r.std()
        assert float(regression_slope(p, r)) == pytest.approx(expected, rel=1e-12)
        assert np.isnan(regression_slope(p, np.ones(50)))

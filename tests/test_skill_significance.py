"""Significance: effective samples, correlation, sign and half-width tests, p-values."""

from __future__ import annotations

import warnings
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from _backends import EAGER_KINDS, assert_backends_agree, assert_refuses_dataarrays
from pipekit_array.testing import (
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
)

from diagnostix import ValidationError
from diagnostix.skill import (
    adjust_pvalues,
    correlation,
    correlation_test,
    effective_sample_size,
    halfwidth_test,
    sign_test,
)


def xskillscore() -> tuple[ModuleType, ModuleType]:
    """xskillscore and xarray, or a skip where they are missing."""
    with warnings.catch_warnings():
        # properscoring has an invalid escape sequence in a docstring
        warnings.simplefilter("ignore", SyntaxWarning)
        xs = pytest.importorskip("xskillscore")
    return xs, pytest.importorskip("xarray")


def ar1(seed: int, rho: float, *shape: int) -> np.ndarray:
    """An AR(1) along the last axis, started from its stationary law."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(shape)
    x = np.empty(shape)
    x[..., 0] = shocks[..., 0]
    scale = np.sqrt(1.0 - rho**2)
    for t in range(1, shape[-1]):
        x[..., t] = rho * x[..., t - 1] + scale * shocks[..., t]
    return x


class TestEffectiveSampleSize:
    def test_formula(self) -> None:
        x, y = ar1(0, 0.5, 2, 3, 50)
        rho_x = np.asarray([np.corrcoef(one[:-1], one[1:])[0, 1] for one in x])
        rho_y = np.asarray([np.corrcoef(one[:-1], one[1:])[0, 1] for one in y])
        expected = 50 * (1 - rho_x) / (1 + rho_x)
        assert_matches_oracle(effective_sample_size(x), expected, rtol=1e-12)
        both = 50 * (1 - rho_x * rho_y) / (1 + rho_x * rho_y)
        assert_matches_oracle(effective_sample_size(x, y), both, rtol=1e-12)
        moved = effective_sample_size(x.T, y.T, axis=0)
        assert_matches_oracle(moved, both, rtol=1e-12)

    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        x, y = ar1(1, 0.6, 2, 4, 80)
        expected = xs.effective_sample_size(
            xr.DataArray(x, dims=("y", "time")),
            xr.DataArray(y, dims=("y", "time")),
            dim="time",
        )
        # xskillscore rounds down and clips to [0, n]
        out = np.clip(np.floor(effective_sample_size(x, y)), 0, 80)
        assert_matches_oracle(out, expected.values, rtol=0.0)

    def test_white_noise_and_an_ar1(self) -> None:
        # ρ̂₁ of n samples has a standard error of about n^-½
        n = 20_000
        white = effective_sample_size(np.random.default_rng(2).standard_normal(n))
        assert abs(white / n - 1.0) < 2.0 * 4.0 / np.sqrt(n)
        red = effective_sample_size(ar1(3, 0.9, n))
        # n (1 − 0.9) / (1 + 0.9) = n/19, and ρ̂ within 4 standard errors
        low, high = (n * (1 - r) / (1 + r) for r in (0.9 + 0.02, 0.9 - 0.02))
        assert low < red < high

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        x, y = ar1(4, 0.3, 2, 2, 20)
        assert_backends_agree(effective_sample_size, x, y)
        assert_traces(effective_sample_size, x[None], y[None])
        assert_refuses_dataarrays(effective_sample_size, x, y)
        assert_grad_matches_fd(lambda x: effective_sample_size(x, y), x)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="at least 3 samples"):
            effective_sample_size([1.0, 2.0])
        with pytest.raises(ValidationError, match="no axis 1"):
            effective_sample_size([1.0, 2.0, 3.0], axis=1)


class TestCorrelationTest:
    @pytest.mark.validation
    @pytest.mark.parametrize("rank", [False, True])
    def test_xskillscore(self, rank: bool) -> None:
        xs, xr = xskillscore()
        stats = pytest.importorskip("scipy.stats")
        x, y = ar1(10, 0.4, 2, 3, 40)
        y = x + 2.0 * y
        a = xr.DataArray(x, dims=("y", "time"))
        b = xr.DataArray(y, dims=("y", "time"))
        name = "spearman_r" if rank else "pearson_r"
        out = correlation_test(x, y, rank=rank)
        expected = getattr(xs, name)(a, b, dim="time")
        assert_matches_oracle(out.correlation, expected.values, rtol=1e-12)
        p = 2.0 * stats.t.sf(np.abs(out.statistic), out.degrees_of_freedom)
        expected = getattr(xs, f"{name}_p_value")(a, b, dim="time")
        assert_matches_oracle(p, expected.values, rtol=1e-9)

    @pytest.mark.validation
    def test_xskillscore_effective(self) -> None:
        xs, xr = xskillscore()
        stats = pytest.importorskip("scipy.stats")
        x, y = ar1(11, 0.7, 2, 3, 60)
        y = x + 2.0 * y
        out = correlation_test(x, y, effective=True)
        expected_n = effective_sample_size(x, y)
        assert_matches_oracle(out.degrees_of_freedom, expected_n - 2.0, rtol=1e-12)
        # xskillscore rounds the effective n down: t again with its ν
        dof = np.floor(expected_n) - 2.0
        r = out.correlation
        t = r * np.sqrt(dof / (1.0 - r**2))
        p = 2.0 * stats.t.sf(np.abs(t), dof)
        expected = xs.pearson_r_eff_p_value(
            xr.DataArray(x, dims=("y", "time")),
            xr.DataArray(y, dims=("y", "time")),
            dim="time",
        )
        assert_matches_oracle(p, expected.values, rtol=1e-9)

    def test_ties_share_their_rank(self) -> None:
        out = correlation_test([1.0, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 4.0], rank=True)
        # ranks (1.5, 1.5, 3, 4) and (1, 2.5, 2.5, 4)
        expected = correlation([1.5, 1.5, 3.0, 4.0], [1.0, 2.5, 2.5, 4.0])
        assert float(out.correlation) == pytest.approx(float(expected), rel=1e-12)

    def test_a_constant_series(self) -> None:
        out = correlation_test(np.ones(5), np.arange(5.0))
        assert np.isnan(out.correlation)
        assert np.isnan(out.statistic)

    def test_a_perfect_correlation(self) -> None:
        # some of these r round to 1 + 1 ulp
        x = np.random.default_rng(13).normal(size=(200, 12))
        out = correlation_test(x, 1.7 * x)
        assert np.all(out.correlation <= 1.0)
        assert np.all(out.statistic > 1e6)
        assert np.all(correlation_test(x, -1.7 * x).statistic < -1e6)
        assert correlation_test([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]).statistic == np.inf

    def test_too_few_effective_samples(self) -> None:
        trend = np.arange(20.0)
        out = correlation_test(trend, trend + np.cos(trend), effective=True)
        assert float(out.degrees_of_freedom) < 0.0
        assert float(out.correlation) > 0.9
        assert np.isnan(out.statistic)

    def test_the_statistic_has_a_gradient(self) -> None:
        x, y = np.random.default_rng(3).normal(size=(2, 8))
        assert_grad_matches_fd(lambda a: correlation_test(a, y).statistic, x)

    @pytest.mark.slow
    @pytest.mark.parametrize("effective", [False, True])
    @pytest.mark.parametrize("rank", [False, True])
    def test_backends_and_precision(self, effective: bool, rank: bool) -> None:
        def of(x: Any, y: Any) -> Any:
            out = correlation_test(x, y, effective=effective, rank=rank)
            return out.correlation, out.statistic, out.degrees_of_freedom

        x, y = ar1(12, 0.3, 2, 2, 15)
        assert_backends_agree(of, x, y, rtol32=5e-5)
        assert_traces(of, x[None], y[None])
        assert_refuses_dataarrays(of, x, y)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="at least 3 samples"):
            correlation_test([1.0, 2.0], [1.0, 2.0])


class TestSignTest:
    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        rng = np.random.default_rng(20)
        a, b = rng.standard_normal((2, 3, 50))
        a[1, 7] = np.nan
        dims = ("y", "time")
        different, walk, critical = xs.sign_test(
            xr.DataArray(np.abs(a), dims=dims),
            xr.DataArray(np.abs(b), dims=dims),
            time_dim="time",
        )
        out = sign_test(a, b)
        # xskillscore counts up where the first method is better
        assert_matches_oracle(out.walk, -walk.transpose(*dims).values, rtol=0.0)
        expected = critical.transpose(*dims).values
        assert_matches_oracle(out.critical, expected, rtol=1e-12)
        flagged = np.abs(out.walk) > out.critical
        assert_matches_oracle(flagged, different.transpose(*dims).values, rtol=0.0)

    def test_a_method_always_worse(self) -> None:
        out = sign_test(2.0 * np.ones(9), np.ones(9), axis=0)
        assert_matches_oracle(out.walk, np.arange(1.0, 10.0), rtol=0.0)
        assert out.walk[-1] > out.critical[-1]

    def test_axis(self) -> None:
        a, b = np.random.default_rng(21).standard_normal((2, 6, 2))
        out = sign_test(a, b, axis=0)
        assert_matches_oracle(out.walk, sign_test(a.T, b.T).walk.T, rtol=0.0)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(a: Any, b: Any) -> Any:
            out = sign_test(a, b)
            return out.walk, out.critical

        a, b = np.random.default_rng(22).standard_normal((2, 2, 9))
        assert_backends_agree(of, a, b)
        assert_traces(of, a[None], b[None])
        assert_refuses_dataarrays(of, a, b)


class TestHalfwidthTest:
    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        rng = np.random.default_rng(30)
        a, b = rng.standard_normal((2, 3, 60))
        b = 0.5 * a + b
        dims = ("y", "time")
        different, difference, halfwidth = xs.halfwidth_ci_test(
            xr.DataArray(np.abs(a), dims=dims),
            xr.DataArray(np.abs(b), dims=dims),
            time_dim="time",
        )
        out = halfwidth_test(a, b)
        # xskillscore's difference is the second less the first
        assert_matches_oracle(out.difference, -difference.values, rtol=1e-12)
        assert_matches_oracle(out.halfwidth, halfwidth.values, rtol=1e-9)
        flagged = np.abs(out.difference) > out.halfwidth
        assert_matches_oracle(flagged, different.values, rtol=0.0)

    def test_formula(self) -> None:
        rng = np.random.default_rng(31)
        a, b = rng.standard_normal((2, 40))
        la, lb = a**2, b**2
        out = halfwidth_test(a, b, power=2.0, z=2.5)
        r = np.corrcoef(la, lb)[0, 1]
        s = np.sqrt(0.5 * (la.var() + lb.var()))
        expected = 2.5 * np.sqrt(2.0 * (1.0 - r)) * s / np.sqrt(40)
        assert float(out.halfwidth) == pytest.approx(expected, rel=1e-12)
        assert float(out.difference) == pytest.approx(la.mean() - lb.mean(), rel=1e-12)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(a: Any, b: Any) -> Any:
            out = halfwidth_test(a, b)
            return out.difference, out.halfwidth

        rng = np.random.default_rng(32)
        a, b = 0.5 + rng.random((2, 2, 12))
        assert_backends_agree(of, a, b, rtol32=5e-5)
        assert_traces(of, a[None], b[None])
        assert_refuses_dataarrays(of, a, b)
        assert_grad_matches_fd(lambda a: of(a, b)[1], a)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="'power' must be positive"):
            halfwidth_test([1.0], [1.0], power=0.0)


class TestAdjustPvalues:
    @pytest.mark.validation
    @pytest.mark.parametrize("method", ["bonferroni", "holm", "fdr_bh"])
    def test_statsmodels(self, method: str) -> None:
        multitest = pytest.importorskip("statsmodels.stats.multitest")
        p = np.random.default_rng(40).random((3, 25)) ** 3
        p[1, 4] = p[1, 9]
        out = adjust_pvalues(p, method=method, axis=-1)
        for row in range(3):
            expected = multitest.multipletests(p[row], method=method)[1]
            assert_matches_oracle(out[row], expected, rtol=1e-12)
        pooled = multitest.multipletests(p.ravel(), method=method)[1]
        assert_matches_oracle(
            adjust_pvalues(p, method=method), pooled.reshape(3, 25), rtol=1e-12
        )
        moved = adjust_pvalues(p.T, method=method, axis=0)
        assert_matches_oracle(moved, out.T, rtol=1e-12)

    def test_by_hand(self) -> None:
        p = np.asarray([0.01, 0.04, 0.03, 0.2])
        holm = adjust_pvalues(p, method="holm")
        assert_matches_oracle(holm, [0.04, 0.09, 0.09, 0.2], rtol=1e-12)
        bh = adjust_pvalues(p, method="fdr_bh")
        assert_matches_oracle(bh, [0.04, 0.16 / 3, 0.16 / 3, 0.2], rtol=1e-12)
        nan = adjust_pvalues([0.1, np.nan], method="holm")
        assert np.isnan(nan).all()

    @pytest.mark.slow
    @pytest.mark.parametrize("method", ["bonferroni", "holm", "fdr_bh"])
    def test_backends_and_precision(self, method: str) -> None:
        def of(p: Any) -> Any:
            return adjust_pvalues(p, method=method, axis=-1)

        p = np.random.default_rng(41).random((2, 11)) ** 2
        # dask has no take_along_axis
        assert_backends_agree(of, p, kinds=EAGER_KINDS)
        assert_traces(of, p[None])
        assert_refuses_dataarrays(of, p)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="'method' must be"):
            adjust_pvalues([0.1], method="sidak")  # type: ignore[arg-type]

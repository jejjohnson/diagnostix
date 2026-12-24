"""Scores of a forecast given as a distribution, and the error function under them."""

from __future__ import annotations

import warnings
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from _backends import assert_backends_agree, assert_refuses_dataarrays, needs_jax
from pipekit_array.testing import (
    assert_finite_gradient,
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_mean,
    assert_traces,
)

from diagnostix import ValidationError
from diagnostix._src.special import erf
from diagnostix.skill import (
    coverage_gaussian,
    crps,
    crps_gaussian,
    crps_quadrature,
    pit_gaussian,
)


def xskillscore() -> tuple[ModuleType, ModuleType]:
    """xskillscore and xarray, or a skip where they are missing."""
    with warnings.catch_warnings():
        # properscoring has an invalid escape sequence in a docstring
        warnings.simplefilter("ignore", SyntaxWarning)
        xs = pytest.importorskip("xskillscore")
    return xs, pytest.importorskip("xarray")


class TestErf:
    def test_scipy(self) -> None:
        special = pytest.importorskip("scipy.special")
        x = np.concatenate([np.linspace(-30.0, 30.0, 20_001), [0.0, 2.0, -2.0]])
        assert_matches_oracle(erf(np, x), special.erf(x), rtol=0.0, atol=1e-15)
        x32 = x.astype(np.float32)
        out = erf(np, x32)
        assert out.dtype == np.float32
        expected = special.erf(x32.astype(np.float64))
        assert_matches_oracle(out, expected, rtol=0.0, atol=1e-6)

    def test_nan_and_infinities(self) -> None:
        out = erf(np, np.asarray([np.nan, np.inf, -np.inf]))
        assert_matches_oracle(out, [np.nan, 1.0, -1.0], rtol=0.0)

    @needs_jax
    def test_gradient(self) -> None:
        # d erf / dx = (2/√π) e^(−x²), on both sides of the split at 2
        jax = pytest.importorskip("jax")
        x = np.linspace(-4.0, 4.0, 33)
        jnp = jax.numpy
        grad = jax.vmap(jax.grad(lambda v: erf(jnp, v)))(jnp.asarray(x))
        expected = 2.0 / np.sqrt(np.pi) * np.exp(-(x**2))
        assert_matches_oracle(np.asarray(grad), expected, rtol=0.0, atol=1e-14)


class TestCrpsGaussian:
    def test_closed_form_at_the_mean(self) -> None:
        # CRPS(N(0, σ²), 0) = σ (√2 − 1)/√π
        sigma = np.asarray([0.5, 1.0, 3.0])
        expected = sigma * (np.sqrt(2.0) - 1.0) / np.sqrt(np.pi)
        assert_matches_oracle(crps_gaussian(0.0, sigma, 0.0), expected, rtol=1e-15)

    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        rng = np.random.default_rng(0)
        mu, y = rng.standard_normal((2, 200)) * 3.0
        sigma = 0.1 + 2.0 * rng.random(200)
        expected = xs.crps_gaussian(
            xr.DataArray(y, dims="case"),
            xr.DataArray(mu, dims="case"),
            xr.DataArray(sigma, dims="case"),
            dim=[],
        )
        out = crps_gaussian(mu, sigma, y)
        assert_matches_oracle(out, expected.values, rtol=1e-12, atol=1e-15)

    def test_an_ensemble_converges_to_it(self) -> None:
        rng = np.random.default_rng(1)
        y = rng.standard_normal(2_000)
        members = 0.5 + 1.5 * rng.standard_normal((40, 2_000))
        # the fair CRPS of members drawn from N(0.5, 1.5²) has the same mean
        assert_mean(crps(members, y) - crps_gaussian(0.5, 1.5, y), 0.0)

    def test_no_spread_and_a_negative_one(self) -> None:
        out = crps_gaussian([1.0, 1.0, 1.0], [0.0, -1.0, np.nan], [3.0, 3.0, 3.0])
        assert_matches_oracle(out, [2.0, np.nan, np.nan], rtol=0.0)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        rng = np.random.default_rng(2)
        mu, y = rng.standard_normal((2, 2, 8)) * 3.0
        sigma = 0.2 + rng.random((2, 8))
        assert_backends_agree(crps_gaussian, mu, sigma, y, labelled=True)
        assert_traces(crps_gaussian, mu[None], sigma[None], y[None])
        for which in range(3):

            def of(v: Any, which: int = which) -> Any:
                args = [mu, sigma, y]
                args[which] = v
                return crps_gaussian(*args)

            assert_grad_matches_fd(of, [mu, sigma, y][which])

    @needs_jax
    def test_gradient_at_no_spread(self) -> None:
        assert_finite_gradient(lambda s: crps_gaussian(0.0, s, 1.0), np.zeros(3))


class TestPitGaussian:
    def test_scipy(self) -> None:
        special = pytest.importorskip("scipy.special")
        rng = np.random.default_rng(3)
        mu, y = rng.standard_normal((2, 200)) * 3.0
        sigma = 0.1 + 2.0 * rng.random(200)
        out = pit_gaussian(mu, sigma, y)
        assert_matches_oracle(out, special.ndtr((y - mu) / sigma), rtol=0.0, atol=1e-15)

    def test_uniform_for_an_honest_forecast(self) -> None:
        stats = pytest.importorskip("scipy.stats")
        rng = np.random.default_rng(4)
        mu = rng.standard_normal(5_000)
        sigma = 0.1 + rng.random(5_000)
        y = mu + sigma * rng.standard_normal(5_000)
        # a p-value floor: a right function fails one seed in a thousand
        assert stats.kstest(pit_gaussian(mu, sigma, y), "uniform").pvalue > 1e-3
        assert stats.kstest(pit_gaussian(mu, 0.5 * sigma, y), "uniform").pvalue < 1e-9

    def test_no_spread_a_negative_one_and_nan(self) -> None:
        mu = [1.0, 1.0, 1.0, 1.0, 1.0, np.nan]
        sigma = [0.0, 0.0, 0.0, -1.0, np.nan, 0.0]
        out = pit_gaussian(mu, sigma, [0.0, 1.0, 2.0, 1.0, 1.0, 1.0])
        assert_matches_oracle(out, [0.0, 0.5, 1.0, np.nan, np.nan, np.nan], rtol=0.0)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        rng = np.random.default_rng(5)
        mu, y = rng.standard_normal((2, 2, 8))
        sigma = 0.5 + rng.random((2, 8))
        # p is rounded as 1 is, however small it is
        assert_backends_agree(pit_gaussian, mu, sigma, y, labelled=True, atol32=1e-6)
        assert_traces(pit_gaussian, mu[None], sigma[None], y[None])
        assert_grad_matches_fd(lambda v: pit_gaussian(v, sigma, y), mu)
        assert_grad_matches_fd(lambda v: pit_gaussian(mu, v, y), sigma)

    @needs_jax
    def test_gradient_at_no_spread_and_in_the_tails(self) -> None:
        assert_finite_gradient(lambda s: pit_gaussian(0.0, s, 1.0), np.zeros(3))
        far = np.asarray([-60.0, 60.0])
        assert_finite_gradient(lambda v: pit_gaussian(0.0, 1.0, v), far)


class TestCoverageGaussian:
    @pytest.mark.parametrize("level", [0.5, 0.9, 0.99])
    def test_an_honest_forecast_and_one_with_half_the_spread(
        self, level: float
    ) -> None:
        stats = pytest.importorskip("scipy.stats")
        rng = np.random.default_rng(6)
        n = 20_000
        mu = rng.standard_normal(n)
        sigma = 0.1 + rng.random(n)
        y = mu + sigma * rng.standard_normal(n)
        z = stats.norm.ppf(0.5 * (1.0 + level))
        # with σ/2 the interval is ±z σ/2, 0.589 at a level of 0.9
        for factor in (1.0, 0.5):
            expected = 2.0 * stats.norm.cdf(factor * z) - 1.0
            out = float(coverage_gaussian(mu, factor * sigma, y, level=level))
            # four standard errors of a binomial share
            error = np.sqrt(expected * (1.0 - expected) / n)
            assert abs(out - expected) < 4.0 * error
            hand = np.mean(np.abs(y - mu) <= z * factor * sigma)
            assert out == pytest.approx(hand, abs=1e-15)

    def test_no_spread(self) -> None:
        out = coverage_gaussian(1.0, 0.0, [1.0, 1.0, 2.0, 0.0])
        assert float(out) == 0.5

    def test_weights_valid_and_axis(self) -> None:
        y = np.asarray([[0.0, 5.0, np.nan], [5.0, 0.0, 0.0]])
        w = np.asarray([3.0, 1.0, 2.0])
        valid = np.isfinite(y)
        out = coverage_gaussian(0.0, 1.0, y, weights=w, valid=valid, axis=-1)
        assert_matches_oracle(out, [3.0 / 4.0, 3.0 / 6.0], rtol=1e-15)
        out = coverage_gaussian(0.0, 1.0, y, axis=-1)
        assert_matches_oracle(out, [np.nan, 2.0 / 3.0], rtol=1e-15)

    def test_backends(self) -> None:
        rng = np.random.default_rng(7)
        mu, y = rng.standard_normal((2, 3, 8))
        sigma = 0.5 + rng.random((3, 8))
        w = rng.random(8)

        def of(mu: Any, sigma: Any, y: Any, w: Any) -> Any:
            return coverage_gaussian(mu, sigma, y, level=0.6, weights=w, axis=-1)

        assert_backends_agree(of, mu, sigma, y, w)
        assert_refuses_dataarrays(of, mu, sigma, y, w)
        assert_traces(of, mu[None], sigma[None], y[None], w[None])

    @needs_jax
    def test_gradient_with_an_invalid_case(self) -> None:
        y = np.asarray([0.0, np.nan, 2.0])
        valid = np.isfinite(y)
        assert_finite_gradient(
            lambda mu: coverage_gaussian(mu, 1.0, y, valid=valid), np.zeros(3)
        )

    @pytest.mark.parametrize("level", [0.0, 1.1, np.nan])
    def test_bad_level(self, level: float) -> None:
        with pytest.raises(ValidationError, match="level"):
            coverage_gaussian(0.0, 1.0, 0.0, level=level)


class TestCrpsQuadrature:
    NODES = np.linspace(-10.0, 10.0, 4001)

    def gaussian_cdf(self, mu: Any, sigma: Any) -> np.ndarray:
        special = pytest.importorskip("scipy.special")
        z = (self.NODES - np.asarray(mu)[..., None]) / np.asarray(sigma)[..., None]
        return special.ndtr(z)

    def test_a_gaussian(self) -> None:
        rng = np.random.default_rng(10)
        mu, y = rng.standard_normal((2, 20))
        sigma = 0.5 + rng.random(20)
        out = crps_quadrature(self.gaussian_cdf(mu, sigma), self.NODES, y)
        # the trapezoid rule on a step of 0.005: an error of h²/12 ∫ |g''|
        assert_matches_oracle(out, crps_gaussian(mu, sigma, y), rtol=0.0, atol=1e-5)

    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        stats = pytest.importorskip("scipy.stats")
        y = np.asarray([-0.3, 0.2, 1.7])
        expected = xs.crps_quadrature(
            xr.DataArray(y, dims="case"),
            stats.norm(0.4, 0.8),
            xmin=-10.0,
            xmax=10.0,
            dim=[],
        )
        out = crps_quadrature(self.gaussian_cdf(0.4, 0.8), self.NODES, y)
        assert_matches_oracle(out, expected.values, rtol=0.0, atol=1e-5)

    def test_an_axis_and_nodes_of_each_case(self) -> None:
        x = np.stack([np.linspace(-1.0, 1.0, 5), np.linspace(0.0, 4.0, 5)])
        f = np.clip(x / 2.0 + 0.5, 0.0, 1.0)
        out = crps_quadrature(f.T, x.T, [0.0, 1.0], axis=0)
        one = [crps_quadrature(f[k], x[k], v) for k, v in enumerate([0.0, 1.0])]
        assert_matches_oracle(out, np.asarray(one), rtol=1e-15)

    def test_outside_the_grid(self) -> None:
        f = np.asarray([0.0, 0.5, 1.0])
        x = np.asarray([-1.0, 0.0, 1.0])
        below = crps_quadrature(f, x, -4.0)
        # ∫ (1 − F)² over the grid, ¾, and 3 more down to −4
        assert float(below) == pytest.approx(3.75, rel=1e-15)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(f: Any, x: Any, y: Any) -> Any:
            return crps_quadrature(f, x, y)

        rng = np.random.default_rng(11)
        f = np.sort(rng.random((2, 13)), axis=-1)
        x = np.broadcast_to(np.linspace(-3.0, 3.0, 13), (2, 13)).copy()
        y = rng.standard_normal(2)
        assert_backends_agree(of, f, x, y)
        assert_traces(of, f[None], x[None], y[None])
        assert_refuses_dataarrays(of, f, x, y)
        assert_grad_matches_fd(lambda f: of(f, x, y), f)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="no axis 1"):
            crps_quadrature([0.0, 1.0], [0.0, 1.0], 0.0, axis=1)
        with pytest.raises(ValidationError, match="'nodes' must hold"):
            crps_quadrature([0.0, 1.0], [0.0, 1.0, 2.0], 0.0)
        with pytest.raises(ValidationError, match="'nodes' must be 1-D"):
            crps_quadrature(np.ones((2, 3)), np.ones((3, 2)), 0.0)

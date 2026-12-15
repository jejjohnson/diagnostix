"""Scores of events: contingency tables, categorical and probability scores."""

from __future__ import annotations

import warnings
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from _backends import assert_backends_agree, assert_refuses_dataarrays
from pipekit_array.testing import assert_matches_oracle, assert_mean, assert_traces

from diagnostix import ValidationError
from diagnostix.skill import (
    ContingencyTable,
    accuracy,
    brier_score,
    contingency_table,
    critical_success_index,
    crps,
    discrimination,
    equitable_threat_score,
    false_alarm_ratio,
    frequency_bias,
    gerrity_score,
    heidke_skill_score,
    multicategory_table,
    odds_ratio,
    odds_ratio_skill_score,
    peirce_skill_score,
    probability_of_detection,
    probability_of_false_detection,
    ranked_probability_score,
    reliability,
    roc,
    success_ratio,
    threshold_brier_score,
)


def xskillscore() -> tuple[ModuleType, ModuleType]:
    """xskillscore and xarray, or a skip where they are missing."""
    with warnings.catch_warnings():
        # properscoring has an invalid escape sequence in a docstring
        warnings.simplefilter("ignore", SyntaxWarning)
        xs = pytest.importorskip("xskillscore")
    return xs, pytest.importorskip("xarray")


def events(seed: int, *shape: int) -> tuple[np.ndarray, np.ndarray]:
    """A skilful forecast event and the observed one."""
    rng = np.random.default_rng(seed)
    observed = rng.random(shape) < 0.4
    flipped = rng.random(shape) < 0.3
    return observed ^ flipped, observed


#: The 2×2 scores, by the name of xskillscore's method.
DICHOTOMOUS = {
    "hit_rate": probability_of_detection,
    "false_alarm_ratio": false_alarm_ratio,
    "false_alarm_rate": probability_of_false_detection,
    "success_ratio": success_ratio,
    "threat_score": critical_success_index,
    "equit_threat_score": equitable_threat_score,
    "bias_score": frequency_bias,
    "odds_ratio": odds_ratio,
    "odds_ratio_skill_score": odds_ratio_skill_score,
    "heidke_score": heidke_skill_score,
    "peirce_score": peirce_skill_score,
    "gerrity_score": gerrity_score,
    "accuracy": accuracy,
}


def by_hand(a: float, b: float, c: float, d: float) -> dict[str, float]:
    """Every 2×2 score from its formula: hits, false alarms, misses, negatives."""
    n = a + b + c + d
    random_hits = (a + c) * (a + b) / n
    pss = a / (a + c) - b / (b + d)
    return {
        "hit_rate": a / (a + c),
        "false_alarm_ratio": b / (a + b),
        "false_alarm_rate": b / (b + d),
        "success_ratio": a / (a + b),
        "threat_score": a / (a + b + c),
        "equit_threat_score": (a - random_hits) / (a + b + c - random_hits),
        "bias_score": (a + b) / (a + c),
        "odds_ratio": a * d / (b * c),
        "odds_ratio_skill_score": (a * d - b * c) / (a * d + b * c),
        "heidke_score": 2 * (a * d - b * c) / ((a + c) * (c + d) + (a + b) * (b + d)),
        "peirce_score": pss,
        "gerrity_score": pss,
        "accuracy": (a + d) / n,
    }


class TestContingencyTable:
    def test_counts(self) -> None:
        f, o = events(0, 3, 40)
        table = contingency_table(f, o, axis=-1)
        assert_matches_oracle(table.hits, (f & o).sum(-1), rtol=0.0)
        assert_matches_oracle(table.misses, (~f & o).sum(-1), rtol=0.0)
        assert_matches_oracle(table.false_alarms, (f & ~o).sum(-1), rtol=0.0)
        assert_matches_oracle(table.correct_negatives, (~f & ~o).sum(-1), rtol=0.0)
        # 0 and 1 count as booleans
        again = contingency_table(f.astype(float), o.astype(int), axis=-1)
        assert_matches_oracle(again.hits, table.hits, rtol=0.0)

    def test_weights_and_gaps(self) -> None:
        f, o = events(1, 30)
        w = np.random.default_rng(2).random(30)
        valid = np.arange(30) % 4 != 0
        out = contingency_table(f, o, weights=w, valid=valid)
        bare = contingency_table(f[valid], o[valid], weights=w[valid])
        spoiled = np.where(valid, f, np.nan)
        again = contingency_table(spoiled, o, weights=w, valid=valid)
        for name in ("hits", "misses", "false_alarms", "correct_negatives"):
            expected = getattr(bare, name)
            assert_matches_oracle(getattr(out, name), expected, rtol=1e-12)
            assert_matches_oracle(getattr(again, name), expected, rtol=1e-12)
        assert np.isnan(contingency_table(spoiled, o).hits)

    @pytest.mark.parametrize("name", DICHOTOMOUS)
    def test_scores_by_hand(self, name: str) -> None:
        table = ContingencyTable(
            hits=np.asarray(7.0),
            misses=np.asarray(3.0),
            false_alarms=np.asarray(2.0),
            correct_negatives=np.asarray(11.0),
        )
        expected = by_hand(7.0, 2.0, 3.0, 11.0)[name]
        assert float(DICHOTOMOUS[name](table)) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.validation
    @pytest.mark.parametrize("name", DICHOTOMOUS)
    def test_xskillscore(self, name: str) -> None:
        xs, xr = xskillscore()
        f, o = events(3, 4, 60)
        edges = np.asarray([-np.inf, 0.5, np.inf])
        expected = getattr(
            xs.Contingency(
                xr.DataArray(o.astype(float), dims=("y", "x")),
                xr.DataArray(f.astype(float), dims=("y", "x")),
                edges,
                edges,
                dim="x",
            ),
            name,
        )()
        out = DICHOTOMOUS[name](contingency_table(f, o, axis=-1))
        assert_matches_oracle(out, expected.values, rtol=1e-12)

    def test_perfect_and_random(self) -> None:
        o = events(4, 200)[1]
        perfect = contingency_table(o, o)
        for score in (
            probability_of_detection,
            success_ratio,
            critical_success_index,
            equitable_threat_score,
            frequency_bias,
            odds_ratio_skill_score,
            heidke_skill_score,
            peirce_skill_score,
            gerrity_score,
            accuracy,
        ):
            assert float(score(perfect)) == pytest.approx(1.0, rel=1e-12)
        assert float(false_alarm_ratio(perfect)) == 0.0
        assert float(probability_of_false_detection(perfect)) == 0.0
        # a forecast independent of the event, counted exactly
        random = ContingencyTable(*(np.asarray(v) for v in (6.0, 9.0, 4.0, 6.0)))
        for score in (equitable_threat_score, heidke_skill_score, peirce_skill_score):
            assert float(score(random)) == pytest.approx(0.0, abs=1e-15)
        assert float(odds_ratio(random)) == pytest.approx(1.0, rel=1e-15)

    def test_a_zero_denominator_is_nan(self) -> None:
        # nothing observed and nothing forecast
        table = contingency_table(np.zeros(5, bool), np.zeros(5, bool))
        for score in DICHOTOMOUS.values():
            out = score(table)
            if score in (false_alarm_ratio, accuracy):
                continue
            if score is probability_of_false_detection:
                assert float(out) == 0.0
                continue
            assert np.isnan(out), score.__name__

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(f: Any, o: Any, w: Any) -> Any:
            table = contingency_table(f, o, weights=w, axis=-1)
            return tuple(score(table) for score in DICHOTOMOUS.values())

        f, o = (a.astype(float) for a in events(5, 2, 30))
        w = 0.5 + np.random.default_rng(6).random((2, 30))
        assert_backends_agree(of, f, o, w, rtol32=1e-5)
        assert_traces(of, f[None], o[None], w[None])
        assert_refuses_dataarrays(of, f, o, w)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="no axis 1"):
            contingency_table([True], [True], axis=1)
        with pytest.raises(ValueError, match="'valid' must be boolean"):
            contingency_table([True], [True], valid=[1])


class TestMulticategory:
    EDGES = np.asarray([0.0, 1.0, 2.0, 3.0, 4.0])

    def values(self, seed: int, *shape: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        observed = 4.0 * rng.random(shape)
        return np.clip(observed + rng.normal(0.0, 0.6, shape), 0.0, 4.0), observed

    def test_counts(self) -> None:
        f, o = self.values(10, 200)
        out = multicategory_table(f, o, edges=self.EDGES)
        expected = np.histogram2d(f, o, bins=[self.EDGES, self.EDGES])[0]
        assert_matches_oracle(out, expected, rtol=0.0)

    def test_axis_and_gaps(self) -> None:
        f, o = self.values(11, 3, 50)
        valid = np.arange(50) % 5 != 0
        out = multicategory_table(
            np.where(valid, f, np.nan), o, edges=self.EDGES, valid=valid, axis=-1
        )
        for row in range(3):
            one = multicategory_table(f[row, valid], o[row, valid], edges=self.EDGES)
            assert_matches_oracle(out[row], one, rtol=0.0)
        # a NaN in a valid case
        assert np.isnan(
            multicategory_table([np.nan, 1.0], [1.0, 1.0], edges=[0, 2])
        ).all()

    def test_two_categories_are_the_contingency_table(self) -> None:
        f, o = events(12, 80)
        n = multicategory_table(f, o, edges=[0.0, 0.5, 1.0])
        table = contingency_table(f, o)
        for score in (accuracy, heidke_skill_score, peirce_skill_score, gerrity_score):
            assert float(score(n)) == pytest.approx(float(score(table)), rel=1e-12)

    @pytest.mark.validation
    @pytest.mark.parametrize(
        "name", ["accuracy", "heidke_score", "peirce_score", "gerrity_score"]
    )
    def test_xskillscore(self, name: str) -> None:
        xs, xr = xskillscore()
        f, o = self.values(13, 3, 100)
        expected = getattr(
            xs.Contingency(
                xr.DataArray(o, dims=("y", "x")),
                xr.DataArray(f, dims=("y", "x")),
                self.EDGES,
                self.EDGES,
                dim="x",
            ),
            name,
        )()
        n = multicategory_table(f, o, edges=self.EDGES, axis=-1)
        assert_matches_oracle(DICHOTOMOUS[name](n), expected.values, rtol=1e-12)

    def test_perfect_and_random(self) -> None:
        o = self.values(14, 100)[1]
        n = multicategory_table(o, o, edges=self.EDGES)
        for score in (accuracy, heidke_skill_score, peirce_skill_score, gerrity_score):
            assert float(score(n)) == pytest.approx(1.0, rel=1e-12)
        # the outer product of the shares: no better than chance
        independent = np.outer([1.0, 2.0, 3.0], [2.0, 1.0, 1.0])
        for score in (heidke_skill_score, peirce_skill_score, gerrity_score):
            assert float(score(independent)) == pytest.approx(0.0, abs=1e-14)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(f: Any, o: Any) -> Any:
            n = multicategory_table(f, o, edges=self.EDGES, axis=-1)
            scores = (accuracy, heidke_skill_score, peirce_skill_score, gerrity_score)
            return (n, *(score(n) for score in scores))

        f, o = self.values(15, 2, 40)
        assert_backends_agree(of, f, o, rtol32=1e-5)
        assert_traces(of, f[None], o[None])
        assert_refuses_dataarrays(of, f, o)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="'edges' must be"):
            multicategory_table([1.0], [1.0], edges=[1.0, 0.0])
        for table in (np.ones(3), np.ones((2, 3)), np.ones((1, 1))):
            with pytest.raises(ValidationError, match="'table' must be"):
                accuracy(table)


class TestBrierScore:
    def test_formula_and_xskillscore(self) -> None:
        rng = np.random.default_rng(20)
        p, o = rng.random(30), rng.random(30) < 0.5
        assert_matches_oracle(brier_score(p, o), (p - o) ** 2, rtol=1e-15)

    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        rng = np.random.default_rng(21)
        p, o = rng.random(30), rng.random(30) < 0.5
        expected = xs.brier_score(xr.DataArray(o), xr.DataArray(p), dim=[])
        assert_matches_oracle(brier_score(p, o), expected.values, rtol=1e-12)

    def test_backends_and_precision(self) -> None:
        rng = np.random.default_rng(22)
        p, o = rng.random(8), (rng.random(8) < 0.5).astype(float)
        assert_backends_agree(brier_score, p, o, labelled=True)


class TestThresholdBrierScore:
    THRESHOLDS = np.asarray([-1.0, 0.0, 0.5, 1.5])

    def test_formula(self) -> None:
        rng = np.random.default_rng(30)
        x, y = rng.standard_normal((2, 5, 7))
        out = threshold_brier_score(x, y[0], self.THRESHOLDS)
        for k, t in enumerate(self.THRESHOLDS):
            expected = ((x > t).mean(0) - (y[0] > t)) ** 2
            assert_matches_oracle(out[:, k], expected, rtol=1e-15)

    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        rng = np.random.default_rng(31)
        x, y = rng.standard_normal((9, 40)), rng.standard_normal(40)
        expected = xs.threshold_brier_score(
            xr.DataArray(y, dims="case"),
            xr.DataArray(x.T, dims=("case", "member")),
            list(self.THRESHOLDS),
            dim=[],
        )
        out = threshold_brier_score(x, y, self.THRESHOLDS)
        assert_matches_oracle(out, expected.values, rtol=1e-12)

    def test_its_integral_is_the_crps(self) -> None:
        rng = np.random.default_rng(32)
        x, y = rng.standard_normal((4, 6)), rng.standard_normal(6)
        t = np.linspace(-8.0, 8.0, 160_001)
        out = threshold_brier_score(x, y, t)
        integral = out.sum(-1) * (t[1] - t[0])
        expected = crps(x, y, fair=False)
        assert_matches_oracle(integral, expected, rtol=0.0, atol=1e-3)

    def test_a_nan_is_in_its_case_only(self) -> None:
        x, y = np.ones((3, 4)), np.zeros(4)
        x[1, 2] = np.nan
        y[0] = np.nan
        out = threshold_brier_score(x, y, self.THRESHOLDS)
        assert_matches_oracle(np.isnan(out).all(-1), [True, False, True, False], rtol=0)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(x: Any, y: Any) -> Any:
            return threshold_brier_score(x, y, self.THRESHOLDS)

        rng = np.random.default_rng(33)
        x, y = rng.standard_normal((5, 2, 3)), rng.standard_normal((2, 3))
        assert_backends_agree(of, x, y)
        assert_traces(of, x[None], y[None])
        assert_refuses_dataarrays(of, x, y)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="'thresholds' must be 1-D"):
            threshold_brier_score(np.ones((2, 3)), np.ones(3), [[0.0]])
        with pytest.raises(ValidationError, match="no axis 2"):
            threshold_brier_score(np.ones((2, 3)), np.ones(3), [0.0], member_axis=2)


class TestRankedProbabilityScore:
    def test_formula(self) -> None:
        rng = np.random.default_rng(40)
        p = rng.dirichlet(np.ones(4), size=6)
        o = np.eye(4)[rng.integers(0, 4, 6)]
        expected = ((p.cumsum(-1) - o.cumsum(-1)) ** 2).sum(-1)
        assert_matches_oracle(ranked_probability_score(p, o), expected, rtol=1e-14)
        moved = ranked_probability_score(p.T, o.T, category_axis=0)
        assert_matches_oracle(moved, expected, rtol=1e-14)

    @pytest.mark.validation
    @pytest.mark.parametrize("fair", [False, True])
    def test_xskillscore(self, fair: bool) -> None:
        xs, xr = xskillscore()
        rng = np.random.default_rng(41)
        n_members, n_cases = 6, 30
        counts = rng.multinomial(n_members, [0.2, 0.5, 0.3], size=n_cases)
        p = counts / n_members
        o = np.eye(3)[rng.integers(0, 3, n_cases)]
        forecasts = xr.DataArray(p, dims=("case", "category"))
        expected = xs.rps(
            xr.DataArray(o, dims=("case", "category")),
            forecasts.assign_coords(member=n_members) if fair else forecasts,
            category_edges=None,
            input_distributions="p",
            dim=[],
            fair=fair,
        )
        out = ranked_probability_score(p, o, n_members=n_members if fair else None)
        assert_matches_oracle(out, expected.values, rtol=1e-12, atol=1e-15)

    def test_a_perfect_forecast(self) -> None:
        o = np.eye(5)[[0, 2, 4]]
        assert_matches_oracle(ranked_probability_score(o, o), np.zeros(3), rtol=0.0)

    def test_the_fair_score_does_not_depend_on_the_members(self) -> None:
        # members drawn from the categories' own probabilities
        rng = np.random.default_rng(42)
        truth = np.asarray([0.3, 0.4, 0.3])
        o = np.eye(3)[rng.choice(3, size=20_000, p=truth)]
        expected = ranked_probability_score(truth, o)
        for n_members in (2, 5):
            p = rng.multinomial(n_members, truth, size=20_000) / n_members
            fair = ranked_probability_score(p, o, n_members=n_members)
            assert_mean(fair - expected, 0.0)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(p: Any, o: Any) -> Any:
            return ranked_probability_score(p, o, n_members=5)

        rng = np.random.default_rng(43)
        p = rng.dirichlet(np.ones(4), size=(2, 3))
        o = np.eye(4)[rng.integers(0, 4, (2, 3))]
        assert_backends_agree(of, p, o)
        assert_traces(of, p[None], o[None])
        assert_refuses_dataarrays(of, p, o)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="at least 2 members"):
            ranked_probability_score([1.0], [1.0], n_members=1)
        with pytest.raises(ValidationError, match="no axis 1"):
            ranked_probability_score([1.0], [1.0], category_axis=1)


class TestRoc:
    THRESHOLDS = np.linspace(0.1, 1.0, 10)

    def forecast(self, seed: int, *shape: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        p = rng.random(shape)
        return p, rng.random(shape) < p

    def test_the_rates_are_those_of_the_contingency_tables(self) -> None:
        p, o = self.forecast(50, 3, 60)
        out = roc(p, o, thresholds=self.THRESHOLDS, axis=-1)
        for k, t in enumerate(self.THRESHOLDS):
            table = contingency_table(p >= t, o, axis=-1)
            pod, pofd = (
                probability_of_detection(table),
                probability_of_false_detection(table),
            )
            assert_matches_oracle(out.hit_rate[:, k], pod, rtol=1e-15)
            assert_matches_oracle(out.false_alarm_rate[:, k], pofd, rtol=1e-15)

    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        p, o = self.forecast(51, 3, 80)
        fpr, tpr, area = xs.roc(
            xr.DataArray(o.astype(float), dims=("y", "x")),
            xr.DataArray(p, dims=("y", "x")),
            self.THRESHOLDS,
            dim="x",
            drop_intermediate=False,
            return_results="all_as_tuple",
        )
        out = roc(p, o, thresholds=self.THRESHOLDS, axis=-1)
        order = ("y", "probability_bin")
        assert_matches_oracle(out.hit_rate, tpr.transpose(*order).values, rtol=1e-12)
        expected = fpr.transpose(*order).values
        assert_matches_oracle(out.false_alarm_rate, expected, rtol=1e-12)
        assert_matches_oracle(out.area, area.values, rtol=1e-12)

    def test_perfect_and_climatological(self) -> None:
        o = np.random.default_rng(52).random(400) < 0.3
        perfect = roc(o.astype(float), o, thresholds=self.THRESHOLDS)
        assert float(perfect.area) == 1.0
        climate = roc(np.full(400, 0.3), o, thresholds=self.THRESHOLDS)
        assert float(climate.area) == pytest.approx(0.5, rel=1e-12)

    def test_weights_and_gaps(self) -> None:
        p, o = self.forecast(53, 50)
        w = np.random.default_rng(54).random(50)
        valid = np.arange(50) % 3 != 0
        out = roc(
            np.where(valid, p, np.nan),
            o,
            thresholds=self.THRESHOLDS,
            weights=w,
            valid=valid,
        )
        bare = roc(p[valid], o[valid], thresholds=self.THRESHOLDS, weights=w[valid])
        assert_matches_oracle(out.hit_rate, bare.hit_rate, rtol=1e-12)
        assert_matches_oracle(out.area, bare.area, rtol=1e-12)
        assert np.isnan(roc([np.nan, 0.5], [True, False], thresholds=[0.2, 0.6]).area)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(p: Any, o: Any) -> Any:
            out = roc(p, o, thresholds=self.THRESHOLDS, axis=-1)
            return out.hit_rate, out.false_alarm_rate, out.area

        p, o = self.forecast(55, 2, 30)
        o = o.astype(float)
        assert_backends_agree(of, p, o, rtol32=1e-5)
        assert_traces(of, p[None], o[None])
        assert_refuses_dataarrays(of, p, o)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="'thresholds' must be"):
            roc([0.5], [True], thresholds=[0.5, 0.2])


class TestDiscrimination:
    EDGES = np.linspace(0.0, 1.0, 6)

    @pytest.mark.validation
    def test_xskillscore(self) -> None:
        xs, xr = xskillscore()
        rng = np.random.default_rng(60)
        p = rng.random(300)
        o = rng.random(300) < p
        expected = xs.discrimination(
            xr.DataArray(o, dims="case"),
            xr.DataArray(p, dims="case"),
            dim="case",
            probability_bin_edges=self.EDGES,
        )
        out = discrimination(p, o, edges=self.EDGES)
        assert_matches_oracle(out.event, expected.sel(event=True).values, rtol=1e-12)
        expected = expected.sel(event=False).values
        assert_matches_oracle(out.no_event, expected, rtol=1e-12)

    def test_histograms(self) -> None:
        rng = np.random.default_rng(61)
        p = rng.random(200)
        o = rng.random(200) < p
        out = discrimination(p, o, edges=self.EDGES)
        expected = np.histogram(p[o], self.EDGES)[0] / o.sum()
        assert_matches_oracle(out.event, expected, rtol=1e-12)
        expected = np.histogram(p[~o], self.EDGES)[0] / (~o).sum()
        assert_matches_oracle(out.no_event, expected, rtol=1e-12)
        # reliability counts the same cases by bin
        weight = reliability(p, o, edges=self.EDGES).weight
        counts = out.event * o.sum() + out.no_event * (~o).sum()
        assert_matches_oracle(counts, weight, rtol=1e-12)

    def test_weights_and_gaps(self) -> None:
        rng = np.random.default_rng(62)
        p, w = rng.random((2, 40))
        o = rng.random(40) < 0.5
        valid = rng.random(40) > 0.3
        out = discrimination(
            np.where(valid, p, np.nan), o, edges=self.EDGES, weights=w, valid=valid
        )
        bare = discrimination(p[valid], o[valid], edges=self.EDGES, weights=w[valid])
        assert_matches_oracle(out.event, bare.event, rtol=1e-12)
        assert_matches_oracle(out.no_event, bare.no_event, rtol=1e-12)
        out = discrimination([0.1, np.nan], [True, False], edges=self.EDGES)
        assert np.isnan(out.event).all()
        out = discrimination([0.1, 0.2], [True, True], edges=self.EDGES)
        assert np.isnan(out.no_event).all()

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(p: Any, o: Any, w: Any) -> Any:
            out = discrimination(p, o, edges=self.EDGES, weights=w)
            return out.event, out.no_event

        rng = np.random.default_rng(63)
        p, w = 0.05 + 0.9 * rng.random((2, 2, 12))
        o = (rng.random((2, 12)) < 0.5).astype(float)
        assert_backends_agree(of, p, o, w)
        assert_traces(of, p[None], o[None], w[None])
        assert_refuses_dataarrays(of, p, o, w)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="'edges' must be"):
            discrimination([0.5], [True], edges=[0.5])

"""PSD scores on any axes, wavelet and along-track, the RMSE summary and PV drift.

The constants in capitals are what xrops computes on the same seeded inputs, at
geotoolz 1572e15d (``psd_score``, ``wavelet_psd_score``,
``wavelet_resolved_scale_map``, ``along_track_psd_score``, ``rmse_skill_scores``
and ``pv_conservation_error``). xrops imports diagnostix, so it cannot be a test
dependency, and these were computed once and written here, full precision.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from _backends import (
    EAGER_KINDS,
    FUNCTAX_KINDS,
    assert_backends_agree,
    assert_refuses_dataarrays,
)
from pipekit_array.testing import (
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
)

from diagnostix import ValidationError
from diagnostix.skill import (
    PSDScore,
    WaveletPSDScore,
    nrmse_score,
    psd_score_2d,
    pv_drift,
    resolved_scale,
    rmse,
    rmse_skill,
    segmented_psd_score,
    wavelet_psd_score,
    wavelet_resolved_scale,
    wavenumber_frequency_psd_score,
)
from diagnostix.spectra import segment_signal, wavenumber_frequency_spectrum


# --- xrops at geotoolz 1572e15d ---------------------------------------------

PSD_2D = np.asarray(
    [
        0.8586777992323602,
        0.9412814022598338,
        0.8175863663805746,
        0.8774347969833991,
        0.8673746861320749,
        0.7531217772560791,
        0.6851140147492404,
        0.6918423241086425,
        0.6287985505416823,
    ]
)
PSD_2D_FREQ_TIME = np.asarray([0.0625, 0.125, 0.1875])
PSD_2D_FREQ_LON = np.asarray([0.25, 0.5, 0.75])
WAVELET_SCORE_SUM = np.asarray(
    [
        -20.724767656776788,
        -10.495578418532846,
        -0.34360446023051683,
        -0.1148041792030201,
        0.0748290906305531,
        5.407322289244493,
    ]
)
WAVELET_TRUSTED = np.asarray([324.0, 256.0, 196.0, 144.0, 100.0, 36.0])
WAVELET_RESOLVED_ROW = np.asarray(
    [
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        7.1576217766898,
        7.208692630557291,
        7.199102662367579,
        7.1419937192735965,
        7.04576869191641,
        6.918607831041258,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
    ]
)
WAVELET_RESOLVED_COLUMN = np.asarray(
    [
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        6.921345351872065,
        6.993852822123914,
        7.074696687468659,
        7.1419937192735965,
        7.172183232480823,
        7.154446546024389,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
    ]
)
ALONG_TRACK_BY_WINDOW = np.asarray(
    [
        -11.670735516903289,
        -63.513844676144714,
        -10.718639664414816,
        -110.69501478967584,
        -26.90295944812828,
        -75.94359440851109,
        -25.411907433463284,
        -26.939502738276833,
        -82.02261438988691,
        -32.59174224746673,
        -60.37138139377387,
        -1228.7915033437384,
        -715.7579487025854,
        -24.08135223464843,
        -77.37459651402982,
    ]
)
ALONG_TRACK_BY_FREQUENCY = np.asarray(
    [
        10.608809858305477,
        13.617819254187573,
        4.203038792261037,
        -1257.928641518424,
        -15.77422256161261,
        -15.512729713688923,
        -80.95671433925115,
        -30.159260855134907,
        -22.353239510973374,
        -31.729174387727525,
        -113.94780881921271,
        -24.302909918919056,
        -30.03735318129571,
        -43.477558299876456,
        -76.7538178864427,
        -82.19372511739714,
        -776.0898492964455,
    ]
)
ALONG_TRACK_LON = np.asarray(
    [
        10.518394648829432,
        11.053511705685617,
        11.588628762541806,
        12.123745819397994,
        12.658862876254181,
        13.193979933110368,
        13.729096989966555,
        14.264214046822746,
        15.869565217391303,
        16.40468227424749,
        16.93979933110368,
        17.47491638795987,
        18.010033444816056,
        18.545150501672243,
        19.08026755852843,
    ]
)
RMSE_T = np.asarray(
    [
        0.7460638002215492,
        0.7413685456704351,
        0.8116732994848384,
        0.6406052068069483,
        0.6803994435206355,
    ]
)
RMSE_XY_ROW = np.asarray(
    [
        0.4576509096160425,
        0.301998042433506,
        0.26111443667292095,
        0.4823119426743106,
        0.35445197335721224,
        0.2759847396852036,
    ]
)
RMSE_XY_SUM = 9.118331931078327
LEADERBOARD = 0.7293202604402307
STABILITY = 0.058874073624090605
PV_DRIFT = 0.049393716246116624


class TestPsdScore2D:
    def test_xrops(self) -> None:
        rng = np.random.default_rng(101)
        ref = rng.standard_normal((3, 8, 8))
        pred = ref + 0.5 * rng.standard_normal((3, 8, 8))
        # xrops: psd_dims=("time", "lon"), avg_dims=("lat",), steps 2 and 0.5
        out = psd_score_2d(pred, ref, (2.0, 0.5), average=0)
        ky, kx = out.wavenumber_y, out.wavenumber_x
        assert_matches_oracle(ky[ky > 0], PSD_2D_FREQ_TIME, rtol=1e-15)
        assert_matches_oracle(kx[kx > 0], PSD_2D_FREQ_LON, rtol=1e-15)
        quadrant = out.score[np.ix_(ky > 0, kx > 0)]
        assert_matches_oracle(quadrant.ravel(), PSD_2D, rtol=1e-12)

    def test_perfect_and_no_better_than_nothing(self) -> None:
        ref = np.random.default_rng(110).standard_normal((2, 8, 10))
        perfect = psd_score_2d(ref, ref, 1.0).score
        assert_matches_oracle(perfect, np.ones_like(perfect), rtol=0.0)
        # a prediction of 0 has the reference as its error
        zero = psd_score_2d(0.0 * ref, ref, 1.0).score
        assert_matches_oracle(zero, np.zeros_like(zero), rtol=0.0, atol=1e-12)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(p: Any, r: Any) -> Any:
            return psd_score_2d(p, r, (1.0, 2.0), average=0).score

        rng = np.random.default_rng(111)
        ref = rng.standard_normal((2, 6, 8))
        pred = ref + 0.3 * rng.standard_normal((2, 6, 8))
        # dask has no FFT of a chunked axis
        assert_backends_agree(of, pred, ref, rtol32=1e-4, kinds=EAGER_KINDS)
        assert_traces(of, pred[None], ref[None])
        assert_refuses_dataarrays(of, pred, ref)
        assert_grad_matches_fd(lambda p: of(p, ref), pred)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="'average' must not"):
            psd_score_2d(np.ones((2, 4, 4)), np.ones((2, 4, 4)), 1.0, average=1)


class TestWavenumberFrequencyPsdScore:
    def test_each_wave_scores_by_its_own_amplitude(self) -> None:
        t, y, x = np.mgrid[:12, :16, :16]
        eddies = np.cos(2.0 * np.pi * (2 * x / 16 - t / 12))
        waves = np.sin(2.0 * np.pi * (6 * y / 16 + 5 * t / 12))
        options = {"window": None, "detrend": None}
        # half the amplitude missing leaves a quarter of the power as error
        out = wavenumber_frequency_psd_score(
            eddies + 0.5 * waves, eddies + waves, (2.0, 5.0, 5.0), **options
        )
        assert out.score[1, 2] == pytest.approx(1.0, abs=1e-12)
        assert out.score[5, 6] == pytest.approx(0.75, abs=1e-12)
        assert out.frequency[5] == pytest.approx(5 / 24.0)
        assert out.wavenumber[6] == pytest.approx(6 / 80.0)

    def test_the_mean_over_members_is_taken_before_the_ratio(self) -> None:
        rng = np.random.default_rng(120)
        ref = rng.standard_normal((3, 6, 8, 8))
        pred = ref + 0.5 * rng.standard_normal((3, 6, 8, 8))
        out = wavenumber_frequency_psd_score(pred, ref, 1.0, average=0)
        error = wavenumber_frequency_spectrum(pred - ref, 1.0).power.mean(axis=0)
        truth = wavenumber_frequency_spectrum(ref, 1.0).power.mean(axis=0)
        assert_matches_oracle(out.score, 1.0 - error / truth, rtol=1e-14)
        # no better than nothing
        zero = wavenumber_frequency_psd_score(0.0 * ref, ref, 1.0).score
        assert_matches_oracle(zero, np.zeros_like(zero), rtol=0.0, atol=1e-12)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(p: Any, r: Any) -> Any:
            return wavenumber_frequency_psd_score(p, r, 1.0, average=0).score

        rng = np.random.default_rng(121)
        ref = rng.standard_normal((2, 4, 6, 6))
        pred = ref + 0.3 * rng.standard_normal((2, 4, 6, 6))
        assert_backends_agree(of, pred, ref, rtol32=1e-4, kinds=EAGER_KINDS)
        assert_traces(of, pred[None], ref[None])
        assert_refuses_dataarrays(of, pred, ref)
        assert_grad_matches_fd(lambda p: of(p, ref), pred)

    def test_errors(self) -> None:
        ones = np.ones((2, 4, 4, 4))
        with pytest.raises(ValidationError, match="'average' must not"):
            wavenumber_frequency_psd_score(ones, ones, 1.0, average=1)


class TestWaveletPsdScore:
    SCALES = np.asarray([2.5, 3.0, 4.0, 5.0, 6.0, 8.0])

    def fields(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(102)
        y, x = np.mgrid[:24, :24]
        wave = np.cos(2 * np.pi * x / 12.0)
        noise = rng.standard_normal((24, 24))
        ref = wave + np.sin(2 * np.pi * (x + y) / 6.0) + 0.3 * noise
        pred = wave + 0.3 * rng.standard_normal((24, 24))
        return pred, ref

    def xrops_cone(self) -> np.ndarray:
        """xrops' cone: farther from every edge than one wavelength."""
        index = np.arange(24.0)
        edge = np.minimum(index, 23.0 - index)
        distance = np.minimum(edge[:, None], edge[None, :])
        return distance[None] > self.SCALES[:, None, None]

    def test_xrops(self) -> None:
        pred, ref = self.fields()
        out = wavelet_psd_score(pred, ref, 1.0, self.SCALES, trusted=self.xrops_cone())
        trusted = np.isfinite(out.score).sum(axis=(1, 2))
        assert_matches_oracle(trusted, WAVELET_TRUSTED, rtol=0.0)
        row = np.nansum(out.score[:, 12, :], axis=-1)
        assert_matches_oracle(row, WAVELET_SCORE_SUM, rtol=1e-12)
        resolved = wavelet_resolved_scale(out)
        assert_matches_oracle(resolved[12], WAVELET_RESOLVED_ROW, rtol=1e-12)
        assert_matches_oracle(resolved[:, 12], WAVELET_RESOLVED_COLUMN, rtol=1e-12)

    def test_a_perfect_prediction_scores_1_where_trusted(self) -> None:
        _, ref = self.fields()
        out = wavelet_psd_score(ref, ref, 1.0, self.SCALES)
        inside = np.isfinite(out.score)
        assert inside.any()
        assert_matches_oracle(out.score[inside], np.ones(inside.sum()), rtol=0.0)
        # and has no crossing
        assert np.isnan(wavelet_resolved_scale(out)).all()

    def test_the_resolved_scale_is_that_of_the_spectrum(self) -> None:
        # one point, every scale trusted: resolved_scale of the same score
        k = 1.0 / self.SCALES
        s = np.asarray([0.1, 0.3, 0.45, 0.6, 0.9, 1.0])[:, None, None]
        out = wavelet_resolved_scale(WaveletPSDScore(k, s))
        ascending = np.concatenate([[0.0], k[::-1]])
        values = np.concatenate([[1.0], s[::-1, 0, 0]])
        expected = resolved_scale(PSDScore(ascending, values))
        assert float(out[0, 0]) == pytest.approx(float(expected), rel=1e-14)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(p: Any, r: Any) -> Any:
            out = wavelet_psd_score(p, r, 1.0, self.SCALES[:3])
            return out.score, wavelet_resolved_scale(out)

        pred, ref = (a[:16, :16] for a in self.fields())
        assert_backends_agree(
            of, pred, ref, rtol=1e-10, rtol32=1e-3, kinds=FUNCTAX_KINDS
        )
        assert_traces(of, pred[None], ref[None], rtol=1e-10)
        assert_refuses_dataarrays(of, pred, ref)

    def test_errors(self) -> None:
        pred, ref = self.fields()
        with pytest.raises(ValueError, match="'trusted' must be boolean"):
            wavelet_psd_score(pred, ref, 1.0, self.SCALES, trusted=np.ones(1))


class TestSegmentedPsdScore:
    def test_xrops_window_by_window(self) -> None:
        rng = np.random.default_rng(103)
        t = np.arange(300)
        ref = np.cos(2 * np.pi * t / 40.0) + 0.5 * rng.standard_normal(300)
        pred = np.cos(2 * np.pi * t / 40.0) + 0.5 * rng.standard_normal(300)
        ref[150] = np.nan
        # xrops cuts the windows, keeps the whole ones, and scores each alone
        starts = segment_signal(t.astype(float), npt=32, overlap=0.5)[:, 0]
        rows = starts.astype(int)[:, None] + np.arange(32)
        whole = np.isfinite(ref[rows]).all(axis=1)
        rows = rows[whole]
        out = segmented_psd_score(pred[rows], ref[rows], fs=1.0 / 7.0, npt=32)
        assert_matches_oracle(out.wavenumber, np.fft.rfftfreq(32, 7.0), rtol=1e-15)
        by_window = out.score.sum(axis=1)
        assert_matches_oracle(by_window, ALONG_TRACK_BY_WINDOW, rtol=1e-12)
        by_frequency = out.score.sum(axis=0)
        assert_matches_oracle(by_frequency, ALONG_TRACK_BY_FREQUENCY, rtol=1e-12)
        assert len(rows) == len(ALONG_TRACK_LON)

    def test_a_gap_in_either_series_drops_its_window_from_both(self) -> None:
        rng = np.random.default_rng(120)
        ref = rng.standard_normal(64)
        pred = ref + 0.3 * rng.standard_normal(64)
        broken = pred.copy()
        broken[5] = np.nan
        out = segmented_psd_score(broken, ref, fs=1.0, npt=16, overlap=0.0)
        tail = segmented_psd_score(pred[16:], ref[16:], fs=1.0, npt=16, overlap=0.0)
        assert_matches_oracle(out.score, tail.score, rtol=1e-12)

    def test_perfect_and_its_resolved_scale(self) -> None:
        ref = np.random.default_rng(121).standard_normal(128)
        out = segmented_psd_score(ref, ref, fs=2.0, npt=32)
        assert_matches_oracle(out.score, np.ones_like(out.score), rtol=0.0)
        assert np.isnan(resolved_scale(out))

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(p: Any, r: Any) -> Any:
            return segmented_psd_score(p, r, fs=1.0, npt=8).score

        rng = np.random.default_rng(122)
        ref = rng.standard_normal((2, 32))
        pred = ref + 0.3 * rng.standard_normal((2, 32))
        assert_backends_agree(of, pred, ref, rtol32=1e-4, kinds=EAGER_KINDS)
        assert_traces(of, pred[None], ref[None])
        assert_refuses_dataarrays(of, pred, ref)


class TestRmseSkill:
    def test_xrops(self) -> None:
        rng = np.random.default_rng(104)
        ref = 1.0 + rng.standard_normal((5, 4, 6))
        pred = ref + 0.4 * rng.standard_normal((5, 4, 6))
        out = rmse_skill(pred, ref, space_axes=(1, 2), time_axis=0)
        assert_matches_oracle(out.score_per_time, RMSE_T, rtol=1e-12)
        assert_matches_oracle(out.rmse_per_cell[0], RMSE_XY_ROW, rtol=1e-12)
        assert float(out.rmse_per_cell.sum()) == pytest.approx(RMSE_XY_SUM, rel=1e-12)
        assert float(out.score) == pytest.approx(LEADERBOARD, rel=1e-12)
        assert float(out.stability) == pytest.approx(STABILITY, rel=1e-12)

    def test_the_parts_are_the_point_scores(self) -> None:
        rng = np.random.default_rng(130)
        ref = rng.standard_normal((3, 7, 4, 5))  # (member, time, y, x)
        pred = ref + 0.5 * rng.standard_normal((3, 7, 4, 5))
        w = rng.random((4, 5))
        out = rmse_skill(pred, ref, time_axis=1, weights=w)
        per_time = nrmse_score(pred, ref, normalise="rms", weights=w, axis=(2, 3))
        assert_matches_oracle(out.score_per_time, per_time, rtol=1e-14)
        assert_matches_oracle(
            out.rmse_per_cell, rmse(pred, ref, weights=w, axis=1), rtol=1e-14
        )
        assert_matches_oracle(out.stability, per_time.std(axis=1), rtol=1e-12)

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(p: Any, r: Any) -> Any:
            out = rmse_skill(p, r, space_axes=-1, time_axis=0)
            return out.score_per_time, out.rmse_per_cell, out.score, out.stability

        rng = np.random.default_rng(131)
        ref = 1.0 + rng.random((4, 6))
        pred = ref + 0.2 * rng.random((4, 6))
        assert_backends_agree(of, pred, ref, rtol32=1e-4)
        assert_traces(of, pred[None], ref[None])
        assert_refuses_dataarrays(of, pred, ref)
        assert_grad_matches_fd(lambda p: of(p, ref)[3], pred)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="'time_axis' must not"):
            rmse_skill(np.ones((2, 3)), np.ones((2, 3)), space_axes=0, time_axis=0)
        with pytest.raises(ValidationError, match="no axis 2"):
            rmse_skill(np.ones((2, 3)), np.ones((2, 3)), space_axes=2)


class TestPvDrift:
    def test_xrops(self) -> None:
        rng = np.random.default_rng(105)
        pv = 1e-5 * (2.0 + 0.1 * rng.standard_normal((6, 20)))
        pv[2] = 0.0
        pv[4] *= -1.0
        assert float(pv_drift(pv)) == pytest.approx(PV_DRIFT, rel=1e-12)
        assert float(pv_drift(pv.T, trajectory_axis=1, time_axis=0)) == pytest.approx(
            PV_DRIFT, rel=1e-12
        )

    def test_conserved_pv_scores_0(self) -> None:
        pv = np.broadcast_to(np.asarray([1.0, -2.0, 3e-5])[:, None], (3, 9))
        assert float(pv_drift(pv)) == 0.0

    def test_nan(self) -> None:
        pv = np.ones((3, 4))
        pv[1, 2] = np.nan
        assert np.isnan(pv_drift(pv))
        assert np.isnan(pv_drift(np.zeros((3, 4))))

    @pytest.mark.slow
    def test_backends_and_precision(self) -> None:
        def of(pv: Any) -> Any:
            return pv_drift(pv, trajectory_axis=1)

        pv = 1.0 + np.random.default_rng(140).random((2, 3, 8))
        assert_backends_agree(of, pv)
        assert_traces(of, pv[None])
        assert_refuses_dataarrays(of, pv)
        assert_grad_matches_fd(of, pv)

    def test_errors(self) -> None:
        with pytest.raises(ValidationError, match="must differ"):
            pv_drift(np.ones((2, 3)), trajectory_axis=1, time_axis=-1)

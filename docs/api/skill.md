# Skill

How good a prediction is, as functions that can be losses.

## Pointwise scores

Each takes weights and a mask, and pools the axes it is told to, every one by default.

```python
import gridax
from diagnostix.skill import correlation, nrmse_score, rmse

# prediction, reference: (T, Ny, Nx)
area = gridax.area_weights(grid)
# one number per time
per_time = rmse(prediction, reference, weights=area, valid=ocean, axis=(-2, -1))
# one map
per_cell = correlation(prediction, reference, valid=ocean, axis=0)
# one number for everything
score = nrmse_score(prediction, reference, weights=area, valid=ocean)
```

- **The same cells in every moment.** `valid` says which cells of both fields count (True = use). A NaN in a valid cell gives NaN: a gap is said by the mask, not by the NaN.
- **Pooling.** The RMSE over space and time is not the mean over time of the RMSEs over space.
- **A perfect prediction** has a gradient of 0, also for `rmse`, whose square root has none there by itself.
- **A constant reference** has no correlation (NaN), and `r2_score` and `nrmse_score` of 1 for a perfect prediction and −∞ for any other.
- **Robust and relative scores.** `median_absolute_error` is the weighted median of |ŷ − y|, interpolated at half the weight, so with equal weights it is NumPy's median; it does not run on dask, which has no `take_along_axis`. `mape` and `smape` are fractions (times 100 for percent); `smape` is xskillscore's |ŷ − y| / (|ŷ| + |y|), in [0, 1].
- **`rmse_skill`** is the summary of the ocean data challenges: µ = 1 − RMSE/RMS over space and time, the stability σₜ of the per-time score (ddof 0), and the per-time score and RMSE map behind them.
- **`regression_slope`** is the least-squares slope of the prediction on the reference: 1 for the right amplitude, below 1 for a prediction that is too smooth. It is the correlation times the ratio of the standard deviations, NaN for a constant reference.

## Ensembles

Each score has the value it should have for a reliable ensemble of any size, one whose members and reference are draws of one distribution.

```python
from diagnostix.skill import coverage, crps, rank_histogram, spread_skill
from pipekit_array.arrays import weighted_mean

# ensemble: (E, T, Ny, Nx), reference: (T, Ny, Nx)
score = weighted_mean(crps(ensemble, reference), weights=area, valid=ocean)
ratio = spread_skill(ensemble, reference, weights=area, valid=ocean).ratio  # 1
share = coverage(ensemble, reference, level=0.9, weights=area, valid=ocean)  # 0.9
counts = rank_histogram(ensemble, reference, valid=ocean)  # flat
```

- **`crps` and `energy_score` are fair**: they divide the sum over pairs by E (E − 1), so on average a small ensemble scores as well as a large one. `fair=False` divides by E², and a reliable 5-member ensemble then scores 1.2 times worse than it is.
- **`spread_skill`** has the factor ((E + 1)/E)^½ for the error of a mean of E members.
- **`rank_histogram`** shares ties evenly over the tied slots, so rain, which is mostly 0, does not pile up in slot 0.
- **`coverage`** works on the same slots, not on interpolated quantiles, so its expected value is the level for any number of members. The interval between interpolated 5 % and 95 % quantiles of 5 members holds 62 % of the references.
- **`threshold_weighted_crps`** scores only what lies above a threshold t: it is the CRPS of max(x, t) against max(y, t), so an ensemble that is right in the bulk and wrong in the tail cannot hide behind the bulk. With t below every value it is the CRPS.
- **`energy_score`** is the CRPS of whole vectors or fields: it sees whether their elements vary together, which the mean of the CRPS does not.
- **`reliability`** bins probabilities against events: calibrated ones lie on the diagonal.
- **A distribution in place of members.** `crps_gaussian` is the CRPS of a Gaussian forecast (a GP's or an emulator's mean and standard deviation) in closed form, the limit of `crps` for many members without their sampling noise. `crps_quadrature` scores a CDF given on a grid of nodes by the trapezoid rule, with the observation added as a node.

Counts are piecewise constant, so the gradients of ranks and coverage are 0.

### Simulation-based calibration

Simulation-based calibration (Talts et al. 2018) ranks each true parameter, drawn from the prior, among the L posterior draws given data simulated from it, and asks whether the ranks are uniform. `calibration_ranks` counts the draws below the truth, and `rank_uniformity` is the Kolmogorov–Smirnov statistic of the positions u = (r + U)/(L + 1), which are exactly uniform when the ranks are. The simulation loop that produces the draws stays with its caller.

```python
import numpy as np
import scipy.stats
from diagnostix.skill import calibration_ranks, rank_uniformity

# draws: (L, n_sims, n_params), truth: (n_sims, n_params)
ranks = calibration_ranks(draws, truth)
jitter = np.random.default_rng(0).uniform(size=ranks.shape)
out = rank_uniformity(ranks, draws.shape[0], jitter)
p_value = scipy.stats.kstwo.sf(out.statistic, out.n_cases)  # one per parameter
```

A draw equal to the truth is not below it, while `rank_histogram` shares a tie over the slots around it; for continuous draws a tie has probability 0, and the histogram of the ranks is `rank_histogram`'s. The p-value is the caller's line, as for `diebold_mariano`: it equals `scipy.stats.kstest(u, "uniform").pvalue`.

## Events and categories

A forecast of whether something happens (rain above 1 mm, a plume, an eddy) is scored from the 2×2 contingency table of its events against the observed ones. `contingency_table` counts it, with the weights, the mask and the axes of the pointwise scores, and each score is a function of the table.

```python
from diagnostix.skill import (
    contingency_table,
    critical_success_index,
    equitable_threat_score,
    probability_of_detection,
)

# rain, observed_rain: (T, Ny, Nx); one table per time
table = contingency_table(rain > 1.0, observed_rain > 1.0, valid=land, axis=(-2, -1))
pod = probability_of_detection(table)
ets = equitable_threat_score(table)
```

- **The 2×2 scores** are `probability_of_detection`, `false_alarm_ratio`, `probability_of_false_detection`, `success_ratio`, `critical_success_index`, `equitable_threat_score`, `frequency_bias`, `odds_ratio` and `odds_ratio_skill_score`, with the long names (no `pod`, `far` or `csi`).
- **K categories.** `multicategory_table` counts the K×K table of a forecast and an observed value between category edges (forecast along the second-last axis, observed along the last). `accuracy`, `heidke_skill_score`, `peirce_skill_score` and `gerrity_score` take it, or a 2×2 table, for which they are the dichotomous scores.
- **0 / 0 is NaN**, not an error, so every score traces under the caller's `jit`. A forecast no better than chance has an ETS, HSS, PSS and Gerrity score of 0.

## Probabilities of events

A probability of an event (a GP's probability of exceedance, a classifier's output, the fraction of an ensemble) is scored against whether it happened.

```python
import numpy as np
from diagnostix.skill import brier_score, discrimination, roc, threshold_brier_score

# p: probability of rain, event: whether it rained, (T, Ny, Nx)
score = brier_score(p, event).mean()
curve = roc(p, event, thresholds=np.linspace(0.1, 1.0, 10), valid=land)
area = curve.area  # 1 perfect, 0.5 chance
apart = discrimination(p, event, edges=np.linspace(0.0, 1.0, 11))
# an ensemble (E, T, Ny, Nx): one Brier score per threshold
scores = threshold_brier_score(ensemble, observed, thresholds=[0.1, 1.0, 10.0])
```

- **`brier_score`** is (p − o)² of each case; it takes DataArrays.
- **`threshold_brier_score`** scores the share of members above each threshold. Its integral over the thresholds is the CRPS with E² (`crps(..., fair=False)`).
- **`ranked_probability_score`** is the Brier score of the cumulative probabilities of ordered categories. Given `n_members`, it is the fair score of Ferro (2014) for probabilities counted from that many members, as `crps` is fair.
- **`roc`** is built from `contingency_table`: the event is forecast where p ≥ t, its hit rate is `probability_of_detection` and its false alarm rate `probability_of_false_detection`.
- **`discrimination`** is the histogram of the probability given the event and given none; `reliability` bins the same cases the other way round.

## By scale

`psd_score` is 1 minus the power of the error over that of the reference: 1 where a scale is right, 0 where the error is as large as the signal. `resolved_scale` is the wavelength where it first falls to one half.

```python
from diagnostix.skill import band_rmse, psd_score, resolved_scale

# ssh maps: (T, Ny, Nx) on a 10 km grid; spectra averaged over time first
score = psd_score(maps, truth, 10e3, average=0)
wavelength = resolved_scale(score)  # m
# a section in (T, X): the spectrum along x
score = psd_score(section, truth_section, 10e3, isotropic=False, average=0)
# the error at scales above 200 km, from 200 to 50 km, and below
bands = [(0, 1 / 200e3), (1 / 200e3, 1 / 50e3), (1 / 50e3, np.inf)]
by_band = band_rmse(maps, truth, 10e3, bands)
```

The resolved wavelength is interpolated in log k, and is `NaN` where the score never falls to the level. The squares of `band_rmse` over bands that cover every wavenumber add up to the mean square error; it filters a periodic box with `functax.filter.band_pass` and tapers nothing.

The same ratio has three more spectra under it, so each PSD score of xrops is one call:

```python
from diagnostix.skill import (
    psd_score_2d,
    resolved_scale,
    segmented_psd_score,
    wavelet_psd_score,
    wavelet_resolved_scale,
)
from diagnostix.spectra import segment_signal

# a section (lat, time, lon): the wavenumber–frequency score, averaged over lat
plane = psd_score_2d(section, truth_section, (dt, dx), average=0)
# where in a map, and at which scale: a wavelet spectrum about each point
local = wavelet_psd_score(ssh, truth, 10e3, scales=[40e3, 80e3, 160e3, 320e3])
wavelength_map = wavelet_resolved_scale(local)  # m, NaN where no scale is trusted
# along a track with gaps: Welch spectra over the whole windows
track = segmented_psd_score(along, truth_along, fs=1 / 7.0, npt=128, gap_indices=gaps)
wavelength = resolved_scale(track)  # km
```

- **`psd_score_2d`** is the two-sided score of `power_spectrum_2d` over the last two axes. The space–time summary of the data challenges keeps the quadrant where both wavenumbers are positive; the contour where it crosses a level (`resolved_scale_2d` in xrops) needs a contour finder and stays with xrops.
- **`wavelet_psd_score`** is NaN where a point is not trusted at a scale: inside the spectrum's cone by default (`LocalSpectrum.inside_cone`), or the mask given as `trusted`. `wavelet_resolved_scale` crosses the score from the largest trusted scale down, and has no crossing where the largest is already below the level.
- **`segmented_psd_score`** leaves a window out of both spectra where either series has a gap. For the score of each window, as xrops keeps them to average by region, give the windows of `segment_signal` as rows.

The same ratio has three more spectra under it, so each PSD score of xrops is one call:

```python
from diagnostix.skill import (
    psd_score_2d,
    resolved_scale,
    segmented_psd_score,
    wavelet_psd_score,
    wavelet_resolved_scale,
)
from diagnostix.spectra import segment_signal

# a section (lat, time, lon): the wavenumber–frequency score, averaged over lat
plane = psd_score_2d(section, truth_section, (dt, dx), average=0)
# where in a map, and at which scale: a wavelet spectrum about each point
local = wavelet_psd_score(ssh, truth, 10e3, scales=[40e3, 80e3, 160e3, 320e3])
wavelength_map = wavelet_resolved_scale(local)  # m, NaN where no scale is trusted
# along a track with gaps: Welch spectra over the whole windows
track = segmented_psd_score(along, truth_along, fs=1 / 7.0, npt=128, gap_indices=gaps)
wavelength = resolved_scale(track)  # km
```

- **`psd_score_2d`** is the two-sided score of `power_spectrum_2d` over the last two axes. The space–time summary of the data challenges keeps the quadrant where both wavenumbers are positive; the contour where it crosses a level (`resolved_scale_2d` in xrops) needs a contour finder and stays with xrops.
- **`wavelet_psd_score`** is NaN where a point is not trusted at a scale: inside the spectrum's cone by default (`LocalSpectrum.inside_cone`), or the mask given as `trusted`. `wavelet_resolved_scale` crosses the score from the largest trusted scale down, and has no crossing where the largest is already below the level.
- **`segmented_psd_score`** leaves a window out of both spectra where either series has a gap. For the score of each window, as xrops keeps them to average by region, give the windows of `segment_signal` as rows.

## Structure

A field that is right but a little displaced, an eddy 20 km off, scores badly point by point. `gradient_difference` compares the gradients of two fields instead, so a constant offset cancels, and `phase_shift_error` finds the whole-cell shift that best aligns them.

```python
from diagnostix.skill import gradient_difference, phase_shift_error

# prediction, reference: (T, Ny, Nx); positions along y, a step of 0.25° along x
score = gradient_difference(prediction, reference, axes=(-2, -1), spacing=(lat, 0.25))
out = phase_shift_error(prediction, reference, axes=(-2, -1), periodic=True)
dy, dx = out.shift[..., 0], out.shift[..., 1]  # cells, one per time
```

Both are xrops' functions of the same names on arrays: the derivative is NumPy's `gradient` (centred, one-sided at the ends), on the given positions, and the shift maximises the circular cross-correlation by FFT. Where `periodic` is false the search still wraps, and the shift is reported in (−N/2, N/2]. A NaN gives NaN, where xrops skips it.

## Physical consistency

A low RMSE can hide a state that no ocean could be in.

```python
from diagnostix.skill import (
    density_inversion_fraction,
    geostrophic_imbalance,
    rms_divergence,
)

# 0 for a geostrophic flow, about 1 where the pressure has nothing to do with it
imbalance = geostrophic_imbalance(u, v, ssh, grid, f=f, mask=mask)
divergence = rms_divergence(u, v, grid, mask=mask)  # s⁻¹
# the share of each column's levels that is upside down
inversions = density_inversion_fraction(rho, -depth, axis=0, valid=wet)
```

`geostrophic_imbalance` and `rms_divergence` are means over the wet cells weighted by area, and their gradients are 0 at a balanced and at a non-divergent flow. They take a collocated grid, or the C-grid a model runs on: u at U, v at V and the height at T, ghost ring included. There the forces of the imbalance stay at U and V (`gridax.gradient` and the energy-conserving `gridax.coriolis`, so on a `gridax.CartesianCGrid2D` only), the divergence is taken from the faces to T, and each mean is over the wet points inside the ghost ring, weighted by the area around each. `qg_balance_residual` compares a potential vorticity with that of its own streamfunction, on the Cartesian C-grid of `gridax.qg_potential_vorticity`. A resting state has no imbalance (`NaN`).

`pv_drift` is the mean over trajectories of std(q)/mean(|q|) along each, 0 for conserved potential vorticity; it needs only the PV along the trajectories, not the run.

## Two methods

Whether one method's errors are smaller by more than chance, with the correlation of the errors of an h-step forecast counted:

```python
import scipy.stats
from diagnostix.skill import diebold_mariano

# errors: (method, T), of forecasts of 3 steps
out = diebold_mariano(errors[0], errors[1], horizon=3)
p_value = 2 * scipy.stats.t.sf(abs(out.statistic), out.degrees_of_freedom)
```

The statistic is positive where the first method is worse. SciPy is not a dependency, so the p-value is the caller's line.

The sign test and the half-width test ask the same question without a distribution of the errors (`sign_test`, DelSole and Tippett 2016) or with the correlation of the two methods' losses counted (`halfwidth_test`, Jolliffe 2007). Both count up where the first method is worse, as `diebold_mariano` does, and take the normal quantile `z` of the level (1.96 by default), so no SciPy is needed.

```python
from diagnostix.skill import halfwidth_test, sign_test

out = sign_test(errors[0], errors[1])  # along time
first_differs = abs(out.walk) > out.critical  # at each time
out = halfwidth_test(errors[0], errors[1])  # mean absolute errors
differs = abs(out.difference) > out.halfwidth
```

## Significance

A correlation of two autocorrelated series has fewer independent samples than time steps. `effective_sample_size` is n (1 − ρ)/(1 + ρ) from the lag-one autocorrelation (Bretherton et al. 1999), with ρ the product of the two series' for a correlation, and `correlation_test` gives Pearson's or Spearman's r with its t statistic and degrees of freedom, from n or from the effective n.

```python
import scipy.stats
from diagnostix.skill import adjust_pvalues, correlation_test

# a, b: (T, Ny, Nx); one test per cell
out = correlation_test(a, b, axis=0, effective=True)
p = 2 * scipy.stats.t.sf(abs(out.statistic), out.degrees_of_freedom)
# a map of tests is a family: control the false discovery rate over it
p_map = adjust_pvalues(p, method="fdr_bh")
significant = p_map <= 0.05
```

Every statistic returns its value and its degrees of freedom, and the p-value is the caller's `scipy.stats` line (jejjohnson/geostack#355). `adjust_pvalues` takes p-values in, with Bonferroni's, Holm's or Benjamini and Hochberg's adjustment over a family (the whole array, or one axis), as statsmodels' `multipletests` computes them. Unlike xskillscore, `effective_sample_size` is not rounded down or clipped.

## Three measurements, no truth

Triple collocation estimates the error variance of each of three collocated measurements of one quantity (a satellite product, a reanalysis and in-situ stations, say) without knowing the truth. Each is a line of the signal plus an error, and the errors are uncorrelated with the signal and with each other.

```python
from diagnostix.skill import triple_collocation

# satellite, reanalysis, buoy: (N, Ny, Nx), the N matchups on the first axis
out = triple_collocation(satellite, reanalysis, buoy, valid=matched)
sigma2_satellite, sigma2_reanalysis, sigma2_buoy = out.error_variance
```

Each error variance is in the square of its own measurement's unit; `sensitivity` says how much y and z change for a change of x by 1, and `snr` the share of each one's variance that is signal. Where two of the three do not covary there is no common signal, and every estimate is `NaN`. Sampling error can make an error variance negative, and it is returned as it is.

::: diagnostix.skill
    options:
      show_root_heading: false
      show_source: false

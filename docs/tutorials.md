---
title: More than one number
subtitle: "Scoring forecasts, maps and emulators, with diagnostix: 53 notebooks in nine parts"
short_title: More than one number
description: "The contents of the diagnostix tutorial series on evaluation: 53 notebooks in 22 chapters and nine parts, from a test set that is really unseen to a learned ocean emulator judged over a long rollout, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and its notebooks."
---

+++ {"part": "abstract"}

A model of the ocean can have a small error and still be wrong in every way that matters: it can blur the eddies, put them in the wrong place, break geostrophic balance, mix the water column the wrong way up, or miss the one heatwave someone needed to know about. This series is about scoring a forecast, a map or an emulator so that those failures show. It starts with a test set that is really unseen and a baseline worth beating, then scores a prediction point by point, scale by scale, as a probability, against the laws of physics, event by event and against the observations, asks whether a difference is real, and ends with benchmarks and two capstones. The plan follows sections 7 and 8 of [Best practices in deep learning for oceanography](https://doi.org/10.5194/egusphere-2026-7469) (Alvera-Azcárate et al., 2026), and every score it uses already exists in the stack. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 28 notebooks with a ★ are the core path, which goes from a split that does not leak to a scored emulator, and can be read alone and in order. If you already have a model and only want to score it, read [chapter 2](#ev-ch2) for the baselines and then any part on its own; Parts II to VI each take one lens of the paper and stand alone.

**Where this series starts.** It assumes you can load a field into NumPy, JAX or xarray and have a prediction to score. How the predictions are made is in the other series: maps of the sea surface in [Between the samples](https://jejjohnson.github.io/functax/tutorials/) and [Functions in, functions out](https://jejjohnson.github.io/geonnax/tutorials/), forecasts with error bars in [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/), assimilation in [Correct the forecast](https://jejjohnson.github.io/vardax/notebooks/tutorials/) and the ocean models themselves in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/).

**Who does what.** diagnostix holds the scores and the diagnostics as functions of arrays: `diagnostix.skill` for every score, `diagnostix.spectra` for spectra, `diagnostix.kinematics`, `columns` and `budgets` for the physics, `diagnostix.climate` for climatologies and anomalies, and `diagnostix.trajectories` for drifters. [xrops](https://jejjohnson.github.io/geotoolz/) (`xrops.metrics`) wraps them for xarray and adds the structural and object scores, the breakdowns by region and lead time, and TEOS-10 density. [tracerax](https://jejjohnson.github.io/tracerax/) advects particles and computes FTLEs, [geoops](https://jejjohnson.github.io/geotoolz/) labels objects, and [pipekit-evaluate](https://jejjohnson.github.io/pipekit/quickstart-evaluate/) tags the scores, collects them into reports and runs benchmarks. Each chapter has an *Under the hood* paragraph that names what it uses.

**What the letters mean.** [One table](#ev-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Status.** *New* means the notebook has not been written. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#ev-build-list) says what is missing. *Where it breaks* names one way the chapter's score or diagnostic misleads, which its notebooks will show.

(ev-levels-roles)=
## Levels and roles

The whole series is one sentence: **take a prediction it is easy to fool yourself about, score it on data it never saw against a baseline that is hard to beat, look for each kind of failure in turn, and check that the difference is real.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what the capstones of Part IX do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [1](#ev-ch1), [2](#ev-ch2), [5](#ev-ch5), [6](#ev-ch6), [10](#ev-ch10), [15](#ev-ch15) | a held-out year, a baseline, a spectrum, a heatwave |
| adjective | what is it like, and what does that allow? | [9](#ev-ch9), [11](#ev-ch11) to [13](#ev-ch13) | calibrated, balanced, conserving |
| verb | what is done? | [3](#ev-ch3), [4](#ev-ch4), [8](#ev-ch8), [16](#ev-ch16) to [18](#ev-ch18) | score, match, test |
| adverb | how, and what could you swap? | [7](#ev-ch7), [14](#ev-ch14), [19](#ev-ch19) | by lead time, along the water's path, at a satellite's tracks |
| noun phrase | what holds the answer? | [20](#ev-ch20) | a benchmark |
| sentence | what does the whole thing do? | [21](#ev-ch21), [22](#ev-ch22) | two sea-level maps, graded properly |

The adjectives are the claims you would like to make about a forecast: that its spread is calibrated, that its currents are balanced, that its heat adds up. Each of those chapters then gives you the verbs that check the claim. Part II can't make those claims for you, because a small RMSE is compatible with breaking all of them.

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [13.1](#ev-ch13) is an adjective (the heat budget closes), but what you call is `budget`, the function that checks it. Almost every rung here is a primitive, because a score is one call on two arrays. A name with a dot belongs to the library in front of it.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a report of tagged scores | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the notebook needs new code (⚒), or that its chapter leaves the choice of tool open. Where a notebook uses several objects, the column gives the one that carries its idea.

(ev-contents)=
## Contents

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                More than one number (53)        ★ = core path, ⚒ = needs new code

                              I · Before the first score                                   paper §3.1, §3.3, §8.2
L2    noun                      1  Test data that is really unseen
L3  ○ adjective                    1.1 ★ A random split leaks: neighbouring days land in train and test
L3  ○ verb                         1.2 ★ Blocked splits by year and by region                               ⚒
L3  ○ noun         primitive       1.3   Climatologies and normalisers fitted on training years only
L2    noun                      2  Baselines worth beating                                 paper §7 intro
L3  ○ noun         primitive       2.1 ★ Persistence, climatology and damped persistence
L3  ○ verb         primitive       2.2 ★ Skill scores against a baseline
L3  ○ noun                         2.3   A strong baseline: optimal interpolation

                              II · Point by point                                          paper §7.2
L2    verb                      3  Point-wise scores done right
L3  ○ verb         primitive       3.1 ★ RMSE, MAE, bias and correlation with area weights and a land mask
L3  ○ verb         primitive       3.2   Normalised scores, R² and what a variance ratio hides
L2    verb                      4  The double penalty
L3  ○ verb         primitive       4.1 ★ A displaced eddy scores worse than no eddy at all
L3  ○ verb         primitive       4.2   Scores that see structure: SSIM, gradient difference, phase shift

                              III · Scale by scale                                         paper §7.1, §7.2
L2    noun                      5  Spectra
L3  ○ noun         primitive       5.1 ★ Power spectra in 1-D and isotropic 2-D: windows and detrending
L3  ○ verb         primitive       5.2   Welch segments, confidence and the spectral slope
L3  ○ verb         primitive       5.3   Cross-spectra and coherence between forecast and truth
L2    noun                      6  Resolved scale
L3  ○ noun         primitive       6.1 ★ PSD score and the effective resolution of an SSH map
L3  ○ adverb                       6.2   Along-track PSD score against altimetry
L3  ○ noun         primitive       6.3   Wavelet PSD score: where in the map the resolution drops
L2    adverb                    7  Errors by region, band and lead time
L3  ○ adverb       primitive       7.1 ★ Scores by region: open ocean, shelf and boundary current
L3  ○ adverb       primitive       7.2   Band-limited RMSE: which scales carry the error
L3  ○ adverb       strategy        7.3 ★ Skill by lead time and the predictive horizon

                              IV · Probabilistic forecasts                                 paper §7.2, §4.2
L2    verb                      8  Proper scores
L3  ○ verb         primitive       8.1 ★ CRPS for ensembles and Gaussians, and why RMSE rewards the blurred mean
L3  ○ verb         primitive       8.2   The energy score for whole fields
L3  ○ verb         primitive       8.3   Threshold-weighted CRPS and Brier scores for the tails
L2    adjective                 9  Calibration
L3  ○ verb         primitive       9.1 ★ Rank histograms and rank uniformity
L3  ○ verb         primitive       9.2 ★ Spread against skill, and coverage
L3  ○ verb         primitive       9.3   Reliability diagrams and ROC curves for exceedances
L2    noun                      10 Seeds and ensembles
L3  ○ noun         primitive       10.1 ★ How far a score moves between training seeds
L3  ○ noun phrase  primitive       10.2   A deep ensemble scored as a forecast

                              V · Physics                                                  paper §7.3, §7.4
L2    adjective                 11 Gradients at a controlled resolution
L3  ○ noun         primitive       11.1 ★ Vorticity, divergence and strain of a predicted field
L3  ○ adjective    primitive       11.2 ★ Geostrophic imbalance and the QG balance residual
L3  ○ verb         primitive       11.3   Filter first: the same checks after coarse-graining
L2    adjective                 12 Density and stratification
L3  ○ adjective    primitive       12.1 ★ Density inversions with TEOS-10
L3  ○ noun         primitive       12.2   Buoyancy frequency and mixed-layer depth as checks
L2    adjective                 13 Budgets and drift
L3  ○ adjective    primitive       13.1 ★ Control-volume budgets of heat and volume, with boundary fluxes
L3  ○ adjective    primitive       13.2   Drift of energy and potential vorticity over a long rollout
L2    adverb                    14 Lagrangian checks
L3  ○ adverb       primitive       14.1 ★ Virtual drifters in predicted currents: separation and trajectory skill
L3  ○ noun         primitive       14.2   Absolute and pair dispersion
L3  ○ noun         primitive       14.3   FTLE ridges and connectivity between regions

                              VI · Events                                                  paper §7.5
L2    noun                      15 Defining an event
L3  ○ noun                         15.1 ★ Marine heatwaves: a percentile climatology and a minimum duration ⚒
L3  ○ noun         primitive       15.2   Eddies: Okubo–Weiss cores labelled as objects
L2    verb                      16 Detection scores
L3  ○ verb         setup           16.1 ★ The contingency table: POD, FAR, CSI, ETS and frequency bias
L3  ○ verb         primitive       16.2   Why accuracy lies for rare events, and the scores that don't
L2    verb                      17 Object properties
L3  ○ verb         primitive       17.1 ★ Matching objects by intersection over union
L3  ○ verb                         17.2   Centroid, intensity, duration and onset errors                    ⚒

                              VII · Is the difference real?                                paper §4.2, §8.3
L2    verb                      18 Significance
L3  ○ noun         primitive       18.1 ★ Effective sample size under autocorrelation
L3  ○ verb         primitive       18.2 ★ Diebold–Mariano and sign tests between two models
L3  ○ verb         primitive       18.3   Many regions, many tests: adjusting p-values
L2    adverb                    19 Scoring against observations                            paper §8.4
L3  ○ adverb       primitive       19.1 ★ The observation operator: a gridded forecast at along-track and Argo points
L3  ○ adverb       primitive       19.2   Triple collocation: the error of each source without a truth

                              VIII · Benchmarks                                            paper §8
L2    noun phrase               20 A benchmark is a protocol
L3  ○ noun phrase  model           20.1 ★ Task, references and scorers on pipekit-evaluate's ladder
L3  ○ noun         structure       20.2   Reports with provenance: content hash, diff and rank
L3  ○ verb                         20.3   Metric hacking: optimise one score and watch the others

                              IX · Capstones
L1    sentence                  21 Score an SSH map, OceanBench-style
L1  ○ sentence     primitive       21.1 ★ OI against a neural field: point-wise, spectral and physical
L1    sentence                  22 Score an emulator
L1  ○ sentence     primitive       22.1 ★ A QG emulator over a long rollout: horizon, spectra, budgets and eddies
```

(ev-systems)=
## The systems

Every example is something people really forecast, map or emulate. Each one is small enough to run in a notebook, on a toy version or a subsample.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Sea surface height maps | a daily map of sea level made from altimeter tracks | the map the ocean data challenges score, by scale and against held-out tracks |
| Sea surface temperature forecasts | daily temperature forecasts for a regional sea, days to weeks ahead | baselines, lead times, anomalies and heatwaves |
| Ensemble temperature forecasts | many forecasts of the same days, from perturbed starts or seeds | scores of a probability, and calibration |
| Ocean eddies | vorticity in a quasi-geostrophic ocean, from a model and an emulator | the double penalty, spectra, balance and long rollouts |
| Wind-driven gyre | the circulation and heat of a closed basin | budgets that must close, and drift |
| Ocean profiles | temperature and salinity against depth, as Argo floats measure them | density, stratification and the mixed layer |
| Surface drifters | buoys carried by the surface currents | trajectories, dispersion and transport |
| Marine heatwaves | days when the sea is far warmer than usual for the season | events, detection scores and their properties |
| Wind speed from three sources | a buoy, a scatterometer and a model at the same places | the error of each source without knowing the truth |

(ev-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector and a bold capital is a matrix; $N$ counts the cases being scored.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $x$, $\hat{x}$ | fields, e.g. $(T, H, W)$ | the reference (the truth, or the best stand-in for it) and the prediction |
| $e = \hat{x} - x$ | as $x$ | the error |
| $y$, $\mathcal{H}$ | $(N_y,)$, a map | the observations, and the operator that reads a field where they were taken |
| $w_i$, $\Omega$ | $(H, W)$, a set | the weight of cell $i$ (its area), and the cells that count |
| $\hat{x}^{(m)}$, $M$ | as $x$, a number | member $m$ of an ensemble, and how many members there are |
| $F$ | a function | the forecast distribution, as a CDF |
| $\tau$ | a number | the lead time of a forecast |
| $\vect{k}$, $k$ | $(2,)$, a number | a wavenumber vector and its size; $\lambda = 1 / k$ is the wavelength |
| $P_x(k)$ | $(K,)$ | the power spectrum of $x$ |
| $c(d)$ | $(365, H, W)$ | a climatology: the value expected on day of year $d$ |
| $a$, $b$, $c$, $d$ | numbers | hits, false alarms, misses and correct negatives of a contingency table |
| $\vect{X}(t)$ | $(2,)$ | the position of a particle at time $t$ |

$\mathcal{F}$ is the Fourier transform, $\nabla$ the gradient, $H(\cdot)$ the step function, $\langle \cdot \rangle$ a mean over the cases, and $\Vert \cdot \Vert$ the Euclidean norm. The RMSE is $\sqrt{\langle e^2 \rangle}$ with the weights $w_i$ unless a chapter says otherwise.

(ev-course)=
## The series

**What it is.** Part I makes sure the test data is really unseen and picks baselines worth beating. Part II scores a prediction point by point and shows where that goes wrong. Part III splits the error by scale, region and lead time. Part IV scores a forecast that comes with a probability, and asks whether a difference between training seeds is noise. Part V checks the physics: balances, density, budgets and transport. Part VI defines events and scores them as events. Part VII asks whether a difference between two models is real, and scores against observations instead of a model. Part VIII turns a set of scores into a benchmark, and Part IX scores two real products from start to finish.

**The essence.** A score answers one question about one kind of failure; a model is judged by a set of scores chosen for the failures that matter, on data it never saw, against a baseline that is hard to beat.

**Objectives.** By the end of the series you can:

- split data so that the test set is really unseen, and fit every statistic on the training part only;
- pick a baseline that a new method has to beat, and report skill against it;
- explain why a smooth prediction wins under RMSE, and score structure, scale and phase instead;
- score an ensemble or a distribution with a proper score, and check its calibration;
- check that a predicted field is balanced, stably stratified, conserves what it should and carries water where it should;
- define an event, detect it in a prediction and the truth, and score both detection and properties;
- test whether one model is really better than another, and score against observations without a truth;
- design a benchmark whose scores are hard to game.

(ev-part-1)=
## Part I · Before the first score

*Is the test data really unseen, and what must a new method beat?*

**What it is.** Chapter 1 shows how a random split lets neighbouring, near-identical days into both the training and the test set, splits instead by whole years and whole regions, and fits climatologies and normalisers on the training years only. Chapter 2 builds the baselines a forecast has to beat (persistence, climatology, damped persistence and optimal interpolation) and reports skill against them.

**The essence.** A score means nothing unless the test data was out of reach while the model was built, and a skill means nothing unless the baseline is the best simple method, not the worst.

**Objectives.** By the end of the part you can:

- split a space-time dataset into blocks that do not leak, with a gap as long as the memory of the data;
- fit every statistic of preprocessing on the training part only;
- build persistence, climatology and damped-persistence forecasts, and report a skill score against the strongest.

(ev-ch1)=
### 1 · Test data that is really unseen

**Level 2 · noun.** The test data, kept out of reach.

**ELI5.** Suppose you want to know whether a student can predict tomorrow's sea temperature. If you test them on days picked at random from the same summer they studied, they can cheat without meaning to: the day before and the day after each test day were in their notes, and the sea barely changes overnight. A fair test keeps whole summers, or whole stretches of coast, out of their notes. Even the "usual temperature for this day" they compare against must be worked out from the notes alone.

**What it is.** The first notebook splits a daily temperature record at random, trains a small forecast on one part and tests on the other, then repeats with whole years held out, and shows that the random split gives a far better score that does not survive the honest one. The second builds blocked splits by year and by region, with a gap between training and test as long as the autocorrelation of the data. The third computes the climatology, the anomalies and the normalising statistics from the training years only, and shows what changes when the test years leak into them.

**The essence.** Neighbouring days and neighbouring cells are nearly the same sample; split by blocks longer than that memory, and fit everything, the climatology included, on the training blocks.

**Objectives.** By the end of the chapter you can:

- measure how long a dataset remembers, from its autocorrelation;
- split by years or regions with a gap, and say why a random split leaks;
- compute a climatology and anomalies from the training years only.

**Symbols.** $\mathcal{T}_{\text{train}}$ and $\mathcal{T}_{\text{test}}$ are the training and test times, $g$ the gap between them, and $r(\Delta t)$ the autocorrelation at lag $\Delta t$. $d(t)$ is the day of year of time $t$.

**Key equations**

- The autocorrelation that sets the gap: $r(\Delta t) = \langle x'_t x'_{t + \Delta t} \rangle / \langle x'^2_t \rangle$, and $g$ is chosen where $r(g)$ has fallen near 0
- A blocked split: $\min_{t \in \mathcal{T}_{\text{test}}, t' \in \mathcal{T}_{\text{train}}} \vert t - t' \vert \geq g$
- A climatology from the training years only: $c(d) = \langle x_t \rangle_{t \in \mathcal{T}_{\text{train}}, d(t) = d}$, and the anomaly $x'_t = x_t - c(d(t))$

**Under the hood.** [`climatology`](xref:api#diagnostix.climate.climatology) takes a `base` of training samples, [`anomaly`](xref:api#diagnostix.climate.anomaly) removes it, and [`harmonic_climatology`](xref:api#diagnostix.climate.harmonic_climatology) and [`smooth_climatology`](xref:api#diagnostix.climate.smooth_climatology) smooth it; [`detrend`](xref:api#diagnostix.climate.detrend) and [`linear_trend`](xref:api#diagnostix.climate.linear_trend) handle the trend. The blocked splits themselves are the ⚒ of 1.2, to be built in pipekit-train next to its datasets.

**Read more.** Section 3.1 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on partitioning, and [Kapoor and Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804) on leakage in science that uses machine learning.

**Where it breaks.** A blocked split can still leak through anything computed before the split: a climatology, a normalisation, a set of EOFs or a pretrained network fitted on all the years carries the test years into training, and the score looks honest while it is not. The opposite failure is a test block with nothing in it that matters, such as no El Niño year or no heatwave, so the split is clean and the score says nothing about the cases people care about.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | A random split leaks | adjective | — | sea surface temperature forecasts | autocorrelation, leakage between neighbouring days | new |
| 1.2 ★ | Split by year and by region | verb | — | sea surface temperature forecasts | blocked splits, a gap as long as the memory | new ⚒ |
| 1.3 | Statistics from the training years only | noun | `climatology` (primitive) | sea surface temperature forecasts | climatology, anomalies, normalisers fitted on $\mathcal{T}_{\text{train}}$ | new |

(ev-ch2)=
### 2 · Baselines worth beating

**Level 2 · noun.** The baseline, which should be hard to beat.

**ELI5.** A new forecast that beats a coin toss has proved nothing. The real test is whether it beats the simple tricks people already use: "tomorrow will be like today", "tomorrow will be like the usual for this date", or a blend of the two that slowly forgets today. A careful map maker also has a trusted method of their own. A new method has to beat the best of these, and by more than luck.

**What it is.** The first notebook builds three forecasts that need no training (persistence, climatology and damped persistence) and shows that each wins at a different lead time. The second reports a skill score, the share of the baseline's error a forecast removes, and shows how the choice of baseline changes the story. The third builds the baseline of a map, optimal interpolation of the altimeter tracks, which any learned map of sea level must beat.

**The essence.** Skill is relative: report it against the strongest simple method at each lead time, never against the weakest.

**Objectives.** By the end of the chapter you can:

- build persistence, climatology and damped-persistence forecasts at any lead time;
- report a skill score and say which baseline it is against;
- set up optimal interpolation as the baseline of a sea-level map.

**Symbols.** $\tau$ is the lead time and $r(\tau)$ the autocorrelation of the anomaly at that lag. $S$ is a skill score and $\mathrm{MSE}_{\text{ref}}$ the error of the baseline.

**Key equations**

- Persistence: $\hat{x}_{t + \tau} = x_t$; climatology: $\hat{x}_{t + \tau} = c(d(t + \tau))$
- Damped persistence, the best linear forecast of an AR(1) anomaly: $\hat{x}'_{t + \tau} = r(\tau) x'_t$
- The skill score: $S = 1 - \mathrm{MSE} / \mathrm{MSE}_{\text{ref}}$, which is 1 for a perfect forecast and 0 for one no better than the baseline

**Under the hood.** [`rmse`](xref:api#diagnostix.skill.rmse) scores each forecast and its baseline, and [`rmse_skill`](xref:api#diagnostix.skill.rmse_skill) gives the RMSE summary that the ocean data challenges report for a map. [`climatology`](xref:api#diagnostix.climate.climatology) gives the climatology forecast. Optimal interpolation comes from kernellib or pyrox-gp.

**Read more.** The introduction of section 7 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on strong baselines. Optimal interpolation as a solve is in the kernel series, [chapter 5](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch5), and as assimilation in [chapter 4](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch4) of the data assimilation series.

**Where it breaks.** Persistence is unbeatable at short leads and climatology at long ones, so a skill score against only one of them flatters a forecast at the other end. Against climatology a forecast looks skilful at one day ahead when it is merely copying today; against persistence it looks skilful at a month ahead when it has merely learned the seasons. Report skill against damped persistence, or against both, lead by lead.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Forecasts that need no training | noun | `climatology` (primitive) | sea surface temperature forecasts | persistence, climatology, damped persistence | new |
| 2.2 ★ | Skill against a baseline | verb | `rmse_skill` (primitive) | sea surface temperature forecasts | $S = 1 - \mathrm{MSE} / \mathrm{MSE}_{\text{ref}}$, choosing the reference | new |
| 2.3 | A strong baseline for a map | noun | — | sea surface height maps | optimal interpolation of altimeter tracks | new |

(ev-part-2)=
## Part II · Point by point

*What does an error at each cell tell you, and what does it hide?*

**What it is.** Chapter 3 computes the point-wise scores properly, with area weights and a land mask, and splits the mean square error into bias, amplitude and correlation. Chapter 4 moves an eddy a little and shows that the point-wise scores now prefer no eddy at all, then scores structure, gradients and phase instead.

**The essence.** A point-wise score treats every cell as a separate number; it rewards a prediction that is smooth and in phase, and punishes one that is sharp and slightly displaced.

**Objectives.** By the end of the part you can:

- compute RMSE, bias and correlation with area weights over the ocean only;
- read a mean square error as bias, amplitude and pattern;
- recognise the double penalty and score a field by its structure and its shift.

(ev-ch3)=
### 3 · Point-wise scores done right

**Level 2 · verb.** Score cell by cell.

**ELI5.** To grade a map of sea temperature, you can check each square against the truth and average the mistakes. But squares near the pole are much smaller than squares at the equator, and squares on land should not count at all. And one number hides why the map is wrong: it might be too warm everywhere, too flat, or simply wrong in its pattern.

**What it is.** The first notebook computes RMSE, mean absolute error, bias and correlation of a temperature forecast, weighted by the area of each cell and masked to the ocean, and shows how much the unweighted versions differ near the poles. The second splits the mean square error into bias, a difference of amplitudes and a lack of correlation, computes normalised scores and $R^2$, and shows that a prediction with too little variance can score well on all of them.

**The essence.** Weight by area, mask to where the field is defined, and split the error into its parts; a single RMSE cannot tell a biased map from a flat one.

**Objectives.** By the end of the chapter you can:

- compute area-weighted, masked point-wise scores over any axes;
- decompose a mean square error into bias, amplitude and pattern;
- say why a damped prediction can beat a sharper one on these scores.

**Symbols.** $\phi_i$ is the latitude of cell $i$ and $w_i \propto \cos \phi_i$ its area weight on a regular grid. $\sigma_x$ and $\sigma_{\hat{x}}$ are standard deviations and $\rho$ the correlation of $\hat{x}$ and $x$.

**Key equations**

- The weighted RMSE over the valid cells: $\mathrm{RMSE} = \sqrt{\sum_{i \in \Omega} w_i e_i^2 / \sum_{i \in \Omega} w_i}$
- The split of the mean square error: $\mathrm{MSE} = (\langle \hat{x} \rangle - \langle x \rangle)^2 + (\sigma_{\hat{x}} - \sigma_x)^2 + 2 \sigma_{\hat{x}} \sigma_x (1 - \rho)$
- The share of variance explained: $R^2 = 1 - \mathrm{MSE} / \sigma_x^2$

**Under the hood.** [`rmse`](xref:api#diagnostix.skill.rmse), [`mae`](xref:api#diagnostix.skill.mae), [`bias`](xref:api#diagnostix.skill.bias), [`correlation`](xref:api#diagnostix.skill.correlation), [`r2_score`](xref:api#diagnostix.skill.r2_score), [`nrmse_score`](xref:api#diagnostix.skill.nrmse_score) and [`regression_slope`](xref:api#diagnostix.skill.regression_slope) all take `weights`, `valid` and `axis`; [`median_absolute_error`](xref:api#diagnostix.skill.median_absolute_error) is robust to a few wild cells. gridax gives the area weights of a grid, and `xrops.metrics` wraps the same scores for xarray.

**Read more.** Section 7.2 of [the paper](https://doi.org/10.5194/egusphere-2026-7469), on point-wise metrics.

**Where it breaks.** A forecast that hedges, by predicting a field with less variance than the truth, lowers the amplitude and pattern terms of its error together, so it can win on RMSE, $R^2$ and the normalised scores while getting every eddy's strength wrong. Correlation has the opposite blind spot: it ignores bias and amplitude, so a map that is right in pattern and twice too strong scores perfectly. Report the bias and the ratio $\sigma_{\hat{x}} / \sigma_x$ beside any of them.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | Weight by area, mask the land | verb | `rmse` (primitive) | sea surface temperature forecasts | area weights, masks, RMSE, MAE, bias, correlation | new |
| 3.2 | What one number hides | verb | `r2_score` (primitive) | sea surface temperature forecasts | bias, amplitude and pattern, $R^2$, normalised scores | new |

(ev-ch4)=
### 4 · The double penalty

**Level 2 · verb.** Score a feature that is sharp but displaced.

**ELI5.** Imagine forecasting where a whirlpool will be. You draw it a little to the left of where it really turns up. A strict grader marks you wrong twice: once for the empty water where the real whirlpool was, and once for the whirlpool you drew where there was none. A lazy forecaster who drew no whirlpool at all is marked wrong only once, and scores better than you.

**What it is.** The first notebook moves a predicted eddy by a fraction of its radius, then by more than its diameter, and shows that the mean square error of the displaced eddy grows to about twice that of a flat forecast with no eddy (its RMSE to about $\sqrt{2}$ times). The second scores the same predictions by their structure (the structural similarity index), by the difference of their gradients, and by the shift that best aligns them with the truth, and shows which of these see that the displaced eddy is the better forecast.

**The essence.** A point-wise score charges a displaced feature twice, so it prefers a forecast with no feature; to reward a sharp forecast, score its structure and measure its displacement separately.

**Objectives.** By the end of the chapter you can:

- explain the double penalty and show it on a displaced eddy;
- score structure with SSIM and the gradient difference;
- measure the displacement of a prediction as a phase shift.

**Symbols.** $\eta$ is the sea-level anomaly of an eddy and $\gvect{\delta}$ a shift in cells. $\mu$, $\sigma^2$ and $\sigma_{ab}$ are local means, variances and covariance, and $C_1$, $C_2$ small constants.

**Key equations**

- The double penalty, for an eddy moved by more than its size: $\mathrm{MSE}(\hat{\eta}) \approx 2 \langle \eta^2 \rangle$, while a flat forecast scores $\mathrm{MSE}(0) = \langle \eta^2 \rangle$
- The structural similarity of two windows $a$, $b$: $\mathrm{SSIM} = \frac{(2 \mu_a \mu_b + C_1)(2 \sigma_{ab} + C_2)}{(\mu_a^2 + \mu_b^2 + C_1)(\sigma_a^2 + \sigma_b^2 + C_2)}$
- The phase shift: $\gvect{\delta}^\star = \arg\max_{\gvect{\delta}} \sum_i \hat{x}_{i + \gvect{\delta}} x_i$

**Under the hood.** [`gradient_difference`](xref:api#diagnostix.skill.gradient_difference) and [`phase_shift_error`](xref:api#diagnostix.skill.phase_shift_error) (with [`PhaseShift`](xref:api#diagnostix.skill.PhaseShift)) are in diagnostix; `xrops.metrics.ssim` and `centroid_displacement` are in xrops.

**Read more.** [Wang et al. (2004)](https://doi.org/10.1109/TIP.2003.819861) for SSIM, and [Roberts and Lean (2008)](https://doi.org/10.1175/2007MWR2123.1) for scale-selective scores that soften the double penalty.

**Where it breaks.** SSIM and the phase shift fix the double penalty for one feature, but not for a field with many. With several eddies, one shift cannot align them all, and SSIM over windows smaller than the displacement still sees two wrong windows. A forecast can also be in the right place and wrong in strength, which SSIM blurs into its contrast term. Pair a structural score with the object scores of [chapter 17](#ev-ch17) when the features matter one by one.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | A displaced eddy scores worse than none | verb | `rmse` (primitive) | ocean eddies | the double penalty, RMSE of a shifted feature | new |
| 4.2 | Scores that see structure | verb | `gradient_difference` (primitive) | ocean eddies | SSIM, gradient difference, phase shift | new |

(ev-part-3)=
## Part III · Scale by scale

*At which scales is the prediction right, where, and for how long?*

**What it is.** Chapter 5 computes the power spectrum of a field and of its error, in one and two dimensions, with the windows, detrending and averaging that make it trustworthy, and compares two fields scale by scale with the coherence. Chapter 6 turns the spectrum of the error into the PSD score and the effective resolution of a sea-level map, against a model, against altimeter tracks and place by place. Chapter 7 breaks the error down by region, by band of wavenumber and by lead time.

**The essence.** The ocean holds energy over many decades of scale and a single score is dominated by the largest; split the error by scale, by place and by lead to see what a prediction really resolves.

**Objectives.** By the end of the part you can:

- compute and read a power spectrum, its slope and its uncertainty;
- report the effective resolution of a map;
- break any score down by region, band and lead time, and find a forecast's horizon.

(ev-ch5)=
### 5 · Spectra

**Level 2 · noun.** The error, spread over scales.

**ELI5.** A sea-level map is a mix of very wide swells and very small swirls, like a song is a mix of low and high notes. A spectrum is a chart of how loud each note is. If a forecast sounds right in the bass but has lost the treble, its spectrum shows it at once, even if its average error looks fine.

**What it is.** The first notebook computes the power spectrum of a model's sea level along a line and over the whole map, with a window and the trend removed, sums the two-dimensional spectrum in rings to get the isotropic one, and compares the forecast's spectrum with the truth's. The second averages spectra over segments (Welch's method) to get error bars, and fits the slope of a spectrum over a band. The third computes the cross-spectrum and the coherence between forecast and truth, which say at which scales the two vary together.

**The essence.** The spectrum says how the variance of a field is spread over scales; comparing the spectra of a forecast and the truth shows which scales the forecast smooths away or invents.

**Objectives.** By the end of the chapter you can:

- compute 1-D and isotropic 2-D spectra with windows, detrending and segment averages;
- fit a spectral slope over a band and compare it with theory;
- compute the coherence of two fields and read it scale by scale.

**Symbols.** $\vect{k} = (k_1, k_2)$ is a wavenumber vector, $k = \Vert \vect{k} \Vert$, and $s$ a spectral slope. $P_{xy}(k)$ is the cross-spectrum of $x$ and $y$ and $C_{xy}(k)$ their coherence.

**Key equations**

- The power spectrum: $P_x(\vect{k}) \propto \vert \mathcal{F}[x](\vect{k}) \vert^2$, and the isotropic spectrum $P_x(k)$ sums it over the ring $k \leq \Vert \vect{k} \Vert < k + \Delta k$
- A slope over a band: $P_x(k) \propto k^{s}$, with $s$ near $-5/3$ or $-3$ in the theories of turbulence the paper cites
- The coherence: $C_{xy}(k) = \vert P_{xy}(k) \vert^2 / (P_{xx}(k) P_{yy}(k))$, between 0 and 1

**Under the hood.** [`power_spectrum`](xref:api#diagnostix.spectra.power_spectrum), [`power_spectrum_2d`](xref:api#diagnostix.spectra.power_spectrum_2d) and [`isotropic_spectrum`](xref:api#diagnostix.spectra.isotropic_spectrum) return a [`Spectrum`](xref:api#diagnostix.spectra.Spectrum); [`segmented_psd`](xref:api#diagnostix.spectra.segmented_psd) averages Welch segments around gaps; [`spectral_slope`](xref:api#diagnostix.spectra.spectral_slope) fits $s$; [`cross_spectrum`](xref:api#diagnostix.spectra.cross_spectrum) and [`coherence`](xref:api#diagnostix.spectra.coherence) compare two series.

**Read more.** Section 7.1 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on scales of evaluation, and [Ferrari and Wunsch (2009)](https://doi.org/10.1146/annurev.fluid.40.111406.102139) on how the ocean's energy is spread over scales. Transforms themselves are in [chapter 7 of Between the samples](https://jejjohnson.github.io/functax/tutorials/#fx-ch7).

**Where it breaks.** A field that is not periodic, such as a regional map cut out of the ocean, jumps at its edges, and without a window or detrending that jump leaks power into every wavenumber and flattens the high end of the spectrum. A forecast can then seem to have the right slope while it has none of the small scales. The coherence has its own trap: from a single segment it is exactly 1 at every wavenumber, so it means something only after averaging over many segments.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | How loud is each scale | noun | `isotropic_spectrum` (primitive) | ocean eddies | 1-D and isotropic 2-D spectra, windows, detrending | new |
| 5.2 | Error bars and slopes | verb | `segmented_psd` (primitive) | ocean eddies | Welch segments, spectral slope | new |
| 5.3 | Do they vary together | verb | `coherence` (primitive) | sea surface height maps | cross-spectrum, coherence | new |

(ev-ch6)=
### 6 · Resolved scale

**Level 2 · noun.** The smallest feature a map gets right.

**ELI5.** A sea-level map made from satellite tracks always loses the smallest swirls. The useful question is how small a swirl the map still gets right. You can answer it by checking, size by size, how much of the truth's wobble the map's errors amount to, and finding the size where the errors become as big as the signal.

**What it is.** The first notebook computes the PSD score of a sea-level map against the model it was made from: one minus the spectrum of the error over the spectrum of the truth. It reads off the wavelength where the score falls to one half, the map's effective resolution. The second scores the map against held-out altimeter tracks instead, along each track, as the data challenges do. The third computes the score locally from wavelets, and maps where the resolution is fine (in the open ocean) and coarse (along coasts and in gaps between tracks).

**The essence.** The effective resolution is the wavelength below which the error carries as much variance as the signal; it is the honest size of the smallest feature a map resolves.

**Objectives.** By the end of the chapter you can:

- compute the PSD score of a map and read its effective resolution;
- score a map against independent along-track data;
- map how the resolution changes from place to place.

**Symbols.** $S(k)$ is the PSD score and $\lambda_r$ the resolved wavelength. $\sigma_w$ is the scale of a wavelet.

**Key equations**

- The PSD score: $S(k) = 1 - P_{\hat{x} - x}(k) / P_x(k)$
- The effective resolution: $\lambda_r = 1 / k_r$, at the first wavenumber $k_r$ where $S(k_r) = 1/2$
- The local version: the same ratio from wavelet power about each point, $S(\vect{s}, \sigma_w)$

**Under the hood.** [`psd_score`](xref:api#diagnostix.skill.psd_score) returns a [`PSDScore`](xref:api#diagnostix.skill.PSDScore) and [`resolved_scale`](xref:api#diagnostix.skill.resolved_scale) reads $\lambda_r$ at a `level` that defaults to $1/2$; [`psd_score_2d`](xref:api#diagnostix.skill.psd_score_2d) does space and time together; [`segmented_psd_score`](xref:api#diagnostix.skill.segmented_psd_score) handles tracks with gaps; [`wavelet_psd_score`](xref:api#diagnostix.skill.wavelet_psd_score) and [`wavelet_resolved_scale`](xref:api#diagnostix.skill.wavelet_resolved_scale) map it. `xrops.metrics.along_track_psd_score` and `xrops.ocn.calculate_ssh_alongtrack` read a map along tracks.

**Read more.** [Ballarotta et al. (2019)](https://doi.org/10.5194/os-15-1091-2019) on the resolution of altimetry maps, and @Torrence_1998 on wavelets. The neural map this is applied to is [chapter 16 of Functions in, functions out](https://jejjohnson.github.io/geonnax/tutorials/#nf-ch16).

**Where it breaks.** Comparing the spectrum of a map with the truth's is easy to game: add small-scale noise and the map's own spectrum looks right while none of its small features are. The PSD score is built on the spectrum of the error, so noise lowers it instead, but only as long as the reference is independent; scored against tracks that went into the map, it measures how well the map fits its own data and its resolution looks finer than it is.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | How small a swirl the map gets right | noun | `psd_score` (primitive) | sea surface height maps | PSD score, effective resolution | new |
| 6.2 | Against the tracks | adverb | — | sea surface height maps | along-track PSD score, held-out tracks | new |
| 6.3 | Where the resolution drops | noun | `wavelet_resolved_scale` (primitive) | sea surface height maps | wavelet PSD score, a map of $\lambda_r$ | new |

(ev-ch7)=
### 7 · Errors by region, band and lead time

**Level 2 · adverb.** By region, by band and by lead time.

**ELI5.** A school report with one grade for "everything" helps nobody. You want a grade per subject. A forecast is the same: it might be excellent in the open sea and poor along the coast, good at large swirls and poor at small ones, good for tomorrow and useless for next week. Splitting the grade shows where to improve, and how far ahead the forecast can be trusted.

**What it is.** The first notebook scores a forecast separately in the open ocean, over the shelf and in a boundary current, and shows that the global score is the open-ocean score. The second filters the error into bands of wavenumber and computes an RMSE in each, so you can see which scales carry the error. The third scores the forecast against its baselines at each lead time, and finds the predictive horizon, the lead where it stops beating them.

**The essence.** A global score is the score of the largest region, the largest scales and the shortest leads; break it down by each to see the rest.

**Objectives.** By the end of the chapter you can:

- define regions by mask and score each one;
- compute a band-limited RMSE;
- plot skill against lead time and read off the horizon.

**Symbols.** $\Omega_r$ are the cells of region $r$, and $[k_a, k_b)$ a band of wavenumbers. $\tau^\star$ is the predictive horizon.

**Key equations**

- A regional score: $\mathrm{RMSE}_r = \sqrt{\sum_{i \in \Omega_r} w_i e_i^2 / \sum_{i \in \Omega_r} w_i}$
- A band-limited error: the RMSE of $e$ after keeping only $k_a \leq \Vert \vect{k} \Vert < k_b$
- The horizon: $\tau^\star = \min \{ \tau : S(\tau) \leq 0 \}$, with $S(\tau)$ the skill against the best baseline at lead $\tau$

**Under the hood.** The `valid` mask of every score in [`diagnostix.skill`](xref:api#diagnostix.skill.rmse) picks a region; [`band_rmse`](xref:api#diagnostix.skill.band_rmse) splits the error by band. `xrops.metrics` has `EvaluateByRegion`, `scores_by_region`, `FrequencyBandSkill`, `BandLimitedRMSE` and `SkillByLeadTime` for xarray.

**Read more.** Section 7.1 of [the paper](https://doi.org/10.5194/egusphere-2026-7469), on spatial, temporal and frequency partitions.

**Where it breaks.** Regions chosen after looking at the errors find whatever they were drawn around, and small regions have few independent cells, so their scores swing from one test period to the next; choose the regions from the physics before scoring, and give each one its uncertainty ([chapter 18](#ev-ch18)). The horizon has a trap too: a forecast evaluated at each lead on fewer and fewer cases (because the record ends) looks noisier at long leads for reasons that have nothing to do with its skill.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Open ocean, shelf, boundary current | adverb | `rmse` (primitive) | sea surface temperature forecasts | regional masks, regional scores | new |
| 7.2 | Which scales carry the error | adverb | `band_rmse` (primitive) | sea surface height maps | band-limited RMSE | new |
| 7.3 ★ | How far ahead to trust it | adverb | `xrops.metrics.SkillByLeadTime` (strategy) | sea surface temperature forecasts | skill by lead time, the predictive horizon | new |

(ev-part-4)=
## Part IV · Probabilistic forecasts

*Is the spread right as well as the mean?*

**What it is.** Chapter 8 scores a whole forecast distribution with proper scores: the CRPS for one number, the energy score for a field, and weighted scores and Brier scores for the tails. Chapter 9 checks calibration: whether the truth falls where the forecast says it should, as often as it says. Chapter 10 trains the same network with different seeds and scores the resulting ensemble, both as a forecast and as a measure of how much a score can move by chance.

**The essence.** A forecast with a spread must be scored by a proper score, which no forecaster can improve by lying about their uncertainty, and checked for calibration, which a proper score alone does not guarantee.

**Objectives.** By the end of the part you can:

- score an ensemble or a Gaussian with the CRPS, and a field with the energy score;
- check calibration with rank histograms, spread against skill, coverage and reliability;
- tell a real improvement from the scatter between training seeds.

(ev-ch8)=
### 8 · Proper scores

**Level 2 · verb.** Score a whole forecast distribution.

**ELI5.** A weather forecaster who says "70 % chance of rain" should be graded on whether they were right to say 70 %. A good grading rule is one where the forecaster gets their best grade by saying what they truly believe, never by sounding more sure or less sure than they are. If you grade only their single best guess, the forecaster who blurs everything into a cautious average wins.

**What it is.** The first notebook computes the CRPS of an ensemble and of a Gaussian forecast and shows that, unlike the RMSE of the ensemble mean, it rewards an ensemble whose members are sharp and differ from each other. The second computes the energy score, the CRPS of whole fields, and shows that it notices when members have the wrong spatial structure. The third weights the CRPS towards high values and computes Brier scores for exceeding thresholds, to score the warm tail that heatwaves live in.

**The essence.** The CRPS compares the whole forecast distribution with what happened; it is proper, it has the units of the variable, and it becomes the absolute error when the forecast is a single value.

**Objectives.** By the end of the chapter you can:

- compute the CRPS of an ensemble, a Gaussian or a CDF on a grid;
- score a field-valued ensemble with the energy score;
- score the tail with a threshold-weighted CRPS and Brier scores.

**Symbols.** $X$, $X'$ are independent draws from $F$. $\mu$, $\sigma$ are the mean and standard deviation of a Gaussian forecast, $\Phi$ and $\varphi$ the standard normal CDF and density, and $\omega = (x - \mu)/\sigma$. $u$ is a threshold and $p$ a forecast probability.

**Key equations**

- The CRPS: $\mathrm{CRPS}(F, x) = \int (F(z) - H(z - x))^2 \mathrm{d}z = \mathbb{E} \vert X - x \vert - \frac{1}{2} \mathbb{E} \vert X - X' \vert$
- For a Gaussian: $\mathrm{CRPS} = \sigma \left[ \omega (2 \Phi(\omega) - 1) + 2 \varphi(\omega) - 1/\sqrt{\pi} \right]$
- The energy score of a field: $\mathrm{ES} = \mathbb{E} \Vert \vect{X} - \vect{x} \Vert - \frac{1}{2} \mathbb{E} \Vert \vect{X} - \vect{X}' \Vert$; the weighted CRPS keeps $z > u$ in the integral, and the Brier score is $(p - H(x - u))^2$

**Under the hood.** [`crps`](xref:api#diagnostix.skill.crps) (with a `fair` option for small ensembles), [`crps_gaussian`](xref:api#diagnostix.skill.crps_gaussian) and [`crps_quadrature`](xref:api#diagnostix.skill.crps_quadrature); [`energy_score`](xref:api#diagnostix.skill.energy_score); [`threshold_weighted_crps`](xref:api#diagnostix.skill.threshold_weighted_crps), [`brier_score`](xref:api#diagnostix.skill.brier_score), [`threshold_brier_score`](xref:api#diagnostix.skill.threshold_brier_score) and [`ranked_probability_score`](xref:api#diagnostix.skill.ranked_probability_score). `xrops.metrics.CRPS` wraps the ensemble CRPS for xarray.

**Read more.** [Gneiting and Raftery (2007)](https://doi.org/10.1198/016214506000001437) on proper scores, @Hersbach_2000 on the CRPS of an ensemble, and [Gneiting and Ranjan (2011)](https://doi.org/10.1198/jbes.2010.08110) on weighted scores. The models that make these forecasts are in [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/), and the tails themselves in [Extremes and events](https://jejjohnson.github.io/pyrox/extremes-and-events/).

**Where it breaks.** The CRPS of a small ensemble is biased: with few members the spread term is underestimated, so a forecast with too few members is penalised for it and a comparison across ensemble sizes is unfair unless the fair version is used. The CRPS also averages over the whole distribution and is dominated by the common values, so a forecast with a good body and a useless tail scores well; that is why chapter 8 ends on weighted scores, and why a weighted score must state its threshold.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | Score the whole forecast | verb | `crps` (primitive) | ensemble temperature forecasts | CRPS of an ensemble and a Gaussian, why the blurred mean wins under RMSE | new |
| 8.2 | Whole fields at once | verb | `energy_score` (primitive) | ensemble temperature forecasts | the energy score, spatial structure of members | new |
| 8.3 | The warm tail | verb | `threshold_weighted_crps` (primitive) | ensemble temperature forecasts | threshold-weighted CRPS, Brier scores | new |

(ev-ch9)=
### 9 · Calibration

**Level 2 · adjective.** Calibrated: what a forecast says comes true as often as it says.

**ELI5.** A forecaster who says "70 % chance" should be right about seven times in ten when they say it. If it rains only half the time, they are overconfident; if it rains every time, they are too timid. You can check this by keeping a tally. For a whole bundle of forecasts, you check where the truth falls among them: it should land in the middle as often as at the edges.

**What it is.** The first notebook ranks the truth among the members of an ensemble, case by case, and shows the flat histogram of a calibrated ensemble, the U of an overconfident one and the dome of an underconfident one. The second compares the spread of the ensemble with the error of its mean, and computes the share of truths that fall inside the central interval. The third turns the ensemble into probabilities of exceeding a threshold and draws a reliability diagram and a ROC curve.

**The essence.** A calibrated ensemble is one in which the truth is statistically indistinguishable from a member; its rank histogram is flat, its spread matches the error of its mean, and its stated probabilities come true as often as stated.

**Objectives.** By the end of the chapter you can:

- read a rank histogram and test it for uniformity;
- compare spread and skill with the right correction for the number of members;
- draw a reliability diagram, a ROC curve and its area.

**Symbols.** $R$ is the rank of the truth among $M$ members, from 0 to $M$. $\bar{\sigma} = \sqrt{\langle s^2 \rangle}$ is the root mean square ensemble spread, with $s^2$ the ensemble variance of each case, and $\bar{x}$ the ensemble mean. $\alpha$ is the level of a central interval.

**Key equations**

- A calibrated ensemble: $\Pr(R = j) = 1 / (M + 1)$ for each $j$
- Spread against skill: $\sqrt{(M + 1)/M} \bar{\sigma} \approx \mathrm{RMSE}(\bar{x})$ for a calibrated ensemble
- Coverage and reliability: the share of truths inside the central $\alpha$ interval is $\alpha$, and $\Pr(\text{event} \mid p) = p$

**Under the hood.** [`rank_histogram`](xref:api#diagnostix.skill.rank_histogram), [`rank_uniformity`](xref:api#diagnostix.skill.rank_uniformity) and [`calibration_ranks`](xref:api#diagnostix.skill.calibration_ranks); [`spread_skill`](xref:api#diagnostix.skill.spread_skill) and [`coverage`](xref:api#diagnostix.skill.coverage); [`reliability`](xref:api#diagnostix.skill.reliability), [`roc`](xref:api#diagnostix.skill.roc) and [`discrimination`](xref:api#diagnostix.skill.discrimination).

**Read more.** @Hamill_2001 on reading rank histograms, and [Fortin et al. (2014)](https://doi.org/10.1175/JHM-D-14-0008.1) on the spread–skill correction. Recalibration is in [chapter 9 of Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/#bnn-ch9).

**Where it breaks.** A flat rank histogram is necessary, not sufficient: an ensemble that is too wide in one region and too narrow in another adds up to a flat histogram over the whole domain. The same happens across seasons. Check calibration within the regions and seasons of [chapter 7](#ev-ch7), and remember that the observation error belongs in the ensemble before the truth is ranked among it.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | Where the truth falls | verb | `rank_histogram` (primitive) | ensemble temperature forecasts | rank histograms, uniformity | new |
| 9.2 ★ | Spread against error | verb | `spread_skill` (primitive) | ensemble temperature forecasts | spread–skill, coverage | new |
| 9.3 | Probabilities that come true | verb | `reliability` (primitive) | ensemble temperature forecasts | reliability diagrams, ROC | new |

(ev-ch10)=
### 10 · Seeds and ensembles

**Level 2 · noun.** The seeds, and the noise they put under every comparison.

**ELI5.** Train the same network twice with nothing changed but the roll of the dice at the start, and you get two slightly different networks with slightly different scores. If a new idea improves the score by less than that, it may be luck. The good news is that the collection of networks is itself a forecast with a spread, and often a better one than any single network.

**What it is.** The first notebook trains a small forecast with several seeds, scores each one, and shows how far the score moves between seeds; it then judges a change of hyperparameter by whether its gain exceeds that spread. The second treats the seeds as an ensemble, scores its mean and its spread with the tools of chapters 8 and 9, and compares it with a single network.

**The essence.** The scatter of a score between seeds is the noise floor of any comparison; a change that does not clear it is not an improvement.

**Objectives.** By the end of the chapter you can:

- report a score as a mean and a spread over seeds;
- judge a change by whether its gain exceeds the seed-to-seed spread;
- score a seed ensemble as a probabilistic forecast.

**Symbols.** $J$ is the number of seeds and $S_j$ the score of seed $j$. $\bar{S}$ and $\sigma_S$ are their mean and standard deviation.

**Key equations**

- The score over seeds: $\bar{S} = \frac{1}{J} \sum_j S_j$, reported with $\sigma_S$
- A change from $A$ to $B$ counts only if $\vert \bar{S}_B - \bar{S}_A \vert$ is large against $\sqrt{(\sigma_{S,A}^2 + \sigma_{S,B}^2)/J}$
- The seed ensemble as a forecast: $\bar{x} = \frac{1}{J} \sum_j \hat{x}^{(j)}$, scored with the CRPS and spread–skill of chapters 8 and 9

**Under the hood.** pipekit-train runs the seeds, and the scores of [`diagnostix.skill`](xref:api#diagnostix.skill.crps) score them; [`sign_test`](xref:api#diagnostix.skill.sign_test) and [`halfwidth_test`](xref:api#diagnostix.skill.halfwidth_test) compare two methods case by case when there are too few seeds.

**Read more.** Section 4.2 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on training variability. Deep ensembles are [chapter 7 of Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/#bnn-ch7).

**Where it breaks.** Seeds change only the initialisation and the order of the batches, so their spread measures that part of the uncertainty and nothing else; two seeds trained on the same leaky split agree with each other and are wrong together. A seed ensemble is often underdispersive for the same reason, and its rank histogram ([chapter 9](#ev-ch9)) shows the U.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | How far a score moves between seeds | noun | `sign_test` (primitive) | sea surface temperature forecasts | seed-to-seed spread, judging a change of hyperparameter | new |
| 10.2 | A deep ensemble as a forecast | noun phrase | `crps` (primitive) | ensemble temperature forecasts | the seed ensemble, its CRPS and calibration | new |

(ev-part-5)=
## Part V · Physics

*Does the prediction obey the laws the real ocean does?*

**What it is.** Chapter 11 takes derivatives of a predicted field (vorticity, divergence, strain, geostrophic balance, the balance of potential vorticity) and shows why they have to be computed at a controlled resolution. Chapter 12 turns predicted temperature and salinity into density and checks that the water column is stable, with a sensible stratification and mixed layer. Chapter 13 closes the heat and volume budget of a basin and follows the drift of energy and potential vorticity over a long rollout. Chapter 14 releases virtual drifters into the predicted currents and checks where the water goes.

**The essence.** A small error can still break physics: derivatives amplify noise, an unstable column cannot persist, a budget that does not close drifts, and currents that look right can carry water to the wrong place. Each check sees a failure that the scores of Parts II to IV cannot.

**Objectives.** By the end of the part you can:

- compute kinematic diagnostics and balance residuals of a predicted field, after filtering to a resolution where they mean something;
- check density, stability and mixed-layer depth with TEOS-10;
- close a control-volume budget and measure drift over a rollout;
- score predicted currents by the trajectories, dispersion and transport barriers they produce.

(ev-ch11)=
### 11 · Gradients at a controlled resolution

**Level 2 · adjective.** Balanced, at a scale where the slope can be trusted.

**ELI5.** A map of sea level can look smooth to the eye and still be full of tiny wiggles. The currents come from the slope of the sea surface, and the spin of the water from the slope of the currents, so every wiggle gets bigger each time you take a slope. A forecast with an error too small to see in the sea level can have spins and currents that make no sense. So you check the slopes, but only after smoothing both maps the same way.

**What it is.** The first notebook computes the vorticity, divergence, strain and Okubo–Weiss parameter of a predicted current, and shows that a small amount of noise in the prediction becomes a large error in the vorticity. The second computes the geostrophic imbalance of the predicted sea level and currents and the residual of quasi-geostrophic balance, which a learned field need not respect. The third filters prediction and truth to the same resolution before every derivative, and shows which imbalances survive.

**The essence.** Each derivative multiplies the spectrum by $k^2$, so balance checks on a learned field mean something only at a resolution where the field is trustworthy; filter both fields the same way first.

**Objectives.** By the end of the chapter you can:

- compute vorticity, divergence, strain and Okubo–Weiss on a predicted field;
- compute the geostrophic imbalance and the QG balance residual;
- filter to a common resolution and say which imbalances are real.

**Symbols.** $\vect{u} = (u, v)$ is the horizontal current, $\eta$ the sea level, $f$ the Coriolis parameter and $g$ gravity. $\zeta$ is the relative vorticity, $\delta$ the divergence and $\sigma_n$, $\sigma_s$ the normal and shear strain. $q$ and $\psi$ are the QG potential vorticity and streamfunction, and $G_\ell$ a filter of width $\ell$.

**Key equations**

- Vorticity and divergence: $\zeta = \partial_{s_1} v - \partial_{s_2} u$ and $\delta = \partial_{s_1} u + \partial_{s_2} v$; Okubo–Weiss: $W = \sigma_n^2 + \sigma_s^2 - \zeta^2$
- What a derivative does to noise: $P_\zeta(k) \approx k^2 P_{\vect{u}}(k)$, so small-scale noise in $\vect{u}$ dominates $\zeta$
- Geostrophic imbalance: $\Vert f \hat{\vect{z}} \times \vect{u} + g \nabla \eta \Vert / \Vert f \vect{u} \Vert$, computed on $G_\ell * \vect{u}$ and $G_\ell * \eta$

**Under the hood.** [`velocity_gradient`](xref:api#diagnostix.kinematics.velocity_gradient), [`shear_vorticity`](xref:api#diagnostix.kinematics.shear_vorticity), [`curvature_vorticity`](xref:api#diagnostix.kinematics.curvature_vorticity), [`frontogenesis`](xref:api#diagnostix.kinematics.frontogenesis) and [`geostrophic_residual`](xref:api#diagnostix.kinematics.geostrophic_residual) in diagnostix, with gridax for the grid; [`geostrophic_imbalance`](xref:api#diagnostix.skill.geostrophic_imbalance), [`rms_divergence`](xref:api#diagnostix.skill.rms_divergence) and [`qg_balance_residual`](xref:api#diagnostix.skill.qg_balance_residual) as scores. `xrops.ocn` has `okubo_weiss`, `relative_vorticity` and `strain_magnitude` for xarray, and `functax.filter.gaussian_filter` filters both fields.

**Read more.** Section 7.4 of [the paper](https://doi.org/10.5194/egusphere-2026-7469), on gradient-based checks. Filters are [chapter 8 of Between the samples](https://jejjohnson.github.io/functax/tutorials/#fx-ch8).

**Where it breaks.** Filtering decides the answer: filter too little and every learned field looks unbalanced because of noise at the grid scale; filter too much and the imbalance of a field that really breaks geostrophy is smoothed away with it. Geostrophy itself fails near the equator, where $f$ goes to zero, and in strong curved flow, so an imbalance there is physics, not error. Report the filter width with every balance score, and compare against the imbalance of the truth at the same width.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 ★ | The spin of a predicted current | noun | `shear_vorticity` (primitive) | ocean eddies | vorticity, divergence, strain, Okubo–Weiss, noise under differentiation | new |
| 11.2 ★ | Is it balanced | adjective | `geostrophic_imbalance` (primitive) | ocean eddies | geostrophic imbalance, QG balance residual | new |
| 11.3 | Filter first | verb | `functax.filter.gaussian_filter` (primitive) | ocean eddies | a common filter width, which imbalances are real | new |

(ev-ch12)=
### 12 · Density and stratification

**Level 2 · adjective.** Stably stratified, with light water on top.

**ELI5.** Cold, salty water is heavy and sinks below warm, fresh water. In the real ocean the heavy water is almost always underneath. A forecast of temperature and salinity that puts heavy water on top of light water has predicted something that cannot last: the column would turn over at once. So checking which way up the water is catches forecasts that look close but are physically impossible.

**What it is.** The first notebook turns predicted temperature and salinity profiles into density with TEOS-10 and counts the levels where denser water sits on top. The second computes the buoyancy frequency and the mixed-layer depth of the predicted and the true profiles, and shows that they disagree more than the temperature error suggests.

**The essence.** Density is a nonlinear function of temperature and salinity, so small errors in both can add up to an inverted column; stability, stratification and mixed-layer depth are checks that a temperature score cannot replace.

**Objectives.** By the end of the chapter you can:

- compute in-situ density from temperature and salinity with TEOS-10;
- count density inversions in a predicted profile;
- compare buoyancy frequency and mixed-layer depth between a prediction and the truth.

**Symbols.** $S_A$ is absolute salinity, $\Theta$ conservative temperature, $p$ pressure and $\rho$ density. $z$ is depth, $\rho_0$ a reference density, $N^2$ the squared buoyancy frequency and $h$ the mixed-layer depth.

**Key equations**

- The equation of state: $\rho = \rho(S_A, \Theta, p)$, nonlinear in both $S_A$ and $\Theta$
- The squared buoyancy frequency: $N^2 = -\frac{g}{\rho_0} \partial_z \rho$, with $z$ upward; an inversion is $N^2 < 0$
- The mixed-layer depth: the shallowest $h$ where $\rho(h) - \rho(z_{\text{ref}})$ exceeds a threshold

**Under the hood.** `xrops.ocn.density_from_ts` computes TEOS-10 density through `gsw`; geophysix has only a linear equation of state so far, and its TEOS-10 is [geophysix#34](https://github.com/jejjohnson/geophysix/issues/34). [`density_inversion_fraction`](xref:api#diagnostix.skill.density_inversion_fraction), [`buoyancy_frequency_squared`](xref:api#diagnostix.columns.buoyancy_frequency_squared) and [`mixed_layer_depth`](xref:api#diagnostix.columns.mixed_layer_depth) are in diagnostix.

**Read more.** Section 7.4 of [the paper](https://doi.org/10.5194/egusphere-2026-7469), on density-based checks.

**Where it breaks.** Inversions are not always errors: the real ocean has small ones in convecting mixed layers, and measured profiles have them from sensor noise, so the inversion fraction of the truth has to be the reference, not zero. The mixed-layer depth is a threshold crossing, so it jumps between levels when the profile is nearly uniform; a forecast can be off by a whole level for a density error far smaller than the threshold.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | Which way up is the water | adjective | `density_inversion_fraction` (primitive) | ocean profiles | TEOS-10 density, density inversions | new |
| 12.2 | Stratification and the mixed layer | noun | `mixed_layer_depth` (primitive) | ocean profiles | $N^2$, mixed-layer depth | new |

(ev-ch13)=
### 13 · Budgets and drift

**Level 2 · adjective.** Conserving: what goes in is what comes out.

**ELI5.** A bath fills from the tap and empties down the drain. If the water level rises faster than the tap can explain, something is wrong. The sea has the same bookkeeping for heat and water: what comes in at the edges and the surface must equal what builds up inside. A learned model that gets each day roughly right can still leak a little heat every day, and after a year of running on its own that little leak is a big error.

**What it is.** The first notebook defines a control volume in a wind-driven gyre, computes the heat and volume budget term by term (the change inside, the flux through the boundary and the source), and maps the residual of each cell. The second runs an emulator for a long rollout and follows the drift of its total energy and of potential vorticity along trajectories against the model it imitates.

**The essence.** A budget is a law the prediction must obey whatever its error; its residual points to where heat or water is created or lost, and its drift over a long rollout shows errors that a one-step score never will.

**Objectives.** By the end of the chapter you can:

- set up a control volume and compute its budget term by term;
- map the residual of the budget cell by cell;
- measure the drift of energy and potential vorticity over a rollout.

**Symbols.** $V$ is a control volume with boundary $\partial V$ and outward normal $\vect{n}$. $q$ is a conserved quantity, $Q$ a source, and $R$ the residual. $E(t)$ is the total energy at time $t$.

**Key equations**

- The budget: $\frac{\mathrm{d}}{\mathrm{d}t} \int_V q \mathrm{d}A + \oint_{\partial V} q \vect{u} \cdot \vect{n} \mathrm{d}l = \int_V Q \mathrm{d}A + R$, and $R = 0$ for a field that conserves $q$
- The residual of each cell: the same balance per unit area, from the fluxes through its four faces
- Drift: $(E(t) - E(0)) / E(0)$, compared with the model's own drift over the same run

**Under the hood.** [`ControlVolume`](xref:api#diagnostix.budgets.ControlVolume), [`budget`](xref:api#diagnostix.budgets.budget) (returning a [`Budget`](xref:api#diagnostix.budgets.Budget)), [`boundary_flux`](xref:api#diagnostix.budgets.boundary_flux), [`region_integral`](xref:api#diagnostix.budgets.region_integral) and [`cell_residual`](xref:api#diagnostix.budgets.cell_residual) in diagnostix, on a gridax grid; [`pv_drift`](xref:api#diagnostix.skill.pv_drift) for the drift of potential vorticity; sesmax runs the gyre.

**Read more.** Section 7.4 of [the paper](https://doi.org/10.5194/egusphere-2026-7469), on integral checks and drift. The gyre is in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/).

**Where it breaks.** A budget computed with different discrete operators from those of the model does not close even for the model itself: the residual of the truth is not zero, and it can be larger than the emulator's. Compute the budget of the reference with the same operators and compare residuals, not each against zero. Saved output brings a second trap: snapshots spaced far apart turn the tendency into a coarse difference, and the residual then measures the sampling, not the model.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | Does the heat add up | adjective | `budget` (primitive) | wind-driven gyre | control volumes, boundary fluxes, the residual of each cell | new |
| 13.2 | A leak over a long run | adjective | `pv_drift` (primitive) | ocean eddies | energy drift, PV drift along trajectories | new |

(ev-ch14)=
### 14 · Lagrangian checks

**Level 2 · adverb.** By following the water.

**ELI5.** Drop a rubber duck in the sea and follow it. Two maps of the currents can look almost the same, yet ducks dropped in each end up in very different places after a week, because small differences in the currents add up along the way. Following ducks tells you whether a forecast moves the water, and whatever is in it, to the right places.

**What it is.** The first notebook advects virtual drifters in the predicted and the true currents from the same starting points, measures their separation over time and scores each trajectory against the observed one. The second computes the absolute and pair dispersion of the drifters, which say how fast the predicted currents spread a patch of water. The third computes finite-time Lyapunov exponents, whose ridges are the barriers to transport, and the connectivity between regions, and compares both between prediction and truth.

**The essence.** Errors in the currents add up along the path of the water; scoring trajectories, dispersion and transport barriers tests the currents as a whole, which an Eulerian score at fixed points does not.

**Objectives.** By the end of the chapter you can:

- advect drifters in predicted currents and score their separation and skill;
- compute absolute and pair dispersion;
- compute FTLE fields and connectivity, and compare them between two flows.

**Symbols.** $\vect{X}(t)$ is a particle position and $\vect{X}^{\text{obs}}(t)$ an observed drifter. $d(t)$ is their separation and $\ell(t)$ the length of the observed path. $\Phi$ is the flow map over a time $T$ and $\mat{C}$ its Cauchy–Green tensor.

**Key equations**

- Advection: $\mathrm{d}\vect{X}/\mathrm{d}t = \vect{u}(\vect{X}, t)$, and the separation $d(t) = \Vert \vect{X}(t) - \vect{X}^{\text{obs}}(t) \Vert$
- Dispersion: $A^2(t) = \langle \Vert \vect{X}(t) - \vect{X}(0) \Vert^2 \rangle$ for single particles and $D^2(t) = \langle \Vert \vect{X}_1(t) - \vect{X}_2(t) \Vert^2 \rangle$ for pairs
- The FTLE: $\sigma_T = \frac{1}{\vert T \vert} \ln \sqrt{\lambda_{\max}(\mat{C})}$, with $\mat{C} = \nabla \Phi^\top \nabla \Phi$

**Under the hood.** tracerax advects the particles (`tracerax.advect.integrate` with `Deterministic` or `DeterministicSphere`) and computes `tracerax.analysis.ftle`, `connectivity` and `visited_connectivity`. [`separation`](xref:api#diagnostix.trajectories.separation), [`cumulative_separation`](xref:api#diagnostix.trajectories.cumulative_separation), [`trajectory_skill`](xref:api#diagnostix.trajectories.trajectory_skill), [`absolute_dispersion`](xref:api#diagnostix.trajectories.absolute_dispersion) and [`pair_dispersion`](xref:api#diagnostix.trajectories.pair_dispersion) are in diagnostix.

**Read more.** Section 7.3 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on the Eulerian and Lagrangian frames, [LaCasce (2008)](https://doi.org/10.1016/j.pocean.2008.02.002) on Lagrangian statistics, and [Haller (2015)](https://doi.org/10.1146/annurev-fluid-010313-141322) on coherent structures.

**Where it breaks.** Separation grows exponentially in a chaotic flow whatever the model, so after a few days every trajectory is far from the truth and the separation score only measures time; score trajectories over a horizon shorter than the Lyapunov time, and use dispersion and connectivity, which are statistics, beyond it. Surface drifters also feel wind and waves that a model's currents do not contain, so even a perfect current scores imperfectly against real drifters.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 ★ | Follow the water | adverb | `trajectory_skill` (primitive) | surface drifters | virtual drifters, separation, trajectory skill | new |
| 14.2 | How fast a patch spreads | noun | `pair_dispersion` (primitive) | surface drifters | absolute and pair dispersion | new |
| 14.3 | Barriers and pathways | noun | `tracerax.analysis.ftle` (primitive) | ocean eddies | FTLE ridges, connectivity between regions | new |

(ev-part-6)=
## Part VI · Events

*Did the forecast see the heatwave, and how well did it draw it?*

**What it is.** Chapter 15 defines two kinds of event objectively: marine heatwaves as long stretches above a seasonal percentile, and eddies as labelled cores of rotation. Chapter 16 scores detection with a contingency table and the scores built on it. Chapter 17 matches predicted and true events one to one and scores their overlap, position, strength, duration and onset.

**The essence.** Many uses of a forecast are about discrete events, not fields; define the event the same way in prediction and truth, then score whether it was detected and how well its properties were drawn.

**Objectives.** By the end of the part you can:

- define marine heatwaves and eddies by an explicit, physical rule;
- score detection with POD, FAR, CSI, ETS and frequency bias;
- match events and score their properties.

(ev-ch15)=
### 15 · Defining an event

**Level 2 · noun.** An event, as a rule applied to a field.

**ELI5.** Before you can grade a heatwave forecast, you need a rule for what counts as a heatwave. "Very warm" is not enough. A good rule says warmer than nine in ten days at that time of year, for at least five days in a row. You apply exactly the same rule to the forecast and to what really happened, and only then compare.

**What it is.** The first notebook computes a seasonally varying 90th percentile of temperature from the training years, finds the stretches of at least five days above it, merges stretches separated by short gaps, and lists each event with its start, end, peak and mean intensity. The second finds eddies as connected cores where rotation beats strain in the Okubo–Weiss parameter, labels them, and lists each with its centre, area and strength.

**The essence.** An event is a rule applied to a field; the same rule, with thresholds fixed from training data, must define the events in the prediction and in the truth.

**Objectives.** By the end of the chapter you can:

- compute a percentile climatology and detect marine heatwaves with a minimum duration;
- detect eddies as labelled objects;
- list events with their properties, ready for scoring.

**Symbols.** $c_{90}(d)$ is the 90th percentile of temperature on day of year $d$ and $c(d)$ its mean. $D_{\min}$ is the minimum duration and $D_{\text{gap}}$ the longest gap that is merged. $W$ is the Okubo–Weiss parameter and $\sigma_W$ its standard deviation.

**Key equations**

- A heatwave day: $x_t > c_{90}(d(t))$, and an event is a run of at least $D_{\min}$ such days, with gaps of at most $D_{\text{gap}}$ merged
- The intensity of an event: $i_t = x_t - c(d(t))$, with its peak and mean over the event
- An eddy core: a connected region where $W < -\gamma \sigma_W$ for a chosen $\gamma > 0$

**Under the hood.** [`climatology`](xref:api#diagnostix.climate.climatology) gives $c(d)$, but not a percentile, and nothing in the stack enforces a minimum duration or merges gaps; that is the ⚒ of 15.1. pyrox-xtreme's `decluster_runs` finds runs above a threshold and is part of it. For eddies, `xrops.ocn.okubo_weiss` gives $W$, and `geoops.measure.LabelConnectedComponents` and `RegionProps` label the cores and measure them.

**Read more.** Section 7.5 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on event definition, [Hobday et al. (2016)](https://doi.org/10.1016/j.pocean.2015.12.014) for the definition of a marine heatwave, and [Chelton et al. (2011)](https://doi.org/10.1016/j.pocean.2011.01.002) for eddies by closed contours of sea level. Thresholds and clusters for extremes are [chapter 3 of Extremes and events](https://jejjohnson.github.io/pyrox/extremes-and-events/#xev-ch3).

**Where it breaks.** The thresholds decide the events. Compute the percentile on all years and the test years leak into the definition ([chapter 1](#ev-ch1)); compute it with a trend left in and the late years are one long heatwave. A forecast that is a little too cold everywhere misses events that it forecast in shape, because it never crosses the threshold, so its detection scores blame it for a bias that a separate bias correction would fix.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 ★ | What counts as a heatwave | noun | — | marine heatwaves | percentile climatology, minimum duration, merged gaps | new ⚒ |
| 15.2 | Eddies as objects | noun | `xrops.ocn.okubo_weiss` (primitive) | ocean eddies | Okubo–Weiss cores, connected components, region properties | new |

(ev-ch16)=
### 16 · Detection scores

**Level 2 · verb.** Count hits, misses and false alarms.

**ELI5.** For each day, the forecast either said "heatwave" or not, and there either was one or not. That gives four boxes: caught it, false alarm, missed it, and correctly quiet. Most days are quiet, so a forecaster who always says "no heatwave" is right almost every day and is still useless. Good scores ignore the easy quiet days.

**What it is.** The first notebook builds the contingency table of heatwave days in a forecast against the truth, and computes the probability of detection, the false alarm ratio, the critical success index, the equitable threat score and the frequency bias. The second shows that accuracy is high for a forecast that never predicts a heatwave, and compares the scores that keep their meaning for rare events (Heidke, Peirce and the odds ratio).

**The essence.** For rare events, the correct negatives swamp the table; use scores that leave them out, or that subtract what chance would score.

**Objectives.** By the end of the chapter you can:

- build a contingency table from two event masks;
- compute and read POD, FAR, CSI, ETS and frequency bias;
- say why accuracy misleads for rare events, and pick a score that does not.

**Symbols.** $a$, $b$, $c$, $d$ are hits, false alarms, misses and correct negatives, and $n = a + b + c + d$. $a_r$ is the number of hits a random forecast with the same frequency would score.

**Key equations**

- Detection and false alarms: $\mathrm{POD} = a/(a + c)$, $\mathrm{FAR} = b/(a + b)$, frequency bias $= (a + b)/(a + c)$
- The critical success index: $\mathrm{CSI} = a/(a + b + c)$, which ignores $d$
- The equitable threat score: $\mathrm{ETS} = (a - a_r)/(a + b + c - a_r)$, with $a_r = (a + b)(a + c)/n$

**Under the hood.** [`contingency_table`](xref:api#diagnostix.skill.contingency_table) returns a [`ContingencyTable`](xref:api#diagnostix.skill.ContingencyTable), and [`probability_of_detection`](xref:api#diagnostix.skill.probability_of_detection), [`false_alarm_ratio`](xref:api#diagnostix.skill.false_alarm_ratio), [`critical_success_index`](xref:api#diagnostix.skill.critical_success_index), [`equitable_threat_score`](xref:api#diagnostix.skill.equitable_threat_score), [`frequency_bias`](xref:api#diagnostix.skill.frequency_bias), [`accuracy`](xref:api#diagnostix.skill.accuracy), [`heidke_skill_score`](xref:api#diagnostix.skill.heidke_skill_score), [`peirce_skill_score`](xref:api#diagnostix.skill.peirce_skill_score) and [`odds_ratio_skill_score`](xref:api#diagnostix.skill.odds_ratio_skill_score) read it. [`multicategory_table`](xref:api#diagnostix.skill.multicategory_table) and [`gerrity_score`](xref:api#diagnostix.skill.gerrity_score) handle categories such as heatwave severity.

**Read more.** Section 7.5 of [the paper](https://doi.org/10.5194/egusphere-2026-7469), on skill scores for events.

**Where it breaks.** Every one of these scores can be raised by forecasting the event more often: POD rises with more forecasts, and CSI rewards a forecast biased towards the event when events are rare. Report the frequency bias next to any of them, and compare forecasts at the same bias. Counted day by day, a heatwave forecast one day late loses two days at its ends; the table does not know that the event was caught, which is why [chapter 17](#ev-ch17) matches events instead.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 ★ | Four boxes | verb | `contingency_table` (setup) | marine heatwaves | contingency table, POD, FAR, CSI, ETS, frequency bias | new |
| 16.2 | Why accuracy lies for rare events | verb | `heidke_skill_score` (primitive) | marine heatwaves | Heidke, Peirce, odds ratio | new |

(ev-ch17)=
### 17 · Object properties

**Level 2 · verb.** Match the events, then score each property.

**ELI5.** Catching a heatwave is not the whole story. Was it as hot as the real one? Did it start on the right day and last as long? Was the warm patch in the right place and the right size? To answer, you first pair each forecast heatwave with the real one it stands for, then compare them, property by property.

**What it is.** The first notebook matches predicted and true eddies by the overlap of their areas, and scores the matched pairs, the missed eddies and the invented ones. The second compares each matched pair by the distance between their centres, the difference of their intensities, and for heatwaves the error of their onset and duration.

**The essence.** Match events one to one first, then score each property of the matched pairs; detection alone says nothing about whether the event was drawn well.

**Objectives.** By the end of the chapter you can:

- match predicted and true objects by intersection over union;
- score the matched, missed and invented objects;
- compute errors of position, intensity, onset and duration.

**Symbols.** $A$ and $B$ are a predicted and a true object, as sets of cells or days. $\vect{c}_A$ is the centre of $A$, $I_A$ its intensity, $t^{0}_A$ its onset and $D_A$ its duration.

**Key equations**

- The overlap: $\mathrm{IoU}(A, B) = \vert A \cap B \vert / \vert A \cup B \vert$, and $A$ matches $B$ when it exceeds a threshold
- Position and strength: $\Vert \vect{c}_A - \vect{c}_B \Vert$ and $I_A - I_B$
- Timing: the onset error $t^{0}_A - t^{0}_B$ and the duration error $D_A - D_B$

**Under the hood.** `xrops.metrics` has `match_instances` and `InstanceMatcher`, `mask_iou_matrix`, `instance_f1_at_iou`, `average_precision_matched` and `centroid_displacement`. The onset and duration of events in time are the ⚒ of 17.2, and come with the heatwave detector of 15.1.

**Read more.** Section 7.5 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on property errors, and [Davis et al. (2006)](https://doi.org/10.1175/MWR3145.1) on object-based verification.

**Where it breaks.** Matching decides everything after it. With a high overlap threshold a slightly displaced eddy counts as one miss and one false alarm, the double penalty again; with a low one, a large predicted blob matches several small true eddies at once. Property errors exist only for matched pairs, so a forecast that matches few events can show excellent property errors on the easy ones it caught; report them beside the share matched.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 17.1 ★ | Pair them up | verb | `xrops.metrics.match_instances` (primitive) | ocean eddies | matching by IoU, matched, missed and invented objects | new |
| 17.2 | Right place, right strength, right time | verb | — | marine heatwaves | centroid, intensity, onset and duration errors | new ⚒ |

(ev-part-7)=
## Part VII · Is the difference real?

*Is one model really better, and better against what?*

**What it is.** Chapter 18 tests whether one model beats another: it counts the independent cases in an autocorrelated record, applies the Diebold–Mariano and sign tests, and corrects for testing many regions at once. Chapter 19 scores against observations rather than a model: it reads a gridded forecast where the observations were taken, and estimates the error of three sources without knowing the truth.

**The essence.** A difference in score is evidence only once its noise is known, and a score against a model is only as good as the model; independent observations, read through an explicit observation operator, are the final reference.

**Objectives.** By the end of the part you can:

- compute an effective sample size and test the difference of two forecasts;
- adjust for many tests;
- score a gridded product against point observations, and estimate the error of each of three sources.

(ev-ch18)=
### 18 · Significance

**Level 2 · verb.** Test whether a difference is real.

**ELI5.** Two forecasters are compared over a hundred days and one wins by a little. Is she better, or lucky? If the hundred days were really ten heatwaves of ten days each, there were only about ten separate chances to differ, not a hundred. And if you compare them in fifty regions, one region will show a big difference by luck alone.

**What it is.** The first notebook computes the effective sample size of an autocorrelated series of errors and shows how far it falls below the number of days. The second compares two forecasts case by case with the Diebold–Mariano test, which accounts for autocorrelation, and with a sign test drawn as a random walk. The third tests many regions at once and adjusts the p-values for the false discovery rate.

**The essence.** Autocorrelation shrinks the number of independent cases and many tests multiply the chances of a fluke; both must be accounted for before a difference is called real.

**Objectives.** By the end of the chapter you can:

- compute an effective sample size from the lag-one autocorrelation;
- test whether two forecasts differ with Diebold–Mariano and sign tests;
- adjust a family of p-values for many tests.

**Symbols.** $N$ is the number of cases and $N_{\text{eff}}$ the effective number. $r_1$ is the lag-one autocorrelation. $L$ is a loss, $d_t$ the loss difference of two forecasts at case $t$, and $\hat{V}$ an estimate of the variance of $\bar{d}$. $q$ is the target false discovery rate over $m$ tests.

**Key equations**

- The effective sample size of an AR(1) series: $N_{\text{eff}} = N (1 - r_1)/(1 + r_1)$
- The Diebold–Mariano statistic: $\mathrm{DM} = \bar{d} / \sqrt{\hat{V}(\bar{d})}$, with $d_t = L(e^{A}_t) - L(e^{B}_t)$ and $\hat{V}$ allowing for autocorrelation
- Benjamini–Hochberg: sort the p-values and reject the $i$ smallest, for the largest $i$ with $p_{(i)} \leq i q / m$

**Under the hood.** [`effective_sample_size`](xref:api#diagnostix.skill.effective_sample_size), [`diebold_mariano`](xref:api#diagnostix.skill.diebold_mariano), [`sign_test`](xref:api#diagnostix.skill.sign_test), [`halfwidth_test`](xref:api#diagnostix.skill.halfwidth_test), [`correlation_test`](xref:api#diagnostix.skill.correlation_test) and [`adjust_pvalues`](xref:api#diagnostix.skill.adjust_pvalues). diagnostix returns statistics and degrees of freedom; turning them into p-values with SciPy is the caller's choice.

**Read more.** [Diebold and Mariano (1995)](https://doi.org/10.1080/07350015.1995.10524599), [DelSole and Tippett (2014)](https://doi.org/10.1175/MWR-D-14-00045.1) on comparing forecast skill, @Bretherton_1999 on the effective number of samples, and [Benjamini and Hochberg (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).

**Where it breaks.** The AR(1) correction underestimates the memory of a series with long, slow variations, such as a record that spans El Niño and La Niña, so the test is still overconfident. And the Diebold–Mariano test asks whether the expected losses differ, under the loss chosen; two forecasts can differ significantly in RMSE and not at all in CRPS, so the loss is part of the claim.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 18.1 ★ | How many separate chances | noun | `effective_sample_size` (primitive) | sea surface temperature forecasts | autocorrelation, effective sample size | new |
| 18.2 ★ | Better, or lucky? | verb | `diebold_mariano` (primitive) | sea surface temperature forecasts | Diebold–Mariano, sign test as a random walk | new |
| 18.3 | Many regions, many tests | verb | `adjust_pvalues` (primitive) | sea surface temperature forecasts | false discovery rate, adjusted p-values | new |

(ev-ch19)=
### 19 · Scoring against observations

**Level 2 · adverb.** Against observations, read where they were taken.

**ELI5.** Grading a forecast against a computer model of the sea only tells you how much it agrees with that model, which has its own mistakes. The real sea is only known where someone measured it: along a satellite's path, at a float, at a buoy. So you check the forecast at exactly those places and times. And if three different instruments measure the same thing, you can even work out how wrong each one is without knowing the true answer.

**What it is.** The first notebook reads a gridded forecast at the places and times of along-track altimetry and of Argo profiles, using an explicit observation operator, and scores it there against observations that were not used to make it. The second takes wind speed from a buoy, a scatterometer and a model at the same places, and estimates the error variance of each from their covariances alone.

**The essence.** Against observations, the observation operator is part of the score: say how the forecast was read at each observation, which observations were held out, and how the observation error was treated.

**Objectives.** By the end of the chapter you can:

- write the observation operator that reads a gridded forecast at point observations;
- score a forecast against held-out observations;
- estimate the error of each of three collocated sources.

**Symbols.** $\mathcal{H}$ is the observation operator and $y_j$ observation $j$ at $(\vect{s}_j, t_j)$. $x$, $y$, $z$ are three measurements of one signal with errors $\epsilon_x$, $\epsilon_y$, $\epsilon_z$, and $C_{xy}$ is a covariance.

**Key equations**

- The forecast at the observations: $\hat{y}_j = \mathcal{H}(\hat{x})_j$, interpolated in space and time to $(\vect{s}_j, t_j)$, then scored against $y_j$
- Triple collocation, for independent errors: $\sigma_{\epsilon_x}^2 = C_{xx} - C_{xy} C_{xz} / C_{yz}$
- The same for $y$ and $z$, by symmetry

**Under the hood.** `xrops.ocn.calculate_ssh_alongtrack` reads a map along tracks, and functax interpolates a field to points; any score of [`diagnostix.skill`](xref:api#diagnostix.skill.rmse) then compares them. [`triple_collocation`](xref:api#diagnostix.skill.triple_collocation) returns a [`TripleCollocation`](xref:api#diagnostix.skill.TripleCollocation) with each source's error variance, sensitivity and signal share.

**Read more.** Section 8.4 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on evaluation against independent observations, and [Stoffelen (1998)](https://doi.org/10.1029/97JC03180) on triple collocation. Observation operators are [chapter 2 of Correct the forecast](https://jejjohnson.github.io/vardax/notebooks/tutorials/#da-ch2).

**Where it breaks.** An observation is a point and a forecast cell is an area, so the observation sees small scales the forecast cannot represent, and their mismatch is counted as forecast error; the score against observations has a floor that no forecast can beat. Triple collocation assumes the three errors are independent, and a model that assimilated the buoy, or a scatterometer calibrated against the model, breaks that and makes both look better than they are.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 19.1 ★ | Read the forecast where it was measured | adverb | `xrops.ocn.calculate_ssh_alongtrack` (primitive) | sea surface height maps | the observation operator, along-track and Argo collocation, held-out data | new |
| 19.2 | Three sources, no truth | adverb | `triple_collocation` (primitive) | wind speed from three sources | triple collocation, error variance without a reference | new |

(ev-part-8)=
## Part VIII · Benchmarks

*How do you compare methods so that the comparison means something?*

**What it is.** Chapter 20 builds a benchmark from a task, its references and a prescribed set of scores, runs it with pipekit-evaluate, records each report with what made it, and shows how a single score gets gamed.

**The essence.** A benchmark is a protocol: fixed data, fixed splits, a fixed set of scores and a record of every run; a leaderboard on one score invites methods that win on that score and nothing else.

**Objectives.** By the end of the part you can:

- set up a benchmark task with its references and scorers;
- produce reports that can be traced to their data, code and configuration;
- design a set of scores that is hard to game.

(ev-ch20)=
### 20 · A benchmark is a protocol

**Level 2 · noun phrase.** The benchmark: data, splits, scores and a record, all fixed.

**ELI5.** A race is fair only if everyone runs the same course, starts at the same line and is timed the same way. A benchmark is that for models: the same data, the same test, the same scores, written down so anyone can rerun it. And if the prize goes to the fastest runner over one short stretch only, runners will train for that stretch and nothing else.

**What it is.** The first notebook writes a benchmark task with pipekit-evaluate: the data, the reference rule, a set of methods from persistence to a learned map, and scorers tagged by what they measure (point-wise, probabilistic, spectral, structural, detection or physical). The second produces the evaluation reports, with the content hash that ties each to its data and configuration, diffs two runs, and ranks the methods. The third tunes a method to one score and shows the other scores of the set getting worse.

**The essence.** Fix the data, the splits and a set of scores that covers every lens before anyone submits, and record every run; then progress on the benchmark is progress on the problem.

**Objectives.** By the end of the chapter you can:

- define a benchmark task, its references and its tagged scorers;
- run it, diff two reports and rank the methods;
- show metric hacking on one score, and choose a set of scores that resists it.

**Symbols.** $\mathcal{K}$ is the set of scorers and $\mathcal{M}_k$ the names of the values scorer $k$ returns. $s_{k,m}$ is one value and $\tau_k$ the tags of scorer $k$ (its unit, lens and stages).

**Key equations**

- A report: $\mathcal{R}(\hat{x}, x) = \{ (k, m, s_{k,m}(\hat{x}, x), \tau_k) : k \in \mathcal{K}, m \in \mathcal{M}_k \}$
- Provenance: the content hash of a report covers its entries, the model, the dataset and the configuration, and not the time it was made
- A ranking: methods sorted by one value $s_{k,m}$, with every other value kept beside it

**Under the hood.** pipekit-evaluate's `Task`, `Benchmark`, `MetricScorer`, `ReferenceRule`, `EvaluationReport` (with `filter`, `diff`, `content_hash` and `rank`) and `tags_of`; the scorers wrap `xrops.metrics` operators and [`diagnostix.skill`](xref:api#diagnostix.skill.rmse) functions. The [pipekit-evaluate quickstart](https://jejjohnson.github.io/pipekit/quickstart-evaluate/) works the same ladder for a methane source.

**Read more.** Section 8 of [the paper](https://doi.org/10.5194/egusphere-2026-7469) on benchmark design, logistics and metric hacking, and [Rasp et al. (2020)](https://doi.org/10.1029/2020MS002203) for WeatherBench.

**Where it breaks.** A benchmark whose test set is public is tuned to over many submissions, and its scores drift up without any method improving on new data; only a blind test set stops that. A content hash proves which data was scored, not that the data was independent of the method: a pretrained network that saw the test years gets an honestly hashed report of a score it should not have.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 20.1 ★ | Task, references and scorers | noun phrase | `pipekit_evaluate.Benchmark` (model) | sea surface height maps | pipekit-evaluate's ladder, tagged scorers | new |
| 20.2 | Reports you can trace | noun | `pipekit_evaluate.EvaluationReport` (structure) | sea surface height maps | content hash, diff, rank | new |
| 20.3 | Optimise one score, watch the rest | verb | — | sea surface height maps | metric hacking, a set of scores that covers every lens | new |

(ev-part-9)=
## Part IX · Capstones

*Put it all together on two real products.*

**What it is.** Chapter 21 scores a map of sea level, made by optimal interpolation and by a neural field, the way an ocean data challenge does and then further. Chapter 22 scores a learned ocean emulator over a long rollout, against the model it imitates.

**The essence.** A real evaluation uses most of the lenses at once, each answering a different question, and reports where the new method loses as well as where it wins.

**Objectives.** By the end of the part you can:

- run a full evaluation of a map product and of an emulator;
- choose the scores that matter for each, and report them together.

(ev-ch21)=
### 21 · Score an SSH map, OceanBench-style

**Level 1 · sentence.** Two sea-level maps, graded properly.

**ELI5.** Two people drew a map of the sea surface from the same satellite tracks: one with the trusted method, one with a neural network. Now grade them properly. Check the average error, how small a swirl each gets right, whether the currents they imply are balanced, and whether the swirls are in the right places. Then say plainly which is better at what.

**What it is.** The notebook maps sea level from along-track altimetry in a simulated ocean with optimal interpolation and with a neural field, scores both against the model and against held-out tracks, computes their PSD scores and effective resolutions, checks the geostrophic balance of the currents they imply, matches their eddies, and tests whether the differences are significant.

**The essence.** The ocean data challenges report an RMSE score and an effective resolution; add balance, eddies and significance, and the comparison says what each map is good for.

**Objectives.** By the end of the chapter you can:

- evaluate a sea-level map the way the ocean data challenges do;
- extend the evaluation with physics, events and significance;
- write a fair comparison of two mapping methods.

**Symbols.** As in chapters 3, 6, 11, 17 and 18.

**Key equations**

- The data-challenge RMSE score: $1 - \mathrm{RMSE}(\hat{\eta}, \eta) / \mathrm{RMS}(\eta)$
- The effective resolution $\lambda_r$ from the PSD score, as in [chapter 6](#ev-ch6)
- The geostrophic currents of a map: $\vect{u}_g = \frac{g}{f} \hat{\vect{z}} \times \nabla \eta$, and their imbalance against the truth's

**Under the hood.** [`rmse_skill`](xref:api#diagnostix.skill.rmse_skill), [`psd_score`](xref:api#diagnostix.skill.psd_score), [`resolved_scale`](xref:api#diagnostix.skill.resolved_scale), [`geostrophic_imbalance`](xref:api#diagnostix.skill.geostrophic_imbalance) and [`diebold_mariano`](xref:api#diagnostix.skill.diebold_mariano); `xrops.metrics` for the along-track and object scores; pipekit-evaluate to collect the report. The neural field is from geonnax.

**Read more.** The same map is built in [chapter 16 of Functions in, functions out](https://jejjohnson.github.io/geonnax/tutorials/#nf-ch16), and the OceanBench work is described in section 8.4 of [the paper](https://doi.org/10.5194/egusphere-2026-7469).

**Where it breaks.** In a simulated ocean the truth is known everywhere, so the scores against the model are exact; against real altimetry the held-out tracks are the only truth, and they are noisy and miss the smallest scales. A method can win in the simulation and lose on real data because the simulation had no instrument noise, no errors in the tidal and atmospheric corrections, and no unresolved small scales.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 21.1 ★ | Two maps, graded properly | sentence | `diebold_mariano` (primitive) | sea surface height maps | RMSE score, effective resolution, balance, eddies, significance | new |

(ev-ch22)=
### 22 · Score an emulator

**Level 1 · sentence.** An emulator, graded over a season on its own.

**ELI5.** A learned model of the ocean that is quick to run is useful only if it keeps behaving like an ocean when it runs on its own for months. Its first few days may look perfect, and then its swirls slowly fade, or its heat slowly leaks away, or its eddies stop moving. You grade it over the whole run, on the things a real ocean must keep doing.

**What it is.** The notebook runs a learned emulator of a quasi-geostrophic ocean for a long rollout, and scores it against the model it imitates: its skill against lead time and its horizon, its energy spectrum and spectral slope as the run goes on, the drift of its energy and potential vorticity, its eddies as objects and their lifetimes, and the dispersion of particles in its currents.

**The essence.** An emulator is judged by its statistics over a long run and by the laws it keeps, not by its first step: a forecast skill that ends at the horizon, and a climate that should not drift.

**Objectives.** By the end of the chapter you can:

- find an emulator's horizon against its baselines;
- track its spectrum, energy and potential vorticity over a long run;
- compare its eddies and transport with the model's.

**Symbols.** As in chapters 5, 7, 13, 14 and 15.

**Key equations**

- The horizon $\tau^\star$ from the skill against the best baseline, as in [chapter 7](#ev-ch7)
- The spectrum ratio over the run: $P_{\hat{x}_t}(k) / P_{x_t}(k)$ at each time $t$
- Energy drift: $(E(t) - E(0))/E(0)$ for the emulator beside the model's own

**Under the hood.** [`isotropic_spectrum`](xref:api#diagnostix.spectra.isotropic_spectrum), [`spectral_slope`](xref:api#diagnostix.spectra.spectral_slope), [`pv_drift`](xref:api#diagnostix.skill.pv_drift), [`qg_balance_residual`](xref:api#diagnostix.skill.qg_balance_residual) and [`pair_dispersion`](xref:api#diagnostix.trajectories.pair_dispersion); `xrops.metrics.SkillByLeadTime`; geoops for eddy labelling and tracerax for particles. sesmax runs the reference model and geonnax provides the emulator.

**Read more.** The emulator is built in the geonnax series, [Functions in, functions out](https://jejjohnson.github.io/geonnax/tutorials/), and the reference model in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/).

**Where it breaks.** Past the horizon the emulator and the model are two independent realisations of the same flow, so point-wise scores reach a plateau set by the variance of the flow and say nothing more; from there on only statistics (spectra, drift, eddy census, dispersion) compare them. An emulator whose energy is damped can look stable and skilful for a long time, because a quiet ocean is easy to forecast and hard to fault point by point.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 22.1 ★ | A season on its own | sentence | `pv_drift` (primitive) | ocean eddies | horizon, spectra over time, energy and PV drift, eddies, dispersion | new |

## What this page leaves out

Some subjects are close to this one and are taught elsewhere, or not yet.

- How the predictions are made: maps in [Between the samples](https://jejjohnson.github.io/functax/tutorials/) and [Functions in, functions out](https://jejjohnson.github.io/geonnax/tutorials/), uncertainty in [Know when you're guessing](https://jejjohnson.github.io/pyrox/neural-network-uncertainty/), assimilation in [Correct the forecast](https://jejjohnson.github.io/vardax/notebooks/tutorials/), and the ocean models in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/).
- Return levels, extreme-value fits and their checks are in [Extremes and events](https://jejjohnson.github.io/pyrox/extremes-and-events/) ([chapter 18](https://jejjohnson.github.io/pyrox/extremes-and-events/#xev-ch18) checks a fitted model).
- Eddy detection by closed contours of sea level, as in Chelton et al. (2011), is not in the stack yet; chapter 15 uses Okubo–Weiss cores instead.
- The bootstrap is not taught: where it belongs in the stack is still an open decision.
- Three-dimensional subsurface benchmarks and biogeochemical variables, which the paper lists as gaps of today's benchmarks, are not covered.
- Running a benchmark at scale (containers, storage, orchestration) is pipekit's and geobench's subject, not this series'.

(ev-build-list)=
## What has to be built first

Three notebooks carry a ⚒; two of them are on the core path. Each one has an issue.

| For | What is missing | Issue |
| --- | --- | --- |
| 1.2 | train, validation and test splits by blocks of time and by region, with a gap, and statistics fitted on the training part only | [pipekit#472](https://github.com/jejjohnson/pipekit/issues/472) |
| 15.1, 17.2 | a marine-heatwave detector: a percentile climatology, runs above it with a minimum duration and merged gaps, and the onset, duration and intensity of each event | [diagnostix#123](https://github.com/jejjohnson/diagnostix/issues/123) |

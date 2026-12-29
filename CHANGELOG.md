# Changelog

## [0.0.17](https://github.com/jejjohnson/diagnostix/compare/v0.0.16...v0.0.17) (2026-12-29)


### Bug Fixes

* **skill:** right sign of t for a perfect correlation, nan without samples ([#135](https://github.com/jejjohnson/diagnostix/issues/135)) ([cf1eeeb](https://github.com/jejjohnson/diagnostix/commit/cf1eeeb60994fcd362ad3d53e4cc04866000595b))

## [0.0.16](https://github.com/jejjohnson/diagnostix/compare/v0.0.15...v0.0.16) (2026-12-26)


### Bug Fixes

* **deps:** gridax v0.4.11, geophysix v0.0.16, functax v0.0.23 and pipekit at pipekit-array-v0.3.6 ([#133](https://github.com/jejjohnson/diagnostix/issues/133)) ([de51c0a](https://github.com/jejjohnson/diagnostix/commit/de51c0a3a54b6bf1c74bb8be398d030e15de6946))

## [0.0.15](https://github.com/jejjohnson/diagnostix/compare/v0.0.14...v0.0.15) (2026-12-25)


### Features

* **climate:** add percentile climatologies and the events of a series ([#132](https://github.com/jejjohnson/diagnostix/issues/132)) ([f807511](https://github.com/jejjohnson/diagnostix/commit/f8075118c58efe33bf0dc1feb05aff6dea202636)), refs [#123](https://github.com/jejjohnson/diagnostix/issues/123)
* **skill:** add the coverage and PIT of a Gaussian forecast ([#130](https://github.com/jejjohnson/diagnostix/issues/130)) ([8868637](https://github.com/jejjohnson/diagnostix/commit/88686377fc6540f65b9c6523d2eec47989cbcc9d)), refs [#129](https://github.com/jejjohnson/diagnostix/issues/129)

## [0.0.14](https://github.com/jejjohnson/diagnostix/compare/v0.0.13...v0.0.14) (2026-12-22)


### Features

* **spectra,skill:** add the wavenumber-frequency spectrum of maps through time and its PSD score ([#126](https://github.com/jejjohnson/diagnostix/issues/126)) ([2e63e1f](https://github.com/jejjohnson/diagnostix/commit/2e63e1f326497f86077a764febf6ea3fd522350d))

## [0.0.13](https://github.com/jejjohnson/diagnostix/compare/v0.0.12...v0.0.13) (2026-12-05)


### Bug Fixes

* **deps:** gridax v0.4.6, geophysix v0.0.13 and pipekit at pipekit-ops-v0.4.2 ([#116](https://github.com/jejjohnson/diagnostix/issues/116)) ([632d489](https://github.com/jejjohnson/diagnostix/commit/632d489bc702b5acd4402203b004001b206d3029))

## [0.0.12](https://github.com/jejjohnson/diagnostix/compare/v0.0.11...v0.0.12) (2026-12-02)


### Features

* **skill:** contingency tables, categorical scores and probability scores ([#106](https://github.com/jejjohnson/diagnostix/issues/106)) ([d00a793](https://github.com/jejjohnson/diagnostix/commit/d00a79313bcf4d27327b57dcca2cf142fd25acc7))
* **skill:** crps_gaussian, crps_quadrature and the robust point scores ([#107](https://github.com/jejjohnson/diagnostix/issues/107)) ([41360d5](https://github.com/jejjohnson/diagnostix/commit/41360d5dcb5ae8909eb38eb2d79b4be550a4af79))
* **skill:** effective sample size, correlation, sign and half-width tests, p-value adjustment ([#108](https://github.com/jejjohnson/diagnostix/issues/108)) ([3ea0d47](https://github.com/jejjohnson/diagnostix/commit/3ea0d47df2e11fb96bebfe395acfaf3ea7f78b90))
* **skill:** geostrophic imbalance and RMS divergence on a C-grid ([#112](https://github.com/jejjohnson/diagnostix/issues/112)) ([45d7d4d](https://github.com/jejjohnson/diagnostix/commit/45d7d4d611775011d055ee2b0e40d559cd6a4a20))
* **skill:** the PSD scores on two axes, wavelet and along-track, rmse_skill and pv_drift ([#109](https://github.com/jejjohnson/diagnostix/issues/109)) ([772a53a](https://github.com/jejjohnson/diagnostix/commit/772a53a0e18610ea8a0ac02a5f5f4364b34f9871))

## [0.0.11](https://github.com/jejjohnson/diagnostix/compare/v0.0.10...v0.0.11) (2026-12-01)


### Features

* **skill:** gradient_difference and phase_shift_error, from xrops ([#92](https://github.com/jejjohnson/diagnostix/issues/92)) ([e01ea77](https://github.com/jejjohnson/diagnostix/commit/e01ea77b184a7c7292343f623487332489bf6ab4)), closes [#88](https://github.com/jejjohnson/diagnostix/issues/88)
* **skill:** ranks of simulation-based calibration and their KS statistic ([#90](https://github.com/jejjohnson/diagnostix/issues/90)) ([f8b0ef7](https://github.com/jejjohnson/diagnostix/commit/f8b0ef76231af30d155e16194fff73112cb8686c)), closes [#74](https://github.com/jejjohnson/diagnostix/issues/74)
* **skill:** triple collocation error variances ([#89](https://github.com/jejjohnson/diagnostix/issues/89)) ([d57fdc3](https://github.com/jejjohnson/diagnostix/commit/d57fdc38defd1cd02f9f02c08075f696fdf59c42)), closes [#86](https://github.com/jejjohnson/diagnostix/issues/86)
* **spectra:** the Welch spectra over gap-free windows, from xrops ([#91](https://github.com/jejjohnson/diagnostix/issues/91)) ([55506a5](https://github.com/jejjohnson/diagnostix/commit/55506a5ed12f0cedac2d619744866f6506d781a3)), closes [#87](https://github.com/jejjohnson/diagnostix/issues/87)


### Bug Fixes

* **deps:** pipekit at pipekit-evaluate-v0.4.1, geophysix v0.0.11 and gridax v0.4.0 ([#94](https://github.com/jejjohnson/diagnostix/issues/94)) ([204c20e](https://github.com/jejjohnson/diagnostix/commit/204c20eb91374edc94630c5346b0c76bc903d45f))

## [0.0.10](https://github.com/jejjohnson/diagnostix/compare/v0.0.9...v0.0.10) (2026-12-01)


### Features

* **skill:** the threshold-weighted CRPS of an ensemble ([#82](https://github.com/jejjohnson/diagnostix/issues/82)) ([c316222](https://github.com/jejjohnson/diagnostix/commit/c316222029afa21e6efaeba9b4f22e7f4fe399b6)), closes [#81](https://github.com/jejjohnson/diagnostix/issues/81)

## [0.0.9](https://github.com/jejjohnson/diagnostix/compare/v0.0.8...v0.0.9) (2026-11-27)


### Features

* **trajectories:** separation, cumulative separation, trajectory skill and dispersion, moved from tracerax onto the array API ([#78](https://github.com/jejjohnson/diagnostix/issues/78)) ([e305a0f](https://github.com/jejjohnson/diagnostix/commit/e305a0f64d878fe833321d06f1d514d7cada9312))

## [0.0.8](https://github.com/jejjohnson/diagnostix/compare/v0.0.7...v0.0.8) (2026-11-26)


### Bug Fixes

* **deps:** pipekit at pipekit-array-v0.3.0, gridax v0.3.4 and geophysix v0.0.10 ([#76](https://github.com/jejjohnson/diagnostix/issues/76)) ([229c121](https://github.com/jejjohnson/diagnostix/commit/229c121100fb9d6eb450941cc7add8714d41459e))

## [0.0.7](https://github.com/jejjohnson/diagnostix/compare/v0.0.6...v0.0.7) (2026-11-25)


### Bug Fixes

* **deps:** pipekit-array 0.2.0 and its areas ([#72](https://github.com/jejjohnson/diagnostix/issues/72)) ([6100259](https://github.com/jejjohnson/diagnostix/commit/61002590c9b75b6294b6fb167f2fd2e6141d8ae7))

## [0.0.6](https://github.com/jejjohnson/diagnostix/compare/v0.0.5...v0.0.6) (2026-11-25)


### Bug Fixes

* **deps:** pipekit-array 0.1.6, gridax 0.3.2 and geophysix 0.0.8, without overrides ([#69](https://github.com/jejjohnson/diagnostix/issues/69)) ([74ec1bb](https://github.com/jejjohnson/diagnostix/commit/74ec1bb6be5f55d5c70facae83436ccd0f935b23))

## [0.0.5](https://github.com/jejjohnson/diagnostix/compare/v0.0.4...v0.0.5) (2026-11-25)


### Features

* **skill:** ensemble scores that a reliable ensemble of any size passes ([#62](https://github.com/jejjohnson/diagnostix/issues/62)) ([1724c6f](https://github.com/jejjohnson/diagnostix/commit/1724c6f68bcd7bb529d784387a3819a1ecc00318))
* **skill:** geostrophic imbalance, RMS divergence, density inversions and the QG balance residual ([#65](https://github.com/jejjohnson/diagnostix/issues/65)) ([50fa8b2](https://github.com/jejjohnson/diagnostix/commit/50fa8b23fdfb5a8957ce99d0fdf27ad36b153ea5))
* **skill:** pointwise scores, weighted, with gaps, and differentiable at a perfect prediction ([#61](https://github.com/jejjohnson/diagnostix/issues/61)) ([968687d](https://github.com/jejjohnson/diagnostix/commit/968687d33f90340b58d592699512969d64e2a203))
* **skill:** the Diebold–Mariano statistic of two methods' errors ([#66](https://github.com/jejjohnson/diagnostix/issues/66)) ([a0b7424](https://github.com/jejjohnson/diagnostix/commit/a0b74244dc20d1bd6a7681d2217bd8bc7d386c65))
* **skill:** the PSD score, the wavelength it resolves, and the RMSE in bands ([#64](https://github.com/jejjohnson/diagnostix/issues/64)) ([0b6c3c3](https://github.com/jejjohnson/diagnostix/commit/0b6c3c3073d6d66b63ed94add1495573fdf786f7))

## [0.0.4](https://github.com/jejjohnson/diagnostix/compare/v0.0.3...v0.0.4) (2026-11-25)


### Features

* **eofs:** area-weighted EOFs, projection and reconstruction ([#54](https://github.com/jejjohnson/diagnostix/issues/54)) ([cdf1424](https://github.com/jejjohnson/diagnostix/commit/cdf1424592e35d62e5574e1e0d813f59a2aac0a2))
* **spectra:** cross spectra, coherence with the average it needs, and rotary spectra ([#50](https://github.com/jejjohnson/diagnostix/issues/50)) ([102acfd](https://github.com/jejjohnson/diagnostix/commit/102acfdbca39e115818ce0f8000cc12176d557af))
* **spectra:** dealiased fluxes of kinetic energy and enstrophy, spectral slopes and scales ([#52](https://github.com/jejjohnson/diagnostix/issues/52)) ([9f8b3c9](https://github.com/jejjohnson/diagnostix/commit/9f8b3c922a6dd34d629ca999877a707f249fb0ef))
* **spectra:** power spectra in one and two dimensions, and the isotropic spectrum, that satisfy Parseval ([#49](https://github.com/jejjohnson/diagnostix/issues/49)) ([13e6858](https://github.com/jejjohnson/diagnostix/commit/13e6858c31a6b86aaa762996b1103136ca789832))
* **spectra:** the wavelet transform, its inverse and significance, and a local isotropic spectrum ([#53](https://github.com/jejjohnson/diagnostix/issues/53)) ([fafb8e5](https://github.com/jejjohnson/diagnostix/commit/fafb8e5210e477cb4c1935e19c0ff88d79cecdcf))

## [0.0.3](https://github.com/jejjohnson/diagnostix/compare/v0.0.2...v0.0.3) (2026-11-24)


### Features

* **budgets:** control volumes, the flux through their faces, and the flux divergence that closes with it ([#39](https://github.com/jejjohnson/diagnostix/issues/39)) ([e1433aa](https://github.com/jejjohnson/diagnostix/commit/e1433aaea6c8d501a612c71f1574c594f2da338a))
* **budgets:** the budget of a quantity term by term, with its residual, over a region and per cell ([#41](https://github.com/jejjohnson/diagnostix/issues/41)) ([dfd6419](https://github.com/jejjohnson/diagnostix/commit/dfd6419ea1eabde695678d4861a7157537441371))
* **climate:** anomalies and their inverse, linear trends and running means ([#43](https://github.com/jejjohnson/diagnostix/issues/43)) ([d703c93](https://github.com/jejjohnson/diagnostix/commit/d703c93ecadccf10858e40f3b48116a16fb20e5f))
* **climate:** daily and monthly climatologies on a leap-year calendar, with a base period and a harmonic fit ([#42](https://github.com/jejjohnson/diagnostix/issues/42)) ([f8b2192](https://github.com/jejjohnson/diagnostix/commit/f8b2192e7c3f73f6cb2f2105697f2f7c3849bc65))

## [0.0.2](https://github.com/jejjohnson/diagnostix/compare/v0.0.1...v0.0.2) (2026-11-24)


### Features

* **columns:** first crossings, and a mixed-layer depth that interpolates and is NaN on land ([#33](https://github.com/jejjohnson/diagnostix/issues/33)) ([9ad2d36](https://github.com/jejjohnson/diagnostix/commit/9ad2d3699478f00b538d7d144c0c6039b8b2b80b))
* **columns:** the bulk Richardson number and the boundary-layer height ([#34](https://github.com/jejjohnson/diagnostix/issues/34)) ([aa200cb](https://github.com/jejjohnson/diagnostix/commit/aa200cb10b09c18ae65f6687b397202b77bc3359))
* **columns:** the buoyancy frequency, the lapse rate and column integrals, on shared or per-column levels ([#36](https://github.com/jejjohnson/diagnostix/issues/36)) ([6fd3106](https://github.com/jejjohnson/diagnostix/commit/6fd3106d925e0d9f80cb99c0b7acf8375ca5eea8))
* **kinematics:** advection, frontogenesis, the ageostrophic velocity and the geostrophic residual ([#38](https://github.com/jejjohnson/diagnostix/issues/38)) ([3ee9262](https://github.com/jejjohnson/diagnostix/commit/3ee9262bca7e9236760da4fb26740ca481cf19cb))
* **kinematics:** the covariant velocity gradient on collocated grids, and shear and curvature vorticity ([#37](https://github.com/jejjohnson/diagnostix/issues/37)) ([9d3aa08](https://github.com/jejjohnson/diagnostix/commit/9d3aa080ed86bd3da921ab2a966e6383bf50ff05))

## 0.0.1 (2026-11-24)


### Features

* **reduce:** grouped sums over static groups, and masked, weighted reductions ([#29](https://github.com/jejjohnson/diagnostix/issues/29)) ([707c53e](https://github.com/jejjohnson/diagnostix/commit/707c53e8bee4c2284f4740ac091f0bf7ef6a10e7))


### Continuous Integration

* **release:** drop initial-version, which release-please ignores here ([#30](https://github.com/jejjohnson/diagnostix/issues/30)) ([4c3f033](https://github.com/jejjohnson/diagnostix/commit/4c3f0330df7ce8af13812da498cc0c66432da2db))

## Changelog

"""Scores by scale: PSD scores of Fourier, wavelet and Welch spectra, and scales."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
from functax.filter import band_pass
from jaxtyping import Float
from pipekit_array.arrays import (
    boolean_like,
    divide_or_nan,
    floating_inputs,
    register_record,
    table_like,
)

from diagnostix._src.columns.crossing import first_crossing
from diagnostix._src.functax_calls import functax_errors, require_functax_namespace
from diagnostix._src.skill.members import axes_of
from diagnostix._src.skill.moments import Cells, root
from diagnostix._src.spectra.power import (
    isotropic_spectrum,
    power_spectrum,
    power_spectrum_2d,
    wavenumber_frequency_spectrum,
)
from diagnostix._src.spectra.segmented import Scaling, segmented_psd
from diagnostix._src.spectra.taper import (
    Detrend,
    Window,
    checked_spacing,
    require_samples,
)
from diagnostix._src.spectra.wavelet_2d import wavelet_power_2d
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = [
    "PSDScore",
    "PSDScore2D",
    "WaveletPSDScore",
    "WavenumberFrequencyPSDScore",
    "band_rmse",
    "psd_score",
    "psd_score_2d",
    "resolved_scale",
    "segmented_psd_score",
    "wavelet_psd_score",
    "wavelet_resolved_scale",
    "wavenumber_frequency_psd_score",
]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class PSDScore:
    """The share of the reference's variance that a prediction has, by scale.

    Attributes:
        wavenumber: k, from 0 (cycles per unit length).
        score: S(k): 1 where the error has no power, 0 where it has as much as
            the reference, and negative beyond, with the wavenumbers on the
            last axis.
    """

    wavenumber: Float[Any, " k"]
    score: Float[Any, "*batch k"]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class PSDScore2D:
    """The PSD score over a plane of wavenumbers, or of wavenumber and frequency.

    Attributes:
        wavenumber_y: k_y, ascending, two-sided (cycles per unit length or time).
        wavenumber_x: k_x, ascending, two-sided.
        score: S(k_y, k_x), as in `PSDScore`, with k_y and k_x on the last two
            axes.
    """

    wavenumber_y: Float[Any, " ky"]
    wavenumber_x: Float[Any, " kx"]
    score: Float[Any, "*batch ky kx"]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class WaveletPSDScore:
    """The PSD score about each point, from local wavelet spectra.

    Attributes:
        wavenumber: k = 1/s of each scale, descending (cycles per unit length).
        score: S(k, y, x), as in `PSDScore`, with the scales, y and x on the last
            three axes; NaN where a point is not trusted at a scale.
    """

    wavenumber: Float[Any, " scale"]
    score: Float[Any, "*batch scale y x"]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class WavenumberFrequencyPSDScore:
    """The PSD score over frequency and the size of the wavenumber.

    Attributes:
        frequency: ω, from 0 (cycles per unit time).
        wavenumber: k, from 0 (cycles per unit length).
        score: S(ω, k), as in `PSDScore`, with ω and k on the last two axes.
    """

    frequency: Float[Any, " w"]
    wavenumber: Float[Any, " k"]
    score: Float[Any, "*batch w k"]


def psd_score(
    prediction: ArrayLike,
    reference: ArrayLike,
    spacing: float | Sequence[float],
    *,
    isotropic: bool = True,
    average: int | tuple[int, ...] | None = None,
    window: Window = "hann",
    detrend: Detrend = "linear",
) -> PSDScore:
    """1 minus the power of the error over that of the reference, by wavenumber.

    S(k) = 1 − ⟨P(ŷ − y)⟩(k) / ⟨P(y)⟩(k), with P a spectrum and ⟨·⟩ the mean over
    ``average``, taken before the ratio.

    Args:
        prediction: ŷ, a real field on an evenly spaced grid.
        reference: y, broadcast against ``prediction``.
        spacing: (Δy, Δx), or one number, as in `isotropic_spectrum`; Δx without
            ``isotropic``.
        isotropic: Whether P is the `isotropic_spectrum` of the last two axes, or
            the `power_spectrum` along the last one.
        average: The axis or axes to average over, none of those.
        window: As in `power_spectrum`.
        detrend: As in `power_spectrum`.

    Returns:
        The score, without the averaged axes. NaN where the reference has no
        power, and in a ring that holds no mode, which a long grid may have
        beyond the smaller of its Nyquist wavenumbers. Where the mean is removed,
        the score at k = 0 says nothing.

    Raises:
        BackendError: If a field is a DataArray or of another library.
        ValidationError: As `power_spectrum`, or if ``average`` names an axis
            that is transformed, or does not exist.

    Examples:
        >>> import numpy as np
        >>> x = np.arange(32)
        >>> slow = np.cos(2.0 * np.pi * 2 * x / 32)
        >>> fast = np.cos(2.0 * np.pi * 8 * x / 32)
        >>> out = psd_score(
        ...     slow, slow + fast, 1.0, isotropic=False, window=None, detrend=None
        ... )
        >>> np.round(out.score[[2, 8]], 12)
        array([1., 0.])
    """
    xp, (p, r) = floating_inputs(prediction, reference)
    p, r = xp.broadcast_arrays(p, r)
    n_axes = 2 if isotropic else 1
    require_samples(r, n_axes)
    axes = _averaged(r, average, n_axes)
    if isotropic:
        error = isotropic_spectrum(p - r, spacing, window=window, detrend=detrend)
        truth = isotropic_spectrum(r, spacing, window=window, detrend=detrend)
    else:
        (step,) = checked_spacing(spacing, 1)
        error = power_spectrum(p - r, step, window=window, detrend=detrend)
        truth = power_spectrum(r, step, window=window, detrend=detrend)
    of_error, of_truth = (
        xp.mean(spectrum.power, axis=axes) if axes else spectrum.power
        for spectrum in (error, truth)
    )
    # S = 1 − ⟨P(ŷ − y)⟩ / ⟨P(y)⟩
    return PSDScore(
        wavenumber=truth.wavenumber,
        score=1.0 - divide_or_nan(of_error, of_truth, xp),
    )


def resolved_scale(score: PSDScore, *, level: float = 0.5) -> Any:
    """The wavelength down to which a prediction has the reference's variance.

    1/k at the first k > 0 where the score falls to ``level``, interpolated in
    log k. Compute a dask array first, as for `first_crossing`.

    Args:
        score: S(k).
        level: The score that counts as resolved.

    Returns:
        The wavelength, in the unit of 1/k, without the axis of the wavenumbers.
        NaN where the score never falls to the level, or is NaN before it does.
        A score that is below it at the first wavenumber gives the longest
        wavelength.

    Raises:
        BackendError: If the score is of DataArrays or of another library.
        ValidationError: If there are fewer than three wavenumbers.

    Examples:
        >>> import numpy as np
        >>> k = 0.01 * np.arange(6)
        >>> score = PSDScore(k, np.asarray([1.0, 1.0, 1.0, 0.6, 0.2, 0.0]))
        >>> round(float(resolved_scale(score)), 2)  # 1/k is 33 and 25 around it
        31.02
    """
    xp, (k, s) = floating_inputs(score.wavenumber, score.score)
    # 1 − S rises through 1 − level; k = 0 has no logarithm
    log_k = first_crossing(1.0 - s[..., 1:], xp.log(k[1:]), 1.0 - level)
    return xp.exp(-log_k)


def band_rmse(
    prediction: ArrayLike,
    reference: ArrayLike,
    spacing: float | Sequence[float],
    bands: Sequence[tuple[float, float]],
    *,
    weights: ArrayLike | None = None,
) -> Any:
    """The root mean square error in bands of wavenumber.

    The error is filtered to the modes with k_min ≤ |k| < k_max by
    `functax.filter.band_pass`, and its square averaged over the plane. Without
    weights, the squares of bands that cover every wavenumber once add up to the
    mean square error.

    The box is periodic, and nothing is tapered: a field that is not periodic has
    an error at its edges in every band.

    Args:
        prediction: ŷ, a real field that ends in (y, x), evenly spaced.
        reference: y, broadcast against ``prediction``.
        spacing: (Δy, Δx), or one number for both.
        bands: (k_min, k_max) of each, concrete (cycles per unit length); ∞ is
            allowed.
        weights: w ≥ 0 of each point, broadcast against the fields; 1 if not
            given.

    Returns:
        The error of each band, in the unit of the fields, with the bands in
        place of (y, x). A NaN in a field makes every band NaN.

    Raises:
        BackendError: If a field is a DataArray, or neither NumPy nor JAX.
        ValidationError: If a band is empty, reversed or negative, ``spacing`` is
            not positive, or there are fewer than 2 points along an axis.

    Examples:
        >>> import numpy as np
        >>> y, x = np.mgrid[:16, :16]
        >>> error = 2.0 * np.cos(2.0 * np.pi * 5 * x / 16)  # k = 0.3125
        >>> bands = [(0.0, 0.2), (0.2, np.inf)]
        >>> np.round(band_rmse(error, 0.0 * error, 1.0, bands), 12) + 0.0
        array([0.        , 1.41421356])
    """
    steps = checked_spacing(spacing, 2)
    limits = _checked_bands(bands)
    given = () if weights is None else (weights,)
    xp, (p, r, *w) = floating_inputs(prediction, reference, *given)
    require_functax_namespace(xp, "band_rmse")
    p, r = xp.broadcast_arrays(p, r)
    require_samples(p, 2)
    error = p - r
    with functax_errors():
        # the modes of ŷ − y with k_min ≤ |k| < k_max, one band at a time
        filtered = [
            band_pass(error, steps, low, high, axes=(-2, -1)) for low, high in limits
        ]
    filtered = xp.stack(filtered, axis=-3)
    used = xp.broadcast_to(w[0], p.shape) if w else xp.ones_like(p)
    cells = Cells(xp, used[..., None, :, :], (-2, -1))
    return root(xp, cells.mean(filtered**2))


def _checked_bands(bands: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The bands as (k_min, k_max) pairs of floats.

    Raises:
        ValidationError: If there is no band, or one is reversed or negative.
    """
    limits = np.asarray(bands, dtype=np.float64)
    if limits.ndim != 2 or limits.shape[-1] != 2 or limits.shape[0] == 0:
        msg = f"'bands' must be pairs of wavenumbers, got {bands!r}"
        raise ValidationError(msg)
    if not ((limits[:, 0] >= 0.0) & (limits[:, 0] < limits[:, 1])).all():
        msg = f"a band must be 0 ≤ k_min < k_max, got {bands!r}"
        raise ValidationError(msg)
    return [(float(low), float(high)) for low, high in limits]


def psd_score_2d(
    prediction: ArrayLike,
    reference: ArrayLike,
    spacing: float | Sequence[float],
    *,
    average: int | tuple[int, ...] | None = None,
    window: Window = "hann",
    detrend: Detrend = "linear",
) -> PSDScore2D:
    """The PSD score over the plane of the last two axes, such as space and time.

    S(k_y, k_x) = 1 − ⟨P₂(ŷ − y)⟩ / ⟨P₂(y)⟩, with P₂ the two-sided
    `power_spectrum_2d` of the last two axes and ⟨·⟩ the mean over ``average``,
    taken before the ratio. Over (time, x) it is the wavenumber–frequency score
    of the ocean data challenges; their summary keeps the quadrant where both
    are positive, and the 2-D contour where it crosses a level stays with the
    caller.

    Args:
        prediction: ŷ, a real field that ends in two evenly spaced axes.
        reference: y, broadcast against ``prediction``.
        spacing: The steps of the last two axes, or one number for both.
        average: The axis or axes to average over, none of those.
        window: As in `power_spectrum_2d`.
        detrend: As in `power_spectrum_2d`.

    Returns:
        The score, without the averaged axes. NaN where the reference has no
        power.

    Raises:
        BackendError: If a field is a DataArray or of another library.
        ValidationError: As `power_spectrum_2d`, or if ``average`` names an axis
            that is transformed, or does not exist.

    Examples:
        >>> import numpy as np
        >>> t, x = np.mgrid[:16, :16]
        >>> slow = np.cos(2.0 * np.pi * (x + t) / 16)
        >>> fast = np.cos(2.0 * np.pi * 4 * x / 16)
        >>> out = psd_score_2d(slow, slow + fast, 1.0, window=None, detrend=None)
        >>> float(out.score[9, 9]), float(out.score[8, 12])  # (1, 1) and (0, 4)
        (1.0, 0.0)
    """
    xp, (p, r) = floating_inputs(prediction, reference)
    p, r = xp.broadcast_arrays(p, r)
    require_samples(r, 2)
    axes = _averaged(r, average, 2)
    error = power_spectrum_2d(p - r, spacing, window=window, detrend=detrend)
    truth = power_spectrum_2d(r, spacing, window=window, detrend=detrend)
    of_error, of_truth = (
        xp.mean(spectrum.power, axis=axes) if axes else spectrum.power
        for spectrum in (error, truth)
    )
    # S = 1 − ⟨P₂(ŷ − y)⟩ / ⟨P₂(y)⟩
    return PSDScore2D(
        wavenumber_y=truth.wavenumber_y,
        wavenumber_x=truth.wavenumber_x,
        score=1.0 - divide_or_nan(of_error, of_truth, xp),
    )


def wavenumber_frequency_psd_score(
    prediction: ArrayLike,
    reference: ArrayLike,
    spacing: float | Sequence[float],
    *,
    average: int | tuple[int, ...] | None = None,
    window: Window = "hann",
    detrend: Detrend = "linear",
) -> WavenumberFrequencyPSDScore:
    """The PSD score of maps through time, by frequency and size of wavenumber.

    S(ω, k) = 1 − ⟨P(ŷ − y)⟩ / ⟨P(y)⟩, with P the
    `wavenumber_frequency_spectrum` of the last three axes and ⟨·⟩ the mean over
    ``average``, taken before the ratio. Where it falls to ½ are the shortest
    wavelength and period that a map of sea surface height resolves.

    Args:
        prediction: ŷ, a real field that ends in (time, y, x), evenly spaced.
        reference: y, broadcast against ``prediction``.
        spacing: (Δt, Δy, Δx), or one number for all three.
        average: The axis or axes to average over, none of those.
        window: As in `wavenumber_frequency_spectrum`.
        detrend: As in `wavenumber_frequency_spectrum`.

    Returns:
        The score, without the averaged axes. NaN where the reference has no
        power, and in a ring that holds no mode.

    Raises:
        BackendError: If a field is a DataArray or of another library.
        ValidationError: As `wavenumber_frequency_spectrum`, or if ``average``
            names an axis that is transformed, or does not exist.

    Examples:
        >>> import numpy as np
        >>> t, y, x = np.mgrid[:8, :16, :16]
        >>> eddies = np.cos(2.0 * np.pi * (2 * x / 16 - t / 8))
        >>> waves = np.cos(2.0 * np.pi * (6 * y / 16 - 3 * t / 8))
        >>> out = wavenumber_frequency_psd_score(
        ...     eddies, eddies + waves, 1.0, window=None, detrend=None
        ... )
        >>> np.round(out.score[[1, 3], [2, 6]], 12)
        array([1., 0.])
    """
    xp, (p, r) = floating_inputs(prediction, reference)
    p, r = xp.broadcast_arrays(p, r)
    require_samples(r, 3)
    axes = _averaged(r, average, 3)
    error = wavenumber_frequency_spectrum(
        p - r, spacing, window=window, detrend=detrend
    )
    truth = wavenumber_frequency_spectrum(r, spacing, window=window, detrend=detrend)
    of_error, of_truth = (
        xp.mean(spectrum.power, axis=axes) if axes else spectrum.power
        for spectrum in (error, truth)
    )
    # S = 1 − ⟨P(ŷ − y)⟩ / ⟨P(y)⟩
    return WavenumberFrequencyPSDScore(
        frequency=truth.frequency,
        wavenumber=truth.wavenumber,
        score=1.0 - divide_or_nan(of_error, of_truth, xp),
    )


def wavelet_psd_score(
    prediction: ArrayLike,
    reference: ArrayLike,
    spacing: float | Sequence[float],
    scales: ArrayLike,
    *,
    n_angles: int = 24,
    detrend: Detrend = "constant",
    periodic: bool = False,
    trusted: ArrayLike | None = None,
) -> WaveletPSDScore:
    """The PSD score about each point, from the local wavelet spectra.

    S(k, r) = 1 − P(ŷ − y)(k, r) / P(y)(k, r), with P the `wavelet_power_2d` of
    each field: where in a map, and at which scale, the prediction has the
    reference's variance.

    Args:
        prediction: ŷ, a real field that ends in (y, x), evenly spaced.
        reference: y, broadcast against ``prediction``.
        spacing: (Δy, Δx), or one number for both.
        scales: s, the wavelengths, as in `wavelet_power_2d`.
        n_angles: As in `wavelet_power_2d`.
        detrend: As in `wavelet_power_2d`.
        periodic: As in `wavelet_power_2d`.
        trusted: Which (scale, y, x) to keep, boolean; the spectrum's
            ``inside_cone`` if not given, all of them for a periodic field.

    Returns:
        The wavenumbers and the score, NaN where a point is not trusted or the
        reference has no power.

    Raises:
        BackendError: If a field is a DataArray or of another library.
        ValidationError: As `wavelet_power_2d`.
        ValueError: If ``trusted`` is not boolean.

    Examples:
        >>> import numpy as np
        >>> y, x = np.mgrid[:64, :64]
        >>> wave = np.cos(2.0 * np.pi * 8.0 * x / 64.0)
        >>> scales = 2.0 ** np.arange(2.0, 4.01, 0.5)
        >>> out = wavelet_psd_score(wave, wave, 1.0, scales, periodic=True)
        >>> float(np.nanmin(out.score)), float(np.nanmax(out.score))
        (1.0, 1.0)
    """
    xp, (p, r) = floating_inputs(prediction, reference)
    p, r = xp.broadcast_arrays(p, r)
    options = {"n_angles": n_angles, "detrend": detrend, "periodic": periodic}
    error = wavelet_power_2d(p - r, spacing, scales, **options)
    truth = wavelet_power_2d(r, spacing, scales, **options)
    if trusted is None:
        keep = table_like(truth.inside_cone, r, xp)
    else:
        keep = boolean_like(trusted, r, xp, name="trusted")
    # S = 1 − P(ŷ − y) / P(y)
    score = 1.0 - divide_or_nan(error.power, truth.power, xp)
    return WaveletPSDScore(
        wavenumber=truth.wavenumber,
        score=xp.where(keep, score, xp.full_like(score, xp.nan)),
    )


def wavelet_resolved_scale(score: WaveletPSDScore, *, level: float = 0.5) -> Any:
    """The map of the wavelength down to which a prediction has the variance.

    At each point, `resolved_scale` of the score over the trusted scales, from
    the largest: 1/k where it first falls to ``level``, interpolated in log k.
    A point that is trusted at fewer than 2 scales, or whose score is already
    below the level at its largest trusted scale, has none.

    Args:
        score: S(k, y, x), from `wavelet_psd_score`.
        level: The score that counts as resolved.

    Returns:
        The wavelength, in the unit of 1/k, of shape (*batch, y, x). NaN where
        there is none, or the score never falls to the level.

    Raises:
        BackendError: If the score is of DataArrays or of another library.

    Examples:
        >>> import numpy as np
        >>> k = np.asarray([0.04, 0.02, 0.01])  # wavelengths 25, 50 and 100
        >>> s = np.asarray([0.2, 0.8, 1.0])[:, None, None]
        >>> out = wavelet_resolved_scale(WaveletPSDScore(k, s))
        >>> round(float(out[0, 0]), 2)  # halfway in log k: (50 × 25)^½
        35.36
    """
    xp, (k, s) = floating_inputs(score.wavenumber, score.score)
    # from the largest scale to the smallest: k ascending, on the last axis
    k = xp.flip(k, axis=0)
    s = xp.flip(xp.moveaxis(s, -3, -1), axis=-1)
    kept = ~xp.isnan(s)
    first = xp.concat([kept[..., :1], kept[..., 1:] & ~kept[..., :-1]], axis=-1)
    largest = xp.sum(xp.where(first, s, xp.zeros_like(s)), axis=-1)
    counted = xp.sum(xp.astype(kept, s.dtype), axis=-1)
    # an untrusted scale reads as resolved, so it is never the crossing
    s = xp.where(kept, s, xp.full_like(s, xp.inf))
    # the first bin of resolved_scale is k = 0, which it leaves out
    padded = xp.concat([s[..., :1], s], axis=-1)
    zero = xp.zeros_like(k[:1])
    wavelength = resolved_scale(
        PSDScore(wavenumber=xp.concat([zero, k]), score=padded), level=level
    )
    some = (counted >= 2.0) & (largest >= level)
    return xp.where(some, wavelength, xp.full_like(wavelength, xp.nan))


def segmented_psd_score(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    fs: float,
    npt: int,
    overlap: float = 0.5,
    gap_indices: ArrayLike | None = None,
    window: Window = "hann",
    scaling: Scaling = "density",
    axis: int = -1,
) -> PSDScore:
    """The PSD score of Welch spectra, over the windows of a series with gaps.

    S(f) = 1 − P(ŷ − y)(f) / P(y)(f), with P the `segmented_psd` of each, averaged
    over the windows that hold no gap and no NaN in either series: the
    along-track score of altimetry. `resolved_scale` gives its wavelength.

    For the score of each window on its own, as xrops keeps them to average by
    region, cut the windows first (`segment_signal`) and give them as rows with
    ``npt`` their length.

    Args:
        prediction: ŷ, N samples of a real series, evenly spaced along ``axis``.
        reference: y, broadcast against ``prediction``.
        fs: As in `segmented_psd`.
        npt: As in `segmented_psd`.
        overlap: As in `segmented_psd`.
        gap_indices: As in `segmented_psd`.
        window: As in `segmented_psd`.
        scaling: As in `segmented_psd`.
        axis: The axis of the samples.

    Returns:
        The frequencies and the score, without ``axis``. NaN where the reference
        has no power, or no window is whole.

    Raises:
        BackendError: If a series is a DataArray or of another library.
        ValidationError: As `segmented_psd`.

    Examples:
        >>> import numpy as np
        >>> t = np.arange(64)
        >>> slow = np.cos(2.0 * np.pi * 4 * t / 16)
        >>> fast = np.cos(2.0 * np.pi * 6 * t / 16)
        >>> out = segmented_psd_score(
        ...     slow, slow + fast, fs=1.0, npt=16, window=None
        ... )
        >>> round(float(out.score[4]), 12), round(float(out.score[6]), 12) + 0.0
        (1.0, 0.0)
    """
    xp, (p, r) = floating_inputs(prediction, reference)
    p, r = xp.broadcast_arrays(p, r)
    # a window with a gap in either series is left out of both spectra
    missing = xp.isnan(p) | xp.isnan(r)
    p = xp.where(missing, xp.full_like(p, xp.nan), p)
    r = xp.where(missing, xp.full_like(r, xp.nan), r)
    options = {
        "fs": fs,
        "npt": npt,
        "overlap": overlap,
        "gap_indices": gap_indices,
        "window": window,
        "scaling": scaling,
        "axis": axis,
    }
    error = segmented_psd(p - r, **options)
    truth = segmented_psd(r, **options)
    # S = 1 − P(ŷ − y) / P(y), NaN where P(y) is not positive
    positive = truth.power > 0.0
    safe = xp.where(positive, truth.power, xp.ones_like(truth.power))
    score = 1.0 - error.power / safe
    return PSDScore(
        wavenumber=truth.wavenumber,
        score=xp.where(positive, score, xp.full_like(score, xp.nan)),
    )


def _averaged(r: Any, average: int | tuple[int, ...] | None, n_axes: int) -> Any:
    """The axes to average over, none of the ``n_axes`` last ones.

    Raises:
        ValidationError: If one does not exist, or is transformed.
    """
    axes = axes_of(r, average)
    if any(axis >= r.ndim - n_axes for axis in axes):
        msg = f"'average' must not name an axis that is transformed, got {average}"
        raise ValidationError(msg)
    return axes

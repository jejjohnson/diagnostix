"""Welch spectra averaged over the windows of a series that hold no gap."""

from __future__ import annotations

import dataclasses
from types import ModuleType
from typing import Any, Literal

import numpy as np
from pipekit_array.arrays import (
    constants_like,
    divide_or_nan,
    floating_inputs,
    squared_magnitude,
    table_like,
)

from diagnostix._src.reduce import require_axis
from diagnostix._src.spectra.cross import Coherence, CrossSpectrum
from diagnostix._src.spectra.power import Spectrum
from diagnostix._src.spectra.taper import (
    Window,
    checked_spacing,
    one_sided,
    taper,
    tapered,
)
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = [
    "segment_signal",
    "segmented_coherence",
    "segmented_csd",
    "segmented_psd",
]

type Scaling = Literal["density", "spectrum"]


def segment_signal(
    x: ArrayLike,
    *,
    npt: int,
    overlap: float = 0.5,
    gap_indices: ArrayLike | None = None,
    min_segment_length: int | None = None,
) -> Any:
    """The windows of L samples of a series that hold no gap and no NaN.

    The series is split after each index of ``gap_indices`` into chunks. Each
    chunk of at least L samples (and of ``min_segment_length``) gives the
    windows that start every max(1, ⌊L (1 − overlap)⌋) samples from its start
    and end inside it, and a window that holds a NaN or an infinity is dropped.

    The number of windows depends on the values, so this one function does not
    trace under ``jit``; the spectra below weight the windows instead, and do.

    Args:
        x: N samples of one real series, 1-D.
        npt: L, the samples of a window.
        overlap: The share of a window that the next one repeats, in [0, 1).
        gap_indices: The indices i, concrete, of the samples after which a gap
            lies (between i and i + 1); those outside 0 … N − 2 are ignored.
        min_segment_length: The fewest samples of a chunk that gives windows;
            L if not given, and never fewer than L.

    Returns:
        The windows, (n, L), in the order of their starts; (0, L) if none.

    Raises:
        BackendError: If ``x`` is a DataArray or of another library.
        ValidationError: If ``x`` is not 1-D, ``npt`` or ``min_segment_length``
            is not positive, or ``overlap`` is not in [0, 1).

    Examples:
        >>> import numpy as np
        >>> x = np.asarray([0.0, 1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0])
        >>> segment_signal(x, npt=2)
        array([[0., 1.],
               [1., 2.],
               [2., 3.],
               [5., 6.],
               [6., 7.],
               [7., 8.]])
        >>> segment_signal(x, npt=3, overlap=0.0, gap_indices=[5])
        array([[0., 1., 2.],
               [6., 7., 8.]])
    """
    xp, (values,) = floating_inputs(x)
    if values.ndim != 1:
        msg = f"'x' must be one 1-D series, got shape {tuple(values.shape)}"
        raise ValidationError(msg)
    starts = _starts(values.shape[0], npt, overlap, gap_indices, min_segment_length)
    if starts.size == 0:
        return xp.zeros((0, npt), dtype=values.dtype)
    rows = _windows(xp, values, starts, npt)
    return rows[_finite(xp, rows)]


def segmented_psd(
    x: ArrayLike,
    *,
    fs: float,
    npt: int,
    overlap: float = 0.5,
    gap_indices: ArrayLike | None = None,
    window: Window = "hann",
    scaling: Scaling = "density",
    axis: int = -1,
) -> Spectrum:
    """Welch's power spectrum, averaged over the windows that hold no gap.

    P(f) = c |x̂(f)|² / (fs ∑ wₙ²) for a density, or c |x̂(f)|² / (∑ wₙ)² for a
    spectrum, with x̂ the transform of a window without its mean and tapered by
    w, and c = 2 but for f = 0 and, for even L, the Nyquist bin. P is averaged
    over the windows of `segment_signal` that hold no NaN.

    It is SciPy's ``welch(window, fs=fs, nperseg=npt, noverlap=0,
    scaling=scaling)`` of each window, averaged, as xrops computes it.

    Args:
        x: N samples of a real series, evenly spaced along ``axis``.
        fs: The sampling frequency, in samples per unit time or length.
        npt: L ≥ 2, the samples of a window.
        overlap: The share of a window that the next one repeats, in [0, 1).
        gap_indices: The indices, concrete, after which a gap lies, as in
            `segment_signal`; the same for every series of a batch.
        window: ``"hann"``, periodic; a host array of L weights, as
            ``scipy.signal.get_window`` makes; or ``None``.
        scaling: ``"density"``, per unit frequency, or ``"spectrum"``, the
            power in each bin.
        axis: The axis of the samples.

    Returns:
        The spectrum, with L//2 + 1 frequencies on the last axis. NaN where a
        series has no window without a NaN.

    Raises:
        BackendError: If ``x`` is a DataArray or of another library.
        ValidationError: If ``fs`` is not a positive number, ``npt`` is below
            2, ``overlap`` is not in [0, 1), or ``axis``, ``window`` or
            ``scaling`` is not one of those above.

    Examples:
        >>> import numpy as np
        >>> x = np.cos(np.pi * np.arange(16) / 2.0)  # a quarter of the rate
        >>> out = segmented_psd(x, fs=4.0, npt=8, window=None)
        >>> out.wavenumber
        array([0. , 0.5, 1. , 1.5, 2. ])
        >>> np.round(out.power, 12)  # the variance, ½, over the bin of 0.5
        array([0., 0., 1., 0., 0.])
        >>> x[9] = np.nan  # two windows hold it, and are dropped
        >>> np.round(segmented_psd(x, fs=4.0, npt=8, window=None).power, 12)
        array([0., 0., 1., 0., 0.])
    """
    setup = _Setup.of(fs, npt, overlap, gap_indices, window, scaling)
    xp, (x,) = floating_inputs(x)
    require_axis(x, axis)
    (x,) = _samples_last(xp, axis, x)
    (rows,), weight = setup.windows(xp, x)
    x_hat = setup.transform(xp, rows)
    # P = c |x̂|² / (fs ∑ w²), averaged over the windows
    power = setup.mean(xp, weight, squared_magnitude(x_hat, xp))
    return Spectrum(
        wavenumber=constants_like(setup.frequency, x, xp),
        power=power * constants_like(setup.scale, x, xp),
    )


def segmented_csd(
    x: ArrayLike,
    y: ArrayLike,
    *,
    fs: float,
    npt: int,
    overlap: float = 0.5,
    gap_indices: ArrayLike | None = None,
    window: Window = "hann",
    scaling: Scaling = "density",
    axis: int = -1,
) -> CrossSpectrum:
    """The cross spectrum of two series, averaged over windows without a gap.

    P_xy(f) = c x̂(f) ŷ(f)* / (fs ∑ wₙ²), averaged over the windows in which
    neither series has a NaN, as `segmented_psd`. Its phase is positive where
    x leads y, as in `cross_spectrum`: SciPy's ``csd(x, y)``, and so xrops',
    is its complex conjugate.

    Args:
        x: N samples of a real series, evenly spaced along ``axis``.
        y: The other series, broadcast against ``x``.
        fs: As in `segmented_psd`.
        npt: As in `segmented_psd`.
        overlap: As in `segmented_psd`.
        gap_indices: As in `segmented_psd`.
        window: As in `segmented_psd`.
        scaling: As in `segmented_psd`.
        axis: The axis of the samples, of both series once broadcast.

    Returns:
        The cross spectrum, with L//2 + 1 frequencies on the last axis. NaN
        where no window is free of NaN in both series.

    Raises:
        BackendError: If a series is a DataArray or of another library.
        ValidationError: As `segmented_psd`.

    Examples:
        >>> import numpy as np
        >>> t = 0.25 * np.arange(16)
        >>> x = np.cos(2.0 * np.pi * t)
        >>> y = 3.0 * np.cos(2.0 * np.pi * (t - 0.125))  # an eighth later
        >>> cross = segmented_csd(x, y, fs=4.0, npt=8, window=None).cross[2]
        >>> # |P_xy| Δf = ½ · 1 · 3, with Δf = fs / L = ½
        >>> round(float(np.abs(cross)), 9), round(float(np.angle(cross) / np.pi), 9)
        (3.0, 0.25)
    """
    setup = _Setup.of(fs, npt, overlap, gap_indices, window, scaling)
    xp, (x, y) = floating_inputs(x, y)
    x, y = xp.broadcast_arrays(x, y)
    require_axis(x, axis)
    x, y = _samples_last(xp, axis, x, y)
    (x_rows, y_rows), weight = setup.windows(xp, x, y)
    x_hat, y_hat = setup.transform(xp, x_rows), setup.transform(xp, y_rows)
    # P_xy = c x̂ ŷ* / (fs ∑ w²), averaged over the windows
    cross = setup.mean(xp, weight, x_hat * xp.conj(y_hat))
    return CrossSpectrum(
        wavenumber=constants_like(setup.frequency, x, xp),
        cross=cross * constants_like(setup.scale, x, xp),
    )


def segmented_coherence(
    x: ArrayLike,
    y: ArrayLike,
    *,
    fs: float,
    npt: int,
    overlap: float = 0.5,
    gap_indices: ArrayLike | None = None,
    window: Window = "hann",
    axis: int = -1,
) -> Coherence:
    """The coherence of two series, from spectra averaged over windows.

    C(f) = |⟨x̂ ŷ*⟩|² / (⟨|x̂|²⟩ ⟨|ŷ|²⟩), with ⟨·⟩ the mean over the windows in
    which neither series has a NaN, as `segmented_csd`. One window gives 1.

    Args:
        x: N samples of a real series, evenly spaced along ``axis``.
        y: The other series, broadcast against ``x``.
        fs: As in `segmented_psd`.
        npt: As in `segmented_psd`.
        overlap: As in `segmented_psd`.
        gap_indices: As in `segmented_psd`.
        window: As in `segmented_psd`.
        axis: The axis of the samples, of both series once broadcast.

    Returns:
        C in [0, 1], with L//2 + 1 frequencies on the last axis. NaN where
        either series has no power, or no window is free of NaN.

    Raises:
        BackendError: If a series is a DataArray or of another library.
        ValidationError: As `segmented_psd`.

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> shared, noise = rng.standard_normal((2, 4096))
        >>> out = segmented_coherence(shared, shared + noise, fs=1.0, npt=256)
        >>> round(float(np.mean(out.coherence)), 2)  # half of the variance
        0.5
    """
    setup = _Setup.of(fs, npt, overlap, gap_indices, window, "density")
    xp, (x, y) = floating_inputs(x, y)
    x, y = xp.broadcast_arrays(x, y)
    require_axis(x, axis)
    x, y = _samples_last(xp, axis, x, y)
    (x_rows, y_rows), weight = setup.windows(xp, x, y)
    x_hat, y_hat = setup.transform(xp, x_rows), setup.transform(xp, y_rows)
    power_x = setup.mean(xp, weight, squared_magnitude(x_hat, xp))
    power_y = setup.mean(xp, weight, squared_magnitude(y_hat, xp))
    defined = (power_x > 0) & (power_y > 0)
    one = xp.ones_like(power_x)
    # the product of small powers would underflow in float32, and so the roots
    root_x = xp.sqrt(xp.where(defined, power_x, one))
    root_y = xp.sqrt(xp.where(defined, power_y, one))
    # C = |⟨x̂ ŷ*⟩ / (⟨|x̂|²⟩ ⟨|ŷ|²⟩)^½|²
    related = setup.mean(xp, weight, x_hat * xp.conj(y_hat)) / (root_x * root_y)
    share = squared_magnitude(related, xp)
    return Coherence(
        wavenumber=constants_like(setup.frequency, x, xp),
        coherence=xp.where(defined, share, xp.full_like(share, xp.nan)),
    )


@dataclasses.dataclass(frozen=True)
class _Setup:
    """The windows of a call, their transform and its scale.

    Attributes:
        npt: L.
        overlap: The share of a window that the next one repeats.
        gap_indices: The indices after which a gap lies, or ``None``.
        window: The taper, as `taper` takes it.
        frequency: f, of the L//2 + 1 bins.
        scale: c / (fs ∑ w²) or c / (∑ w)², by bin.
    """

    npt: int
    overlap: float
    gap_indices: ArrayLike | None
    window: Window
    frequency: np.ndarray
    scale: np.ndarray

    @classmethod
    def of(
        cls,
        fs: float,
        npt: int,
        overlap: float,
        gap_indices: ArrayLike | None,
        window: Window,
        scaling: str,
    ) -> _Setup:
        """Check the arguments, and compute the frequencies and the scale.

        Raises:
            ValidationError: As `segmented_psd`.
        """
        (rate,) = checked_spacing(fs, 1)
        _stride(npt, overlap)
        if npt < 2:
            msg = f"a window needs at least 2 samples, got npt={npt}"
            raise ValidationError(msg)
        if scaling not in ("density", "spectrum"):
            msg = f"'scaling' must be 'density' or 'spectrum', got {scaling!r}"
            raise ValidationError(msg)
        w, mean_square = taper(window, (npt,))
        total = float(npt) if w is None else float(np.sum(w))
        # ∑ w² = L U
        norm = rate * npt * mean_square if scaling == "density" else total**2
        return cls(
            npt=npt,
            overlap=overlap,
            gap_indices=gap_indices,
            window=window,
            frequency=np.fft.rfftfreq(npt, 1.0 / rate),
            scale=one_sided(npt) / norm,
        )

    def windows(self, xp: ModuleType, *series: Any) -> tuple[list[Any], Any]:
        """The windows of each series, 0 where any holds a NaN, and their weight.

        Returns:
            (…, window, L) of each series, and (…, window): 1 for a window
            without a NaN in any series, 0 for one with.
        """
        first = series[0]
        starts = _starts(
            first.shape[-1], self.npt, self.overlap, self.gap_indices, None
        )
        if starts.size == 0:
            rows = [
                xp.zeros((*s.shape[:-1], 0, self.npt), dtype=s.dtype) for s in series
            ]
            return rows, xp.zeros((*first.shape[:-1], 0), dtype=first.dtype)
        rows = [_windows(xp, s, starts, self.npt) for s in series]
        finite = _finite(xp, rows[0])
        for one in rows[1:]:
            finite = finite & _finite(xp, one)
        # before the transform: 0 times the derivative of a NaN is NaN
        kept = [xp.where(finite[..., None], r, xp.zeros_like(r)) for r in rows]
        return kept, xp.astype(finite, first.dtype)

    def transform(self, xp: ModuleType, rows: Any) -> Any:
        """x̂ of each window without its mean and tapered, not scaled."""
        rows, _ = tapered(xp, rows, 1, self.window, "constant")
        return xp.fft.rfft(rows, axis=-1)

    def mean(self, xp: ModuleType, weight: Any, values: Any) -> Any:
        """The mean over the windows of a weight 1; NaN where there is none."""
        count = xp.sum(weight, axis=-1, keepdims=True)
        total = xp.sum(weight[..., None] * values, axis=-2)
        return divide_or_nan(total, xp.astype(count, total.dtype), xp)


def _stride(npt: int, overlap: float) -> int:
    """The step between the starts of two windows, max(1, ⌊L (1 − overlap)⌋).

    Raises:
        ValidationError: If ``npt`` is not positive or ``overlap`` not in [0, 1).
    """
    if npt <= 0:
        msg = f"'npt' must be positive, got {npt}"
        raise ValidationError(msg)
    if not 0.0 <= overlap < 1.0:
        msg = f"'overlap' must be in [0, 1), got {overlap}"
        raise ValidationError(msg)
    return max(1, int(npt * (1.0 - overlap)))


def _starts(
    n: int,
    npt: int,
    overlap: float,
    gap_indices: ArrayLike | None,
    min_segment_length: int | None,
) -> np.ndarray:
    """The first sample of each window that fits inside a chunk between gaps.

    Raises:
        ValidationError: As `_stride`, or if ``min_segment_length`` is not
            positive.
    """
    stride = _stride(npt, overlap)
    shortest = npt if min_segment_length is None else int(min_segment_length)
    if shortest <= 0:
        msg = f"'min_segment_length' must be positive, got {min_segment_length}"
        raise ValidationError(msg)
    if gap_indices is None:
        splits: list[int] = []
    else:
        gaps = np.asarray(gap_indices, dtype=int).ravel()
        gaps = np.unique(gaps[(gaps >= 0) & (gaps < n - 1)])
        splits = (gaps + 1).tolist()
    starts: list[int] = []
    chunk_start = 0
    for chunk_stop in [*splits, n]:
        length = chunk_stop - chunk_start
        if length >= shortest and length >= npt:
            starts.extend(range(chunk_start, chunk_stop - npt + 1, stride))
        chunk_start = chunk_stop
    return np.asarray(starts, dtype=int)


def _samples_last(xp: ModuleType, axis: int, *series: Any) -> list[Any]:
    """Each series with its samples on the last axis."""
    return [xp.moveaxis(s, axis, -1) for s in series]


def _windows(xp: ModuleType, x: Any, starts: np.ndarray, npt: int) -> Any:
    """(…, N) samples as (…, window, L) windows that start at ``starts``."""
    index = starts[:, None] + np.arange(npt)
    flat = table_like(index.reshape(-1), x, xp)
    rows = xp.take(x, flat, axis=-1)
    return xp.reshape(rows, (*x.shape[:-1], *index.shape))


def _finite(xp: ModuleType, rows: Any) -> Any:
    """Whether every sample of each window is finite, (…, window)."""
    return xp.all(xp.isfinite(rows), axis=-1)

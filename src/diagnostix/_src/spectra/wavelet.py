"""The continuous wavelet transform along one axis, its inverse and significance.

The transform, its inverse and the mothers are functax's (`functax.transform`);
diagnostix keeps the record, the detrending and the statistics on top.
"""

from __future__ import annotations

import dataclasses
import math
from statistics import NormalDist
from typing import Any, cast

import numpy as np
from functax.transform import Mother, cone_of_influence, cwt, icwt
from jaxtyping import Bool, Complex, Float
from pipekit_array.arrays import (
    boolean_like,
    constants_like,
    floating_inputs,
    namespace_of,
    register_record,
    squared_magnitude,
)

from diagnostix._src.functax_calls import functax_errors, require_functax_namespace
from diagnostix._src.reduce import require_axis
from diagnostix._src.spectra.taper import (
    Detrend,
    checked_spacing,
    demean_or_detrend,
    require_samples,
)
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = [
    "WaveletTransform",
    "checked_scales",
    "inverse_wavelet_transform",
    "wavelet_significance",
    "wavelet_transform",
]

#: The mothers of `functax.transform.Mother`, by the name ``mother=`` takes.
MOTHERS = ("morlet", "paul", "dog")


@dataclasses.dataclass(frozen=True, eq=False)
class WaveletTransform:
    """The wavelet coefficients of a series, and what they were made with.

    Under JAX only ``coefficients`` is traced.

    Attributes:
        coefficients: W(s, t), complex, in the unit of the series, with the
            scales and the samples on the last two axes.
        scales: s, ascending, in the unit of the spacing.
        spacing: Δt, the distance or the time between samples.
        mother: The name of the mother wavelet.
        param: Its parameter.
        periodic: Whether the series was taken to repeat.
    """

    coefficients: Complex[Any, "*batch scale n"]
    scales: tuple[float, ...]
    spacing: float
    mother: str
    param: float
    periodic: bool

    @property
    def power(self) -> Float[Any, "*batch scale n"]:
        """|W|², the square of the unit of the series.

        Divided by the scale it is the power of Liu et al. (2007), in which
        waves of one amplitude and different periods are equally high.
        """
        xp = namespace_of(self.coefficients)
        return squared_magnitude(self.coefficients, xp)

    @property
    def period(self) -> Float[np.ndarray, " scale"]:
        """The Fourier period of each scale, on the host."""
        return np.asarray(self.scales) * self._mother.period

    @property
    def inside_cone(self) -> Bool[np.ndarray, "scale n"]:
        """Which coefficients are away from the ends of the series, on the host.

        An end is felt over √2 s (s/√2 for ``"paul"``), where the power of a spike
        there has fallen by a factor of e² (`functax.transform.cone_of_influence`).
        A periodic series has no ends.
        """
        n = self.coefficients.shape[-1]
        largest = cone_of_influence(
            n, self.spacing, self._mother, periodic=self.periodic
        )
        return np.asarray(self.scales)[:, None] <= largest

    @property
    def _mother(self) -> Mother:
        """The mother of the transform, functax's."""
        return Mother(self.mother, self.param)


register_record(
    WaveletTransform,
    meta_fields=("scales", "spacing", "mother", "param", "periodic"),
)


def wavelet_transform(
    x: ArrayLike,
    spacing: float,
    scales: ArrayLike,
    *,
    axis: int = -1,
    mother: str = "morlet",
    param: float | None = None,
    detrend: Detrend = "constant",
    periodic: bool = False,
) -> WaveletTransform:
    """The continuous wavelet transform of a series (Torrence and Compo 1998).

    The transform is `functax.transform.cwt`, of the series with its mean or
    line taken away:

    W(s, t) = ∑ₖ x̂ₖ (2πs/Δt)^½ ψ̂₀(s ωₖ)* exp(i ωₖ t), with x̂ₖ the coefficients of
    the series and ψ̂₀ the transform of the mother, whose energy is 1. White
    noise of variance σ² has a mean power |W|² of σ² at every scale.

    Args:
        x: N ≥ 2 samples of a real series, evenly spaced along ``axis``.
        spacing: Δt, the distance or the time between samples.
        scales: s, concrete, positive and ascending, in the unit of ``spacing``:
            usually from 2 Δt, in steps of a fraction of an octave. The smallest
            ones reach beyond the Nyquist frequency, and are cut there.
        axis: The axis of the samples.
        mother: ``"morlet"``, ``"paul"``, or ``"dog"``, a derivative of a
            Gaussian.
        param: ω₀ of a Morlet (6 if not given), the order of a Paul (4), or the
            derivative (2, the Mexican hat).
        detrend: What to take away first: the mean (``"constant"``), the line
            (``"linear"``) or nothing. A mean left in is a step at both ends.
        periodic: Whether the series repeats. If not, it is padded with zeros to
            twice its length, so that nothing wraps.

    Returns:
        The transform, with the scales and the samples on the last two axes. A
        NaN in a series makes all its coefficients NaN.

    Raises:
        BackendError: If ``x`` is a DataArray, or neither NumPy nor JAX.
        ValidationError: If ``spacing`` or a scale is not positive, the scales
            do not ascend, or ``axis``, ``mother``, ``param`` or ``detrend`` is
            not one of those above.

    Examples:
        >>> import numpy as np
        >>> t = 0.5 * np.arange(256)
        >>> x = np.cos(2.0 * np.pi * t / 8.0)
        >>> out = wavelet_transform(x, 0.5, 2.0 ** np.arange(0.0, 5.0, 0.25))
        >>> peak = int(np.argmax(out.power[:, 128]))
        >>> round(float(out.period[peak]), 2)
        8.26
        >>> int(np.sum(out.inside_cone[peak]))  # of 256
        210
    """
    (step,) = checked_spacing(spacing, 1)
    kind = _mother_of(mother, param)
    s = checked_scales(scales)
    xp, (x,) = floating_inputs(x)
    require_functax_namespace(xp, "wavelet_transform")
    require_axis(x, axis)
    x = xp.moveaxis(x, axis, -1)
    require_samples(x, 1)
    x = demean_or_detrend(xp, x, 1, detrend)
    # W(s, t) = ∑ₖ x̂ₖ (2πs/Δt)^½ ψ̂₀(s ωₖ)* exp(i ωₖ t)
    w = cwt(x, step, s, kind, periodic=periodic)
    return WaveletTransform(
        coefficients=w,
        scales=tuple(s.tolist()),
        spacing=step,
        mother=kind.name,
        # functax's mother holds its parameter as a float once it is built
        param=cast(float, kind.param),
        periodic=periodic,
    )


def inverse_wavelet_transform(
    transform: WaveletTransform, *, band: tuple[float, float] | None = None
) -> Any:
    """A series back from its wavelet coefficients, or a band of periods of it.

    x(t) = (δj Δt^½ / C) ∑ⱼ Re W(sⱼ, t) / sⱼ^½, with δj the octaves between scales
    and C the integral of ψ̂₀(η)/η (Torrence and Compo 1998, eq. 11).

    It is `functax.transform.icwt`, a sum over scales in place of an integral, so
    it is as good as they are dense and wide. The mean is at no scale, and is not
    given back.

    Args:
        transform: The transform, with scales in a geometric sequence.
        band: The shortest and the longest period to keep; all if not given.

    Returns:
        x, with the samples on the last axis.

    Raises:
        ValidationError: If there are fewer than two scales, they are not a
            geometric sequence, or the mother has no such inverse: an odd
            derivative of a Gaussian, or a Morlet with ω₀ < 5.

    Examples:
        >>> import numpy as np
        >>> t = 0.5 * np.arange(256)
        >>> x = np.cos(2.0 * np.pi * t / 8.0) + np.cos(2.0 * np.pi * t / 32.0)
        >>> scales = 0.25 * 2.0 ** np.arange(0.0, 10.0, 0.125)
        >>> out = wavelet_transform(x, 0.5, scales, periodic=True)
        >>> back = inverse_wavelet_transform(out)
        >>> float(np.max(np.abs(back - x))) < 1e-5
        True
        >>> fast = inverse_wavelet_transform(out, band=(4.0, 16.0))
        >>> float(np.max(np.abs(fast - np.cos(2.0 * np.pi * t / 8.0)))) < 0.02
        True
    """
    w = transform.coefficients
    xp = namespace_of(w)
    if band is not None:
        period = transform.period
        kept = (period >= band[0]) & (period <= band[1])
        # the scales out of the band count for nothing in the sum
        kept = boolean_like(kept[:, None], w, xp)
        w = xp.where(kept, w, xp.zeros_like(w))
    scales = np.asarray(transform.scales)
    with functax_errors():
        # x = (δj Δt^½ / C) ∑ⱼ Re W(sⱼ, t) / sⱼ^½
        return icwt(w, transform.spacing, scales, transform._mother)


def wavelet_significance(
    transform: WaveletTransform,
    variance: ArrayLike,
    *,
    lag1: ArrayLike = 0.0,
    confidence: float = 0.95,
) -> Any:
    """The power at each scale that red noise exceeds with a small probability.

    σ² (1 − α²) / (1 + α² − 2α cos(2πΔt/period)) · χ²_q / q, with α the lag-1
    autocorrelation of the noise, and χ²_q the quantile at the confidence for
    q = 2 degrees of freedom, or 1 for the real ``"dog"`` (Torrence and Compo
    1998, eqs. 16–18).

    The probability is that of one coefficient. Of many, the rest exceed it too,
    and neighbours exceed it together.

    Args:
        transform: The transform.
        variance: σ², of the noise or of the series, one per series.
        lag1: α in (−1, 1), one or one per series; 0 is white noise.
        confidence: The probability that noise stays below, in (0, 1).

    Returns:
        The threshold of ``transform.power``, with the scales on the last axis.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If ``confidence`` is not in (0, 1).

    Examples:
        >>> import numpy as np
        >>> x = np.random.default_rng(0).standard_normal(4096)
        >>> out = wavelet_transform(x, 1.0, 2.0 ** np.arange(1.0, 6.0))
        >>> threshold = wavelet_significance(out, np.var(x))
        >>> high = out.power > threshold[:, None]
        >>> round(float(np.mean(high[out.inside_cone])), 2)
        0.05
    """
    if not 0.0 < confidence < 1.0:
        msg = f"'confidence' must be in (0, 1), got {confidence}"
        raise ValidationError(msg)
    w = transform.coefficients
    xp, (sigma2, alpha) = floating_inputs(variance, lag1, params=(w,))
    real = xp.real(w)
    sigma2, alpha = (xp.astype(a, real.dtype)[..., None] for a in (sigma2, alpha))
    degrees = transform._mother.degrees_of_freedom
    if degrees == 2:
        # χ²₂ is exponential of mean 2
        quantile = -2.0 * math.log1p(-confidence)
    else:
        # χ²₁ is the square of a normal draw
        quantile = NormalDist().inv_cdf(0.5 * (1.0 + confidence)) ** 2
    cosine = np.cos(2.0 * np.pi * transform.spacing / transform.period)
    cosine = constants_like(cosine, real, xp)
    # (1 − α²) / (1 + α² − 2α cos(2πΔt/period))
    red = (1.0 - alpha**2) / (1.0 + alpha**2 - 2.0 * alpha * cosine)
    return sigma2 * red * (quantile / degrees)


def checked_scales(scales: ArrayLike) -> Float[np.ndarray, " scale"]:
    """Scales as a host table.

    Raises:
        ValidationError: If they are not 1-D, positive, finite and ascending.
    """
    s = np.asarray(scales, dtype=np.float64)
    if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
        msg = f"'scales' must be 1-D and finite, got shape {s.shape}"
        raise ValidationError(msg)
    if s[0] <= 0.0 or (np.diff(s) <= 0.0).any():
        msg = "'scales' must be positive and ascending"
        raise ValidationError(msg)
    return s


def _mother_of(name: str, param: float | None) -> Mother:
    """functax's mother of a name, with its own parameter if none is given.

    Raises:
        ValidationError: If there is no such mother, or no such parameter.
    """
    if name not in MOTHERS:
        msg = f"'mother' must be one of {', '.join(MOTHERS)}, got {name!r}"
        raise ValidationError(msg)
    with functax_errors():
        return Mother(name, param)

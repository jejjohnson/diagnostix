"""A local isotropic spectrum: the variance about each point, by scale.

The directional transform and its cone are functax's (`functax.transform.cwt_2d`,
`cone_of_influence_2d`); diagnostix averages the power over directions.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
from functax.transform import cone_of_influence_2d, cwt_2d
from jaxtyping import Bool, Float
from pipekit_array.arrays import (
    constants_like,
    floating_inputs,
    register_record,
    squared_magnitude,
)

from diagnostix._src.functax_calls import require_functax_namespace
from diagnostix._src.spectra.taper import (
    Detrend,
    checked_spacing,
    demean_or_detrend,
    require_samples,
)
from diagnostix._src.spectra.wavelet import checked_scales
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = ["LocalSpectrum", "wavelet_power_2d"]


@dataclasses.dataclass(frozen=True, eq=False)
class LocalSpectrum:
    """The density of a field's variance about each point, over wavenumber.

    Under JAX only ``power`` and ``wavenumber`` are traced.

    Attributes:
        wavenumber: k = 1/s of each scale, descending (cycles per unit length).
        power: P(k, y, x), the square of the field's unit per cycle per unit
            length, with the scales, y and x on the last three axes.
        scales: s, ascending, in the unit of the spacing.
        spacing: (Δy, Δx).
        periodic: Whether the field was taken to repeat.
    """

    wavenumber: Float[Any, " scale"]
    power: Float[Any, "*batch scale y x"]
    scales: tuple[float, ...]
    spacing: tuple[float, float]
    periodic: bool

    @property
    def inside_cone(self) -> Bool[np.ndarray, "scale y x"]:
        """Which points are at least √2 s away from the edges, on the host.

        It is `functax.transform.cone_of_influence_2d` of a field with no gaps.
        """
        every = np.ones(self.power.shape[-2:], dtype=bool)
        return cone_of_influence_2d(
            every, self.spacing, self.scales, periodic=self.periodic
        )


register_record(LocalSpectrum, meta_fields=("scales", "spacing", "periodic"))


def wavelet_power_2d(
    x: ArrayLike,
    spacing: float | Sequence[float],
    scales: ArrayLike,
    *,
    n_angles: int = 24,
    detrend: Detrend = "constant",
    periodic: bool = False,
) -> LocalSpectrum:
    """A field's isotropic spectrum about each point, from Morlet wavelets.

    P(1/s, r) = (s / C) ⟨|W(s, θ, r)|²⟩, the mean over directions θ in [0, π), where
    the wavelet of scale s is exp(−2π² |s k − e_θ|²) in the wavenumber plane: a
    wave of length s along e_θ under a Gaussian envelope of standard deviation s.

    C is such that the integral of P over k is the variance, so its mean over the
    plane is an `isotropic_spectrum`, smoothed over about a quarter of k. W is
    `functax.transform.cwt_2d` with k₀ = 1, one direction at a time.

    Args:
        x: A real field that ends in (y, x), on an evenly spaced grid.
        spacing: (Δy, Δx), or one number for both.
        scales: s, the wavelengths, concrete, positive and ascending, in the unit
            of ``spacing``. They are to be well above twice the larger spacing:
            at the Nyquist wavenumber half of a wavelet is missing.
        n_angles: The number of directions. The power of a plane wave at its own
            scale changes with its direction by 4 × 10⁻³ of itself for 16 and
            8 × 10⁻⁷ for 24.
        detrend: What to take away first: the mean (``"constant"``), the plane
            (``"linear"``) or nothing.
        periodic: Whether the field repeats. If not, it is padded with zeros to
            twice its size, so that nothing wraps.

    Returns:
        The spectrum, with the scales, y and x on the last three axes. A NaN in
        a field makes its whole spectrum NaN.

    Raises:
        BackendError: If ``x`` is a DataArray, or neither NumPy nor JAX.
        ValidationError: If ``spacing`` or a scale is not positive, the scales
            do not ascend, or ``n_angles`` is below 1.

    Examples:
        >>> import numpy as np
        >>> y, x = np.mgrid[:64, :64]
        >>> wave = np.cos(2.0 * np.pi * 8.0 * x / 64.0)
        >>> scales = 2.0 ** np.arange(2.0, 4.01, 0.125)
        >>> out = wavelet_power_2d(wave, 1.0, scales, periodic=True)
        >>> density = out.power[:, 10, 20]
        >>> area = -np.trapezoid(density, out.wavenumber)
        >>> round(float(area), 2)  # a²/2
        0.5
    """
    dy, dx = checked_spacing(spacing, 2)
    s = checked_scales(scales)
    if n_angles < 1:
        msg = f"'n_angles' must be at least 1, got {n_angles}"
        raise ValidationError(msg)
    xp, (x,) = floating_inputs(x)
    require_functax_namespace(xp, "wavelet_power_2d")
    require_samples(x, 2)
    x = demean_or_detrend(xp, x, 2, detrend)
    total = None
    # one direction at a time, so that only one is held: θ = π j / n
    for theta in np.pi * np.arange(n_angles) / n_angles:
        # W(s, θ, r), the inverse transform of x̂(k) exp(−2π² |s k − e_θ|²)
        w = cwt_2d(x, (dy, dx), s, [float(theta)], periodic=periodic)
        power = squared_magnitude(w[..., 0, :, :], xp)
        total = power if total is None else total + power
    # P = (s / C) ⟨|W|²⟩
    scale = s[:, None, None] / (_admissibility() * n_angles)
    return LocalSpectrum(
        wavenumber=constants_like(1.0 / s, x, xp),
        power=total * constants_like(scale, x, xp),
        scales=tuple(s.tolist()),
        spacing=(dy, dx),
        periodic=periodic,
    )


def _admissibility() -> float:
    """C = ∫ ⟨|ψ̂(s e)|²⟩ ds/s over every scale, the mean over directions.

    The mean of exp(−4π² |s e − e_θ|²) over θ is exp(−4π² (s² + 1)) I₀(8π² s).
    """
    # the integrand is below e⁻²⁵ of its largest outside
    log_s = np.linspace(np.log(0.15), np.log(2.0), 4001)
    s = np.exp(log_s)
    mean = np.exp(-4.0 * np.pi**2 * (s**2 + 1.0)) * np.i0(8.0 * np.pi**2 * s)
    return float(np.trapezoid(mean, log_s))

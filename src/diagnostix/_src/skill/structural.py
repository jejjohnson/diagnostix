"""Scores of the structure of a field: its gradients, and how far it is shifted."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from jaxtyping import Float, Int
from pipekit_array.arrays import (
    constants_like,
    floating_inputs,
    register_record,
    table_like,
)

from diagnostix._src.columns.derivatives import vertical_derivative
from diagnostix._src.reduce import require_axis
from diagnostix._src.skill.moments import root
from diagnostix._src.spectra.taper import as_complex
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = ["PhaseShift", "gradient_difference", "phase_shift_error"]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class PhaseShift:
    """The whole-cell shift that best aligns a prediction with its reference.

    Attributes:
        shift: s, in cells, one per axis on the last axis, in the order of
            ``axes``: the prediction is the reference moved forward by s.
        residual_rmse: The root mean square of the difference once the
            prediction is moved back by s, in the unit of the fields.
    """

    shift: Int[Any, "... axis"]
    residual_rmse: Float[Any, "..."]


def gradient_difference(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    axes: int | Sequence[int],
    spacing: float | Sequence[float | ArrayLike] = 1.0,
) -> Any:
    """The root mean square difference of the gradients of two fields.

    (⟨∑_d (∂_d ŷ − ∂_d y)²⟩)^½, with ⟨·⟩ the mean over the cells of ``axes`` and
    ∂_d the centred difference along axis d, one-sided at both ends (NumPy's
    ``gradient`` with ``edge_order=1``; on uneven positions, its second-order
    form).

    A constant offset cancels; a shift of a smooth field counts where it
    changes the gradient. It is xrops' ``gradient_difference``, on arrays.

    Args:
        prediction: ŷ, of any unit.
        reference: y, broadcast against ``prediction``.
        axes: The axis or axes to differentiate along and average over.
        spacing: Δ, the distance between cells along every axis; or one entry
            per axis, each a distance or the 1-D host array of the positions
            along it (monotonic, of its length), as xarray's coordinates.

    Returns:
        The score, in the unit of the fields per unit of distance, without
        ``axes``. A NaN gives NaN, where xrops skips it.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If an axis does not exist, is named twice or has
            fewer than 2 cells, or ``spacing`` is none of those above.

    Examples:
        >>> import numpy as np
        >>> x = np.arange(5.0)
        >>> float(gradient_difference(3.0 * x + 1.0, 2.0 * x, axes=0))  # 3 − 2
        1.0
        >>> y, x = np.mgrid[:4, :6].astype(float)
        >>> score = gradient_difference(x + y, x, axes=(0, 1), spacing=(2.0, 1.0))
        >>> float(score)  # ∂ᵧ differs by ½ everywhere
        0.5
    """
    xp, (p, r) = floating_inputs(prediction, reference)
    p, r = xp.broadcast_arrays(p, r)
    named = _axes(p, axes)
    positions = _positions(spacing, [p.shape[axis] for axis in named])
    difference = p - r
    square = xp.zeros_like(difference)
    for axis, z in zip(named, positions, strict=True):
        along = xp.moveaxis(difference, axis, -1)
        # ∂_d (ŷ − y) = ∂_d ŷ − ∂_d y
        derivative = vertical_derivative(along, constants_like(z, along, xp))
        square = square + xp.moveaxis(derivative, -1, axis) ** 2
    return root(xp, xp.mean(square, axis=named))


def phase_shift_error(
    prediction: ArrayLike,
    reference: ArrayLike,
    *,
    axes: int | Sequence[int],
    periodic: bool = False,
) -> PhaseShift:
    """The whole-cell shift that maximises the cross-correlation of two fields.

    s = argmaxₛ ∑ₙ ŷ(n + s) y(n), the circular cross-correlation over the cells
    of ``axes``, computed by FFT, and the RMSE of ŷ(n + s) − y(n).

    It is xrops' ``phase_shift_error``, on arrays. dask has no
    ``take_along_axis``: compute a dask array first.

    Args:
        prediction: ŷ, of any unit.
        reference: y, broadcast against ``prediction``.
        axes: The axis or axes of the image, the ones the shift is along.
        periodic: Whether the axes wrap, as longitude does. If so, s along an
            axis of N cells is in [0, N); if not, the search is still circular
            and s is in (−N/2, N/2], so a large shift of a field that does not
            wrap means little.

    Returns:
        The shift and the residual RMSE, without ``axes``. A NaN makes the
        residual NaN and the shift meaningless (xrops skips the NaN in the
        residual). Ties go to the first maximum in C order, as NumPy's
        ``argmax``.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If an axis does not exist or is named twice.

    Examples:
        >>> import numpy as np
        >>> y = np.exp(-0.5 * ((np.arange(16.0) - 6.0) / 1.5) ** 2)
        >>> out = phase_shift_error(np.roll(y, 3), y, axes=0)
        >>> out.shift, float(out.residual_rmse)
        (array([3]), 0.0)
        >>> phase_shift_error(np.roll(y, -3), y, axes=0, periodic=True).shift
        array([13])
    """
    xp, (p, r) = floating_inputs(prediction, reference)
    p, r = xp.broadcast_arrays(p, r)
    named = _axes(p, axes)
    k = len(named)
    image = tuple(range(-k, 0))
    p, r = (xp.moveaxis(v, named, image) for v in (p, r))
    sizes = tuple(int(n) for n in p.shape[-k:])
    rest = tuple(p.shape[:-k])
    cells = math.prod(sizes)
    # ∑ₙ ŷ(n + s) y(n) = F⁻¹(F(ŷ) F(y)*)
    transform_p = xp.fft.fftn(as_complex(xp, p), axes=image)
    transform_r = xp.fft.fftn(as_complex(xp, r), axes=image)
    correlation = xp.real(xp.fft.ifftn(transform_p * xp.conj(transform_r), axes=image))
    peak = xp.argmax(xp.reshape(correlation, (*rest, cells)), axis=-1)
    strides = [math.prod(sizes[d + 1 :]) for d in range(k)]
    cell = np.arange(cells)
    shifts, source = [], None
    for size, stride in zip(sizes, strides, strict=True):
        offset = (peak // stride) % size
        # the index along this axis of each cell, and of the cell s further on
        index = table_like((cell // stride) % size, peak, xp)
        moved = ((index + offset[..., None]) % size) * stride
        source = moved if source is None else source + moved
        if not periodic:
            offset = xp.where(offset > size // 2, offset - size, offset)
        shifts.append(offset)
    flat_p = xp.reshape(p, (*rest, cells))
    flat_r = xp.reshape(r, (*rest, cells))
    # ŷ(n + s) − y(n)
    aligned = xp.take_along_axis(flat_p, source, axis=-1)
    error = xp.mean((aligned - flat_r) ** 2, axis=-1)
    return PhaseShift(shift=xp.stack(shifts, axis=-1), residual_rmse=root(xp, error))


def _axes(x: Any, axes: int | Sequence[int]) -> tuple[int, ...]:
    """The axes an argument names, each as a non-negative index.

    Raises:
        ValidationError: If one does not exist, or one is named twice.
    """
    named = (axes,) if isinstance(axes, int) else tuple(axes)
    for axis in named:
        require_axis(x, axis)
    resolved = tuple(axis % x.ndim for axis in named)
    if not resolved or len(set(resolved)) < len(resolved):
        msg = f"'axes' must name distinct axes, at least one, got {axes!r}"
        raise ValidationError(msg)
    return resolved


def _positions(
    spacing: float | Sequence[float | ArrayLike], sizes: list[int]
) -> list[np.ndarray]:
    """The positions of the cells along each axis, as host arrays.

    Raises:
        ValidationError: If an axis has fewer than 2 cells, or ``spacing`` is
            not one positive distance, or one distance or monotonic array of
            positions per axis.
    """
    if min(sizes) < 2:
        msg = f"a gradient needs at least 2 cells along each axis, got {sizes}"
        raise ValidationError(msg)
    one = isinstance(spacing, int | float | np.number)
    entries = [spacing] * len(sizes) if one else list(spacing)  # type: ignore[arg-type]
    if len(entries) != len(sizes):
        msg = f"'spacing' must be one entry or {len(sizes)}, got {spacing!r}"
        raise ValidationError(msg)
    positions = []
    for entry, n in zip(entries, sizes, strict=True):
        values = np.asarray(entry, dtype=np.float64)
        if values.ndim == 0:
            values = float(values) * np.arange(n, dtype=np.float64)
            fine = bool(values[1] > 0.0)
        else:
            steps = np.diff(values) if values.shape == (n,) else np.zeros(1)
            fine = bool((steps > 0.0).all() or (steps < 0.0).all())
        if not (fine and np.isfinite(values).all()):
            msg = (
                f"'spacing' along an axis of {n} cells must be a positive distance "
                f"or {n} monotonic positions, got {entry!r}"
            )
            raise ValidationError(msg)
        positions.append(values)
    return positions

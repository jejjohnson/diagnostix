"""The arguments of a function on a grid, collocated or staggered."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import gridax
from pipekit_array.arrays import floating_inputs

from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = ["grid_inputs", "require_collocated", "require_grid"]

#: The grids of a function on a grid: 2-D, every field at the same points.
COLLOCATED = (gridax.CartesianAGrid2D, gridax.SphericalAGrid2D)

#: The 2-D Arakawa C-grids: u at U, v at V, a scalar at T, ghost ring included.
STAGGERED = (gridax.CartesianCGrid2D, gridax.SphericalCGrid2D)


def grid_inputs(
    grid: Any,
    *fields: ArrayLike,
    broadcast: tuple[ArrayLike, ...] = (),
    params: tuple[Any, ...] = (),
    grids: tuple[type, ...] = COLLOCATED,
) -> tuple[ModuleType, list[Any]]:
    """The namespace of a call on a grid, and its fields in one floating dtype.

    Args:
        grid: The grid.
        *fields: Fields that end in the grid's (y, x).
        broadcast: Values that need only broadcast against a field, as a Coriolis
            parameter of each row.
        params: Python floats or 0-d arrays, as in `floating_inputs`.
        grids: The kinds of grid the function takes.

    Returns:
        The namespace, and ``fields`` then ``broadcast`` as arrays.

    Raises:
        BackendError: If a value is a DataArray or of another library.
        ValidationError: If the grid is not one of ``grids``, or a field does not
            end in its shape.
    """
    require_grid(grid, grids)
    xp, arrays = floating_inputs(*fields, *broadcast, params=params)
    for field in arrays[: len(fields)]:
        if tuple(field.shape[-2:]) != grid.shape:
            msg = (
                f"a field on this grid ends in {grid.shape} (y, x), "
                f"got shape {tuple(field.shape)}"
            )
            raise ValidationError(msg)
    return xp, arrays


def require_collocated(grid: Any) -> None:
    """Raise unless a grid is one of `COLLOCATED`.

    Raises:
        ValidationError: If it is not.
    """
    require_grid(grid, COLLOCATED)


def require_grid(grid: Any, grids: tuple[type, ...]) -> None:
    """Raise unless a grid is one of ``grids``.

    Raises:
        ValidationError: If it is not.
    """
    if not isinstance(grid, grids):
        names = " or ".join(kind.__name__ for kind in grids)
        msg = f"'grid' must be a {names}, got {type(grid).__name__}"
        raise ValidationError(msg)

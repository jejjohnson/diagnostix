"""Bins between edges: their check, and which bin each value falls in."""

from __future__ import annotations

from types import ModuleType
from typing import Any

import numpy as np
from pipekit_array.arrays import constants_like

from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = ["edges_table", "membership"]


def edges_table(edges: ArrayLike, name: str = "edges") -> np.ndarray:
    """The edges of the bins as a NumPy table, after their check.

    Raises:
        ValidationError: If they are not 1-D, finite and ascending, at least 2.
    """
    table = np.asarray(edges, dtype=np.float64)
    if table.ndim != 1 or table.size < 2 or not (np.diff(table) > 0.0).all():
        msg = f"'{name}' must be 1-D and ascending, at least 2, got {edges!r}"
        raise ValidationError(msg)
    return table


def membership(values: Any, table: np.ndarray, xp: ModuleType) -> Any:
    """Whether each value is in each bin, (*values, bin).

    A bin holds its lower edge, and the last its upper one too, as in
    `numpy.histogram`. A value outside the edges, or NaN, is in no bin.
    """
    x = values[..., None]
    lower = constants_like(table[:-1], x, xp)
    upper = constants_like(table[1:], x, xp)
    last = constants_like(np.arange(table.size - 1) == table.size - 2, x, xp) > 0
    return (x >= lower) & ((x < upper) | (last & (x == upper)))

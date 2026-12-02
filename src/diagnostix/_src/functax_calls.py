"""What a call into functax needs: a namespace it takes, and its errors as ours.

functax owns the transforms, the filters and the EOF basis that diagnostix builds
its statistics on (jejjohnson/geostack#355). Its base install is NumPy alone and
it imports JAX only when a JAX array arrives, so it runs on NumPy and JAX, and
reads any other array as NumPy.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from types import ModuleType

from functax.exceptions import ValidationError as FunctaxValidationError

from diagnostix.exceptions import BackendError, ValidationError


__all__ = ["FUNCTAX_NAMESPACES", "functax_errors", "require_functax_namespace"]

#: The namespaces of `floating_inputs` that functax gives back in kind.
FUNCTAX_NAMESPACES = frozenset({"numpy", "array_api_compat.numpy", "jax.numpy"})


def require_functax_namespace(xp: ModuleType, name: str) -> None:
    """Refuse a namespace that functax would read as NumPy.

    Args:
        xp: The namespace of the inputs, from `floating_inputs`.
        name: The public function, for the message.

    Raises:
        BackendError: If ``xp`` is neither NumPy nor JAX.
    """
    if xp.__name__ not in FUNCTAX_NAMESPACES:
        msg = f"{name} runs on NumPy and JAX arrays only, got {xp.__name__}"
        raise BackendError(msg)


@contextlib.contextmanager
def functax_errors() -> Generator[None]:
    """Raise a bad argument that functax finds as a `ValidationError` of ours."""
    try:
        yield
    except FunctaxValidationError as err:
        raise ValidationError(str(err)) from err

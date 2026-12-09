"""Installation hints for optional wear-time dependencies."""

from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module


@contextmanager
def require_dependencies(extra: str, *dependencies: str) -> Iterator[None]:
    """Report a missing feature dependency while preserving other import errors."""
    try:
        for dependency in dependencies:
            import_module(dependency)
        yield
    except ModuleNotFoundError as exc:
        if exc.name not in dependencies:
            raise
        python_hint = " Use Python 3.11 or 3.12 for this extra." if extra == "weartime-nn" else ""
        raise ModuleNotFoundError(
            f"Wear-time support requires {exc.name}. Install it with `pip install 'mobgap[{extra}]'`.{python_hint}",
            name=exc.name,
        ) from exc

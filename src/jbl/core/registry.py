"""Name -> class registries, so configs can say ``attack: pair`` instead of an import path.

A component registers itself where it is defined:

    from jbl.core.registry import DEFENSES

    @DEFENSES.register("self_reminder")
    class SelfReminder(PreLayer): ...

and a config builder looks it up with ``DEFENSES.build("self_reminder", **params)``.
Registration happens on import, so the package that defines a component must be imported
first; ``load_components()`` imports all of ours.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def deco(cls: type[T]) -> type[T]:
            if name in self._items and self._items[name] is not cls:
                raise KeyError(
                    f"{self.kind} {name!r} is already registered to {self._items[name].__qualname__}"
                )
            self._items[name] = cls
            return cls

        return deco

    def get(self, name: str) -> type[T]:
        try:
            return self._items[name]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "none"
            raise KeyError(f"unknown {self.kind} {name!r} (registered: {known})") from None

    def build(self, name: str, **kwargs: Any) -> T:
        return self.get(name)(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items


# Typed loosely (Any) to avoid importing the interfaces here; each module registers the right kind.
BACKENDS: Registry[Any] = Registry("backend")
DEFENSES: Registry[Any] = Registry("defense")
ATTACKS: Registry[Any] = Registry("attack")
JUDGES: Registry[Any] = Registry("judge")
DATASETS: Registry[Any] = Registry("dataset")

_COMPONENT_PACKAGES = ("jbl.models", "jbl.defenses", "jbl.attacks", "jbl.judges", "jbl.data")


def load_components() -> None:
    """Import our component packages so their @register decorators run."""
    for pkg in _COMPONENT_PACKAGES:
        importlib.import_module(pkg)

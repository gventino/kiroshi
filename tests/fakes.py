"""A fake device backend for machines without a GPU. Its arrays subclass `numpy.ndarray`, so code written
for any backend runs on them, but they belong to this module: every step output that is not one of them shows
an operation that left the device without going through the backend dispatch."""

from collections.abc import Callable
from types import ModuleType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

import kiroshi as ko

NAME = "fake"


class FakeArray(np.ndarray[Any, np.dtype[Any]]):
    """An array "on the device"."""


def _on_device(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return cast(NDArray[Any], value).view(FakeArray)
    if isinstance(value, tuple):
        return tuple(_on_device(item) for item in cast(tuple[Any, ...], value))
    return value


class FakeModule:
    """NumPy whose functions return device arrays, as CuPy's functions return CuPy arrays."""

    def __init__(self, module: ModuleType) -> None:
        self._module = module

    def __getattr__(self, name: str) -> Any:
        found = getattr(self._module, name)
        if isinstance(found, ModuleType):
            return FakeModule(found)
        if callable(found) and not isinstance(found, type):
            return _returning_device_arrays(cast(Callable[..., Any], found))
        return found


def _returning_device_arrays(function: Callable[..., Any]) -> Callable[..., Any]:
    def call(*args: Any, **kwargs: Any) -> Any:
        return _on_device(function(*args, **kwargs))

    return call


class FakeBackend:
    name = NAME
    module = "fakes"

    def __init__(self) -> None:
        self.synchronized = 0
        self._xp = FakeModule(np)

    @property
    def xp(self) -> Any:
        return self._xp

    def to_device(self, array: NDArray[Any]) -> FakeArray:
        return np.array(array).view(FakeArray)

    def to_host(self, array: Any) -> NDArray[Any]:
        return np.array(np.asarray(array))

    def synchronize(self) -> None:
        self.synchronized += 1


def install() -> FakeBackend:
    ko.backend.register(NAME, FakeBackend.module, FakeBackend)
    found = ko.backend.get(NAME)
    assert isinstance(found, FakeBackend)
    return found

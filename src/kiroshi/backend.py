"""Array backends: where a frame's pixels live, moving them there and back, and running `ops` on them.

`numpy` keeps them in host memory and is the default. `cupy` keeps them on an NVIDIA GPU (install the CuPy
wheel that matches your CUDA version, for example `cupy-cuda12x` or `cupy-cuda13x`). A run moves its input
frame to the backend once and its output back to the host once.

Operations decorated with `device_aware` (every `ops` function that calls OpenCV) run unchanged on host
arrays. Given arrays of another backend, they run the implementation registered for it with `implements`;
if there is none, or it returns `NotImplemented` for these arguments, they run on the CPU: the inputs are
copied to the host and the result back, a `Transfer` is recorded and a `HostFallbackWarning` is issued.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from importlib import import_module
from threading import RLock
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from kiroshi.errors import BackendUnavailableError, HostFallbackWarning

NUMPY = "numpy"
CUPY = "cupy"


@runtime_checkable
class Backend(Protocol):
    """An array library: `xp` is its NumPy-like module, `module` the top-level module of its array type."""

    name: str
    module: str

    @property
    def xp(self) -> Any: ...

    def to_device(self, array: NDArray[Any]) -> Any:
        """A host array copied to this backend."""
        ...

    def to_host(self, array: Any) -> NDArray[Any]:
        """An array of this backend copied to host memory."""
        ...

    def synchronize(self) -> None:
        """Waits for the queued work, so that timings measure the computation and not only its launch."""
        ...


class NumpyBackend:
    """Host memory. Moving to and from it is free."""

    name = NUMPY
    module = "numpy"

    @property
    def xp(self) -> Any:
        return np

    def to_device(self, array: NDArray[Any]) -> NDArray[Any]:
        return np.asarray(array)

    def to_host(self, array: Any) -> NDArray[Any]:
        return np.asarray(array)

    def synchronize(self) -> None:
        return None

    def __repr__(self) -> str:
        return "NumpyBackend()"


class CupyBackend:
    """An NVIDIA GPU through CuPy (the current device). Creating it registers kiroshi's CuPy operations."""

    name = CUPY
    module = "cupy"

    def __init__(self) -> None:
        self._xp = _import_cupy()
        import_module("kiroshi.ops._cupy")

    @property
    def xp(self) -> Any:
        return self._xp

    def to_device(self, array: NDArray[Any]) -> Any:
        return self._xp.asarray(array)

    def to_host(self, array: Any) -> NDArray[Any]:
        return cast(NDArray[Any], self._xp.asnumpy(array))

    def synchronize(self) -> None:
        self._xp.cuda.get_current_stream().synchronize()

    def __repr__(self) -> str:
        return "CupyBackend()"


def _import_cupy() -> Any:
    try:
        cupy = import_module("cupy")
    except ImportError as error:
        raise BackendUnavailableError(
            "the cupy backend needs CuPy: install the wheel for your CUDA version, e.g. cupy-cuda12x or cupy-cuda13x"
        ) from error
    if _device_count(cupy) == 0:
        raise BackendUnavailableError("CuPy is installed but no CUDA device is available")
    return cupy


def _device_count(cupy: Any) -> int:
    try:
        return int(cupy.cuda.runtime.getDeviceCount())
    except cupy.cuda.runtime.CUDARuntimeError:
        return 0


_factories: dict[str, Callable[[], Backend]] = {NUMPY: NumpyBackend, CUPY: CupyBackend}
_modules: dict[str, str] = {"cupy": CUPY}
_instances: dict[str, Backend] = {}
_lock = RLock()


def register(name: str, module: str, factory: Callable[[], Backend]) -> None:
    """Adds an array backend: `module` is the top-level module of its array type, `factory` builds it on first use.

    Not to be confused with `ko.register`, which names steps and functions for pipeline specs.
    """
    with _lock:
        _factories[name], _modules[module] = factory, name
        _instances.pop(name, None)


def get(name: str) -> Backend:
    """The backend called `name`; raises `BackendUnavailableError` if it cannot run here, `KeyError` if unknown."""
    if name not in _factories:
        raise KeyError(f"unknown backend {name!r}; known: {sorted(_factories)}")
    with _lock:
        if name not in _instances:
            _instances[name] = _factories[name]()
        return _instances[name]


def available() -> list[str]:
    """The backends that can run on this machine."""
    return [name for name in _factories if _can_run(name)]


def _can_run(name: str) -> bool:
    try:
        get(name)
    except BackendUnavailableError:
        return False
    return True


def _module_of(value: object) -> str:
    return type(value).__module__.partition(".")[0]


def is_array(value: object) -> bool:
    """Whether `value` is an array of a known backend."""
    return isinstance(value, np.ndarray) or (
        _module_of(value) in _modules and hasattr(value, "shape") and hasattr(value, "dtype")
    )


def name_of(array: Any) -> str:
    """Name of the backend an array belongs to. The module of its type decides, so that a backend's arrays
    may subclass `numpy.ndarray`."""
    if type(array) is np.ndarray:
        return NUMPY
    module = _module_of(array)
    if module in _modules:
        return _modules[module]
    if isinstance(array, np.ndarray):
        return NUMPY
    raise TypeError(f"{type(array).__name__} is not an array of a known backend")


def of(array: Any) -> Backend:
    """The backend an array belongs to."""
    return get(name_of(array))


def xp_of(array: Any) -> Any:
    """The NumPy-like module of an array (`numpy` or `cupy`), for code that runs on any backend."""
    return np if type(array) is np.ndarray else of(array).xp


def arrays_in(value: Any) -> Iterator[Any]:
    """Every array inside `value`: itself, or inside tuples, lists, dicts and dataclasses."""
    if is_array(value):
        yield value
        return
    for item in _items(value):
        yield from arrays_in(item)


def _items(value: Any) -> list[Any]:
    return next((items(value) for holds, items in _ITEMS if holds(value)), list[Any]())


def _is_dataclass_instance(value: object) -> bool:
    return dataclasses.is_dataclass(value) and not isinstance(value, type)


_ITEMS: tuple[tuple[Callable[[Any], bool], Callable[[Any], list[Any]]], ...] = (
    (lambda value: isinstance(value, tuple | list), list),
    (lambda value: isinstance(value, dict), lambda mapping: list(mapping.values())),
    (_is_dataclass_instance, lambda value: [getattr(value, field.name) for field in dataclasses.fields(value)]),
)


def nbytes(value: Any) -> int:
    """Bytes of the arrays inside `value`."""
    return sum(int(array.nbytes) for array in arrays_in(value))


def device_of(*values: Any) -> Backend | None:
    """The backend of the first array inside `values` that is not in host memory, or `None`."""
    for value in values:
        for array in arrays_in(value):
            if type(array) is not np.ndarray and name_of(array) != NUMPY:
                return of(array)
    return None


def move[T](value: T, backend: str) -> T:
    """`value` with every array inside it on `backend` (arrays already there are not copied)."""
    target = get(backend)
    return _map(value, lambda array: _moved(array, target))


def to_host[T](value: T) -> T:
    """`value` with every array inside it in host memory, as NumPy arrays."""
    return move(value, NUMPY)


def _moved(array: Any, target: Backend) -> Any:
    source = of(array)
    return array if source is target else target.to_device(source.to_host(array))


type _Convert = Callable[[Any], Any]
type _Mapper = Callable[[Any, _Convert], Any]


def _map[T](value: T, convert: _Convert) -> T:
    if is_array(value):
        return cast(T, convert(value))
    mapper = _mapper(value)
    return value if mapper is None else cast(T, mapper(value, convert))


def _mapper(value: object) -> _Mapper | None:
    if _is_dataclass_instance(value):
        return _map_dataclass
    return next((mapper for kind, mapper in _MAPPERS if isinstance(value, kind)), None)


def _map_dataclass(value: Any, convert: _Convert) -> Any:
    fields = [field.name for field in dataclasses.fields(value) if field.init]
    return dataclasses.replace(value, **{name: _map(getattr(value, name), convert) for name in fields})


def _map_tuple(value: tuple[Any, ...], convert: _Convert) -> tuple[Any, ...]:
    items = [_map(item, convert) for item in value]
    return type(value)(*items) if hasattr(value, "_fields") else tuple(items)


def _map_list(value: list[Any], convert: _Convert) -> list[Any]:
    return [_map(item, convert) for item in value]


def _map_dict(value: dict[Any, Any], convert: _Convert) -> dict[Any, Any]:
    return {key: _map(item, convert) for key, item in value.items()}


_MAPPERS: tuple[tuple[type, _Mapper], ...] = ((tuple, _map_tuple), (list, _map_list), (dict, _map_dict))


@dataclass(frozen=True, slots=True)
class Transfer:
    """An operation that ran on the CPU during a run on another backend, and the bytes it copied each way."""

    operation: str
    backend: str
    downloaded: int
    uploaded: int


_log: ContextVar[list[Transfer] | None] = ContextVar("kiroshi_transfers", default=None)


@contextmanager
def recording() -> Generator[list[Transfer]]:
    """Collects the transfers made inside the block (nested blocks also report to the enclosing ones)."""
    outer, log = _log.get(), list[Transfer]()
    token = _log.set(log)
    try:
        yield log
    finally:
        _log.reset(token)
        if outer is not None:
            outer.extend(log)


def _record(transfer: Transfer) -> None:
    log = _log.get()
    if log is not None:
        log.append(transfer)


_implementations: dict[tuple[str, str], Callable[..., Any]] = {}


def _key(operation: Callable[..., Any]) -> str:
    return f"{operation.__module__}.{operation.__qualname__}"


def device_aware[**P, R](operation: Callable[P, R]) -> Callable[P, R]:
    """Makes an operation run on the backend of its input arrays (see the module documentation)."""
    key = _key(operation)

    @wraps(operation)
    def dispatch(*args: P.args, **kwargs: P.kwargs) -> R:
        if _plain_host(args) and _plain_host(kwargs.values()):
            return operation(*args, **kwargs)
        device = device_of(args, kwargs)
        if device is None:
            return operation(*args, **kwargs)
        return _on_device(device, key, operation, args, kwargs)

    return dispatch


_SCALARS = (int, float, complex, str, bytes, type(None), np.generic)


def _host_value(value: object) -> bool:
    """A NumPy array (not a subclass, which a backend may use), a scalar or a tuple of scalars."""
    if type(value) is np.ndarray or isinstance(value, _SCALARS):
        return True
    return type(value) is tuple and all(isinstance(item, _SCALARS) for item in cast(tuple[object, ...], value))


def _plain_host(values: Iterable[object]) -> bool:
    """Whether every value is obviously in host memory, so the dispatch can skip looking inside them."""
    return all(_host_value(value) for value in values)


def implements[F: Callable[..., Any]](operation: Callable[..., Any], on: str = CUPY) -> Callable[[F], F]:
    """Registers the decorated function as `operation`'s implementation on the backend `on`. It receives the
    same arguments (arrays already on that backend) and may return `NotImplemented` to fall back to the CPU."""

    def register_implementation(implementation: F) -> F:
        _implementations[(on, _key(operation))] = implementation
        return implementation

    return register_implementation


def implemented(operation: Callable[..., Any], on: str = CUPY) -> bool:
    """Whether `operation` has an implementation on the backend `on` (creating it registers its operations)."""
    return (on, _key(operation)) in _implementations


def _on_device[R](device: Backend, key: str, operation: Callable[..., R], args: Any, kwargs: Any) -> R:
    args, kwargs = move((args, kwargs), device.name)
    implementation = _implementations.get((device.name, key))
    result = NotImplemented if implementation is None else implementation(*args, **kwargs)
    return _on_host(device, key, operation, args, kwargs) if result is NotImplemented else cast(R, result)


def _on_host[R](device: Backend, key: str, operation: Callable[..., R], args: Any, kwargs: Any) -> R:
    host_args, host_kwargs = to_host((args, kwargs))
    result = operation(*host_args, **host_kwargs)
    _record(Transfer(key, device.name, nbytes((args, kwargs)), nbytes(result)))
    warnings.warn(
        f"{key} has no {device.name} implementation for these arguments: it ran on the CPU, "
        "with its inputs copied to the host and its result back",
        HostFallbackWarning,
        stacklevel=3,
    )
    return move(result, device.name)

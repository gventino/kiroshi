"""Caching step outputs, so that pipelines sharing a prefix of steps compute it only once.

Keys are chained: the root frame is hashed once (its arrays and `meta`), and each step's output key is
derived from its input key and the step's fingerprint (function and parameters). No array is hashed
again after the first step. Only plain steps with a `fingerprint` are cached; composite nodes are not.
"""

import hashlib
import os
import pickle
import tempfile
from collections import OrderedDict
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from threading import Lock
from typing import Any, Protocol, cast, runtime_checkable
from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from kiroshi import backend
from kiroshi.core.frame import Frame
from kiroshi.core.node import Node

_keys: WeakKeyDictionary[Frame, str] = WeakKeyDictionary()
_keys_lock = Lock()
_PLAIN = (int, float, complex, str, bytes, bool, type(None), tuple, frozenset, Enum, range, slice)


@runtime_checkable
class Cache(Protocol):
    def get(self, key: str) -> Frame | None: ...

    def put(self, key: str, frame: Frame) -> None: ...


def _digest(*parts: bytes) -> str:
    hasher = hashlib.blake2b(digest_size=16)
    for part in parts:
        hasher.update(part)
    return hasher.hexdigest()


def content_key(frame: Frame) -> str:
    """Hash of every array (with its backend, so results computed on the CPU and on a GPU never mix) and of
    `meta`. Computed only for frames that did not come out of a cached step."""
    arrays = [frame.image, frame.mask, frame.contour, frame.reference, *frame.extras.values()]
    parts = [_array_part(array) for array in arrays if array is not None]
    names = repr(sorted(frame.extras)).encode()
    return _digest(*parts, names, repr(sorted(frame.meta.items())).encode())


def _array_part(array: Any) -> bytes:
    where = backend.name_of(array)
    described = str((array.shape, array.dtype)) + ("" if where == backend.NUMPY else where)
    return backend.of(array).to_host(array).tobytes() + described.encode()


def key_of(frame: Frame) -> str:
    """The frame's key: remembered if it came out of a cached step, otherwise its content hash."""
    with _keys_lock:
        known = _keys.get(frame)
    return known or remember(frame, content_key(frame))


def remember(frame: Frame, key: str) -> str:
    """Associates `key` with `frame` unless it already has one (a frame's content never changes)."""
    with _keys_lock:
        return _keys.setdefault(frame, key)


def fingerprint(node: Node) -> str | None:
    """What identifies a step's computation, or `None` if it should not be cached."""
    value = getattr(node, "fingerprint", None)
    return value if isinstance(value, str) else None


def function_identity(fn: Callable[..., Any]) -> str | None:
    """Module, name, code and captured values of a function; `None` if a captured value cannot be identified.

    The code is part of the identity, so editing a step invalidates its cached results (also on disk), and
    two lambdas or nested functions with the same name but different code or captured values never collide.
    """
    name = f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', repr(fn))}"
    code = getattr(fn, "__code__", None)
    values = [value_key(value) for value in _captured(fn)]
    if None in values:
        return None
    return (
        name if code is None else f"{name}:{_code_digest(code)}:{_digest(*(str(value).encode() for value in values))}"
    )


def _code_digest(code: Any) -> str:
    return _digest(code.co_code, repr(code.co_consts).encode(), repr(code.co_names).encode())


def _captured(fn: Callable[..., Any]) -> list[Any]:
    """Closure values and default arguments: what a function depends on besides its code."""
    closure = [cell.cell_contents for cell in getattr(fn, "__closure__", None) or ()]
    defaults = list(getattr(fn, "__defaults__", None) or ())
    keyword_defaults: list[Any] = list(cast(dict[str, Any], getattr(fn, "__kwdefaults__", None) or {}).values())
    return closure + defaults + keyword_defaults


def value_key(value: Any) -> str | None:
    """A stable description of a captured value, or `None` if it has none."""
    if isinstance(value, np.ndarray):
        array = cast(NDArray[Any], value)
        return _digest(array.tobytes(), str((array.shape, array.dtype)).encode())
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    if callable(value):
        return function_identity(cast(Callable[..., Any], value))
    return repr(cast(object, value)) if isinstance(value, _PLAIN) else None


def step_key(input_key: str, node_fingerprint: str) -> str:
    return _digest(input_key.encode(), node_fingerprint.encode())


GIB = 1 << 30


def frame_bytes(frame: Frame) -> int:
    return sum(array.nbytes for array in frame.arrays())


class _Counted:
    """Hit and miss counters shared by the caches."""

    def __init__(self) -> None:
        self.hits = self.misses = 0

    def _count(self, hit: bool) -> None:
        if hit:
            self.hits += 1
        else:
            self.misses += 1


class MemoryCache(_Counted):
    """In-process cache; the least recently used frames are evicted beyond `max_bytes` (arrays' sizes)."""

    def __init__(self, max_bytes: int | None = 2 * GIB) -> None:
        super().__init__()
        self.max_bytes = max_bytes
        self.bytes = 0
        self._items: OrderedDict[str, Frame] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Frame | None:
        with self._lock:
            frame = self._items.get(key)
            self._count(frame is not None)
            if frame is not None:
                self._items.move_to_end(key)
            return frame

    def put(self, key: str, frame: Frame) -> None:
        with self._lock:
            if key in self._items:
                self.bytes -= frame_bytes(self._items.pop(key))
            self._items[key] = frame
            self.bytes += frame_bytes(frame)
            self._evict()

    def _evict(self) -> None:
        while self.max_bytes is not None and self.bytes > self.max_bytes and len(self._items) > 1:
            _, oldest = self._items.popitem(last=False)
            self.bytes -= frame_bytes(oldest)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self.bytes = 0

    def stats(self) -> dict[str, int]:
        return {"entries": len(self._items), "bytes": self.bytes, "hits": self.hits, "misses": self.misses}

    def __len__(self) -> int:
        return len(self._items)


class DiskCache(_Counted):
    """Pickled frames in a folder, shared between processes and runs (writes are atomic).

    With `max_bytes`, the least recently used files are deleted when the folder grows beyond it.
    """

    def __init__(self, folder: str | Path, max_bytes: int | None = None) -> None:
        super().__init__()
        self.folder, self.max_bytes = Path(folder), max_bytes
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.folder / f"{key}.pkl"

    def get(self, key: str) -> Frame | None:
        path = self._path(key)
        self._count(path.exists())
        if not path.exists():
            return None
        os.utime(path)  # recently used
        with path.open("rb") as file:
            frame: Frame = pickle.load(file)  # only frames this library wrote
        return frame

    def put(self, key: str, frame: Frame) -> None:
        handle, temporary = tempfile.mkstemp(dir=self.folder, suffix=".tmp")
        with os.fdopen(handle, "wb") as file:
            pickle.dump(frame, file, protocol=pickle.HIGHEST_PROTOCOL)
        Path(temporary).replace(self._path(key))
        if self.max_bytes is not None:
            self._evict(self.max_bytes)

    def _files(self) -> list[Path]:
        return sorted(self.folder.glob("*.pkl"), key=lambda path: path.stat().st_mtime)

    def _evict(self, limit: int) -> None:
        files = self._files()
        total = sum(path.stat().st_size for path in files)
        for path in files[:-1]:  # never the newest one
            if total <= limit:
                return
            total -= path.stat().st_size
            path.unlink(missing_ok=True)

    def clear(self) -> None:
        for path in self.folder.glob("*.pkl"):
            path.unlink(missing_ok=True)

    def stats(self) -> dict[str, int]:
        files = self._files()
        return {
            "entries": len(files),
            "bytes": sum(path.stat().st_size for path in files),
            "hits": self.hits,
            "misses": self.misses,
        }

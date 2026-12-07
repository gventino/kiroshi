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
from pathlib import Path
from threading import Lock
from typing import Protocol, runtime_checkable
from weakref import WeakKeyDictionary

from kiroshi.core.frame import Frame
from kiroshi.core.node import Node

_keys: WeakKeyDictionary[Frame, str] = WeakKeyDictionary()
_keys_lock = Lock()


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
    """Hash of every array and of `meta` (computed only for frames that did not come out of a cached step)."""
    arrays = [frame.image, frame.mask, frame.contour, frame.reference, *frame.extras.values()]
    parts = [array.tobytes() + str((array.shape, array.dtype)).encode() for array in arrays if array is not None]
    names = repr(sorted(frame.extras)).encode()
    return _digest(*parts, names, repr(sorted(frame.meta.items())).encode())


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


def step_key(input_key: str, node_fingerprint: str) -> str:
    return _digest(input_key.encode(), node_fingerprint.encode())


class MemoryCache:
    """In-process cache, least recently used entries evicted beyond `max_items` (`None`: unbounded)."""

    def __init__(self, max_items: int | None = 10_000) -> None:
        self.max_items = max_items
        self._items: OrderedDict[str, Frame] = OrderedDict()
        self._lock = Lock()
        self.hits = self.misses = 0

    def get(self, key: str) -> Frame | None:
        with self._lock:
            frame = self._items.get(key)
            self._count(frame is not None)
            if frame is not None:
                self._items.move_to_end(key)
            return frame

    def put(self, key: str, frame: Frame) -> None:
        with self._lock:
            self._items[key] = frame
            self._items.move_to_end(key)
            while self.max_items is not None and len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def _count(self, hit: bool) -> None:
        if hit:
            self.hits += 1
        else:
            self.misses += 1

    def __len__(self) -> int:
        return len(self._items)


class DiskCache:
    """Pickled frames in a folder; shared between processes and runs (writes are atomic)."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.folder / f"{key}.pkl"

    def get(self, key: str) -> Frame | None:
        path = self._path(key)
        if not path.exists():
            return None
        with path.open("rb") as file:
            frame: Frame = pickle.load(file)  # only frames this library wrote
        return frame

    def put(self, key: str, frame: Frame) -> None:
        handle, temporary = tempfile.mkstemp(dir=self.folder, suffix=".tmp")
        with os.fdopen(handle, "wb") as file:
            pickle.dump(frame, file, protocol=pickle.HIGHEST_PROTOCOL)
        Path(temporary).replace(self._path(key))

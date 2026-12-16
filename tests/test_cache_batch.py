from collections.abc import Callable
from multiprocessing import get_all_start_methods
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import kiroshi as ko
from kiroshi import cache, ops
from kiroshi.types import Image
from steps import increment

calls: list[str] = []


@ko.step
def counted_blur(frame: ko.Frame) -> ko.Frame:
    calls.append("blur")
    return frame.replace(image=ops.filters.gaussian(frame.image, 2))


@ko.step
def counted_threshold(frame: ko.Frame) -> ko.Frame:
    calls.append("threshold")
    return frame.replace(mask=frame.image.mean(axis=-1) > 100)


@pytest.fixture(autouse=True)
def reset_calls() -> None:
    calls.clear()


def image_frame(seed: int = 0) -> ko.Frame:
    return ko.Frame(image=np.random.default_rng(seed).integers(0, 256, (32, 32, 3), dtype=np.uint8))


def test_shared_prefixes_are_computed_once() -> None:
    memory = ko.MemoryCache()
    pipeline = ko.Pipeline.linear([counted_blur, counted_threshold.with_flag("threshold")])
    frame = image_frame()
    with ko.context(cache=memory):
        first = ko.run(pipeline, frame)
        ko.run(pipeline, frame, flags={"threshold": False})
        again = ko.run(pipeline, frame)
    assert calls == ["blur", "threshold"]
    assert again.mask is first.mask and memory.hits == 3 and len(memory) == 2


def test_equal_content_shares_the_cache_and_parameters_do_not() -> None:
    memory = ko.MemoryCache()
    blur = ko.apply(ops.filters.gaussian, sigma=2)
    with ko.context(cache=memory):
        ko.run(blur, image_frame(0))
        ko.run(blur, image_frame(0))  # another object with the same content
        ko.run(blur.model_copy(update={"kwargs": {"sigma": 3}}), image_frame(0))
        ko.run(blur, image_frame(1))
    assert (memory.hits, memory.misses) == (1, 3)


def test_nested_functions_are_identified_by_code_and_captured_values() -> None:
    def scaled(factor: float) -> ko.Apply:
        def multiply(image: Image) -> Image:
            return image * factor

        return ko.apply(multiply)

    assert scaled(2.0).fingerprint == scaled(2.0).fingerprint != scaled(3.0).fingerprint
    lock = object()  # a captured value without a stable description

    def opaque(image: Image) -> Image:
        assert lock is not None
        return image

    assert ko.apply(opaque).fingerprint is None
    identity: Callable[[Image], Image] = lambda image: image  # noqa: E731
    assert ko.apply(identity).fingerprint is not None
    assert counted_blur.fingerprint is not None and ko.apply(ops.filters.gaussian, sigma=1).fingerprint is not None


def test_memory_cache_evicts_least_recently_used() -> None:
    frames = [image_frame(seed) for seed in range(3)]
    memory = ko.MemoryCache(max_bytes=2 * frames[0].image.nbytes)
    for index, frame in enumerate(frames):
        memory.put(str(index), frame)
    assert memory.get("0") is None and memory.get("2") is frames[2] and len(memory) == 2


def test_disk_cache_round_trip(tmp_path: Path) -> None:
    disk = ko.DiskCache(tmp_path / "cache")
    with ko.context(cache=disk):
        first = ko.run(counted_blur, image_frame())
        second = ko.run(counted_blur, image_frame())
    assert calls == ["blur"] and np.array_equal(first.image, second.image)
    assert disk.get("missing") is None


def test_content_key_depends_on_every_field() -> None:
    base = image_frame()
    keys = {
        cache.content_key(base),
        cache.content_key(base.with_meta(a=1)),
        cache.content_key(base.with_extra("x", np.zeros(2))),
        cache.content_key(base.replace(mask=np.zeros((32, 32), bool))),
    }
    assert len(keys) == 4 and cache.content_key(base) == cache.content_key(image_frame())


@pytest.mark.parametrize("executor", [ko.exec.Serial(), ko.exec.Thread(workers=2), ko.exec.Process(workers=2)])
def test_run_batch_keeps_order_ids_and_flags(executor: ko.exec.Executor) -> None:
    samples = [ko.Sample(id=f"s{i}", frame=image_frame(i).with_meta(n=i)) for i in range(4)]
    pipeline = ko.Pipeline.linear([increment, increment.with_flag("twice")])
    results = ko.run_batch(pipeline, samples, flags={"twice": False}, executor=executor)
    assert [sample.id for sample in results] == ["s0", "s1", "s2", "s3"]
    assert [sample.frame.meta["n"] for sample in results] == [1, 2, 3, 4]


def test_run_batch_with_a_shared_disk_cache(tmp_path: Path) -> None:
    samples = [ko.Sample(id=str(i), frame=image_frame(i)) for i in range(3)]
    disk = ko.DiskCache(tmp_path)
    ko.run_batch(counted_blur, samples, executor=ko.exec.Process(workers=2), cache=disk)
    ko.run_batch(counted_blur, samples, cache=disk)
    assert calls == []  # the first run happened in the workers, the second one only read the cache
    assert len(list(tmp_path.glob("*.pkl"))) == 3


def test_memory_cache_limits_bytes_and_reports(tmp_path: Path) -> None:
    frames = [image_frame(seed) for seed in range(3)]
    memory = ko.MemoryCache(max_bytes=frames[0].image.nbytes)
    for index, frame in enumerate(frames):
        memory.put(str(index), frame)
    assert len(memory) == 1 and memory.get("2") is frames[2] and memory.get("0") is None
    assert memory.stats() == {"entries": 1, "bytes": frames[0].image.nbytes, "hits": 1, "misses": 1}
    memory.clear()
    assert len(memory) == 0 and memory.bytes == 0


def test_disk_cache_limits_size_clears_and_reports(tmp_path: Path) -> None:
    frames = [image_frame(seed) for seed in range(3)]
    unlimited = ko.DiskCache(tmp_path / "a")
    unlimited.put("x", frames[0])
    one_file = unlimited.stats()["bytes"]
    disk = ko.DiskCache(tmp_path / "b", max_bytes=int(one_file * 1.5))
    for index, frame in enumerate(frames):
        disk.put(str(index), frame)
    assert disk.stats()["entries"] == 1 and disk.get("2") is not None and disk.get("0") is None
    assert (disk.hits, disk.misses) == (1, 1)
    disk.clear()
    assert disk.stats()["entries"] == 0


def test_editing_a_function_changes_its_identity() -> None:
    namespace: dict[str, Any] = {}
    exec("def f(image):\n    return image + 1", namespace)
    before = ko.apply(namespace["f"]).fingerprint
    exec("def f(image):\n    return image + 2", namespace)
    assert before is not None and before != ko.apply(namespace["f"]).fingerprint


def test_device_aware_operations_keep_identities_of_their_own() -> None:
    # every wrapped op shares the wrapper's code: the identity must still come from the op it wraps
    wrapped = [ops.filters.gaussian, ops.filters.box, ops.filters.median, ops.threshold.otsu_value]
    identities = [cache.function_identity(operation) for operation in wrapped]
    assert None not in identities and len(set(identities)) == len(wrapped)
    assert identities[0] == cache.function_identity(ops.filters.gaussian)
    namespace: dict[str, Any] = {}
    exec("def f(image):\n    return image + 1", namespace)
    before = cache.function_identity(ko.backend.device_aware(namespace["f"]))
    exec("def f(image):\n    return image + 2", namespace)
    assert before != cache.function_identity(ko.backend.device_aware(namespace["f"]))


def test_process_workers_start_with_a_method_this_platform_has() -> None:
    assert ko.exec.START_METHOD in get_all_start_methods() and ko.exec.START_METHOD != "fork"

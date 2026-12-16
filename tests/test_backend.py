"""Backends: the NumPy backend, and runs on every device this machine has (a fake one everywhere, CuPy with an
NVIDIA GPU) that check every step stays on the device."""

import warnings
from collections.abc import Callable, Iterator
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

import kiroshi as ko
from fakes import NAME, FakeArray, FakeBackend, install
from kiroshi import ops
from kiroshi.errors import BackendUnavailableError, HostFallbackWarning
from kiroshi.profiling import TOTAL
from shapes import disk, frame_with_disk, rgb_with_disk


@pytest.fixture
def fake() -> FakeBackend:
    return install()


DEVICES = [
    NAME,
    pytest.param(
        ko.backend.CUPY,
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(ko.backend.CUPY not in ko.backend.available(), reason="needs CuPy and an NVIDIA GPU"),
        ],
    ),
]


@pytest.fixture(params=DEVICES)
def device(request: pytest.FixtureRequest) -> str:
    """Every device this machine has: the fake one always, CuPy with an NVIDIA GPU."""
    name: str = request.param
    if name == NAME:
        install()
    return name


@pytest.fixture
def quiet() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HostFallbackWarning)
        yield


def segment() -> ko.Machine:
    return ko.Pipeline.linear(
        [
            ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
            ko.apply(ops.filters.gaussian, sigma=2).on("extras.s"),
            ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
            ko.apply(ops.morph.opening, size=3).on("mask"),
            ko.apply(ops.regions.fill_holes).on("mask"),
            ko.apply(ops.regions.largest).on("mask"),
            ko.apply(ops.contour.find).on("mask", into="contour"),
        ],
        name="segment",
    )


def test_numpy_is_always_available_and_moving_to_it_is_free() -> None:
    assert ko.backend.NUMPY in ko.backend.available()
    image, frame = rgb_with_disk(), frame_with_disk()
    assert ko.backend.move(image, ko.backend.NUMPY) is image
    assert frame.to(ko.backend.NUMPY) is frame and frame.backend == ko.backend.NUMPY
    assert ko.backend.xp_of(image) is np and ko.backend.device_of(image, (image, 3)) is None
    with pytest.raises(KeyError, match="unknown backend"):
        ko.backend.get("tpu")


def test_an_unavailable_backend_fails_when_the_run_is_set_up() -> None:
    if ko.backend.CUPY in ko.backend.available():
        pytest.skip("CuPy and a GPU are available here")
    with pytest.raises(BackendUnavailableError), ko.context(backend=ko.backend.CUPY):
        pass


def test_arrays_are_found_and_moved_inside_containers(fake: FakeBackend) -> None:
    found = ops.regions.components(disk())
    moved, pair = ko.backend.move(found, NAME), ko.backend.move({"pair": (disk(), 3)}, NAME)["pair"]
    assert isinstance(moved.labels, FakeArray) and isinstance(pair[0], FakeArray) and pair[1] == 3
    assert ko.backend.device_of(3, [pair]) is fake and ko.backend.nbytes(pair) == disk().nbytes
    back = ko.backend.to_host(moved)
    assert type(back.labels) is np.ndarray and np.array_equal(back.labels, found.labels)


def test_frames_move_validate_and_describe_their_backend(fake: FakeBackend) -> None:
    frame = ko.Frame(image=rgb_with_disk(), mask=disk()).with_extra("s", np.ones((64, 64), np.float32))
    on_device = frame.to(NAME)
    assert on_device.backend == NAME and isinstance(on_device.extra("s"), FakeArray)
    assert on_device.to(NAME) is on_device and "on fake" in on_device.describe()
    assert on_device.validated().backend == NAME
    back = on_device.to(ko.backend.NUMPY)
    assert back.mask is not None and np.array_equal(back.mask, disk()) and not back.image.flags.writeable
    measured = frame.with_meta(parts=ops.regions.components(disk()), label="disk")
    moved = measured.to(NAME)
    assert isinstance(moved.meta["parts"].labels, FakeArray) and moved.meta["label"] == "disk"
    assert type(moved.to(ko.backend.NUMPY).meta["parts"].labels) is np.ndarray


def test_frames_still_reject_values_that_are_not_arrays() -> None:
    with pytest.raises(ValidationError, match="image must be an array"):
        ko.Frame(image=cast(Any, [[0, 1]]))
    with pytest.raises(ValidationError, match=r"extras\.n must be an array"):
        ko.Frame(image=rgb_with_disk(), extras={"n": cast(Any, 3)})


def test_an_operation_without_implementation_runs_on_the_cpu_and_says_so(fake: FakeBackend) -> None:
    image = ko.backend.move(rgb_with_disk(), NAME)
    with ko.backend.recording() as transfers, pytest.warns(HostFallbackWarning, match="filters.median"):
        result = ops.filters.median(image, 5)
    assert isinstance(result, FakeArray) and np.array_equal(result, ops.filters.median(rgb_with_disk(), 5))
    assert [transfer.operation for transfer in transfers] == ["kiroshi.ops.filters.median"]
    assert transfers[0].downloaded == transfers[0].uploaded == image.nbytes


def test_implementations_run_on_the_device_and_may_decline(fake: FakeBackend) -> None:
    sizes: list[int] = []

    @ko.backend.implements(ops.filters.box, on=NAME)
    def box(image: NDArray[Any], size: int) -> Any:
        sizes.append(size)
        return NotImplemented if size > 5 else np.zeros_like(image)

    image = ko.backend.move(rgb_with_disk(), NAME)
    with warnings.catch_warnings():
        warnings.simplefilter("error", HostFallbackWarning)
        assert not ops.filters.box(image, 3).any()
    with pytest.warns(HostFallbackWarning):
        assert ops.filters.box(image, 9).any()
    assert sizes == [3, 9] and ko.backend.implemented(ops.filters.box, on=NAME)
    assert not ko.backend.implemented(ops.filters.median, on=NAME)


STEP_OPERATIONS: dict[str, Callable[..., Any]] = {
    "channel": ops.color.channel,
    "gaussian": ops.filters.gaussian,
    "otsu": ops.threshold.otsu_value,
    "opening": ops.morph.morphology,
    "fill_holes": ops.regions.fill_holes,
    "largest": ops.regions.components,
    "find": ops.contour.find,
}


def expected_fallbacks(device: str) -> dict[str, list[str]]:
    """The operation each step falls back with on `device`: none where the device implements it."""
    return {
        step: [] if ko.backend.implemented(operation, on=device) else [operation.__name__]
        for step, operation in STEP_OPERATIONS.items()
    }


@pytest.mark.usefixtures("quiet")
def test_a_run_keeps_every_step_on_the_device_and_returns_to_the_host(device: str) -> None:
    frame = frame_with_disk()
    expected = ko.run(segment(), frame)
    result = ko.run(segment(), frame, backend=device)
    assert result.backend == ko.backend.NUMPY and type(result.mask) is np.ndarray
    assert result.contour is not None and expected.mask is not None and expected.contour is not None
    assert np.mean(result.mask != expected.mask) < 1e-3
    recorded = ko.trace(segment(), frame, backend=device)
    assert all(ko.backend.name_of(array) == device for event in recorded.leaves() for array in event.frame.arrays())
    found = ko.backend.get(device)
    assert not isinstance(found, FakeBackend) or found.synchronized > 0


@pytest.mark.usefixtures("quiet")
def test_arrays_inside_meta_also_return_to_the_host(device: str) -> None:
    measured = ko.Pipeline.linear(
        [
            ko.apply(ops.color.to_gray).on("image", into="extras.gray"),
            ko.apply(ops.threshold.otsu, above=False).on("extras.gray", into="mask"),
            ko.apply(ops.regions.components).on("mask", into="meta.parts"),
            ko.apply(ops.contour.find).on("mask", into="meta.outline"),
        ],
        name="measured",
    )
    result = ko.run(measured, frame_with_disk(), backend=device)
    parts, outline = result.meta["parts"], result.meta["outline"]
    assert type(parts.labels) is np.ndarray and type(parts.areas) is np.ndarray and parts.count == 1
    assert type(outline) is np.ndarray


@pytest.mark.usefixtures("quiet")
def test_fallbacks_are_traced_per_step_and_counted_in_tables(device: str) -> None:
    recorded = ko.trace(segment(), frame_with_disk(), backend=device)
    fell_back = {event.name: [t.operation.rsplit(".", 1)[1] for t in event.transfers] for event in recorded.leaves()}
    expected = expected_fallbacks(device)
    count = sum(len(operations) for operations in expected.values())
    assert fell_back == expected and fell_back["find"] == ["find"]
    assert len(recorded.tree().transfers) == len(recorded.transfers()) == count
    table = ko.tables.of_trace(recorded)
    assert table["transfers"].iloc[0] == count
    assert table["transfers"].iloc[1:].tolist() == [len(operations) for operations in expected.values()]
    numpy_trace = ko.trace(segment(), frame_with_disk())
    assert not numpy_trace.transfers() and not ko.tables.of_trace(numpy_trace)["transfers"].any()


def test_fallback_warnings_name_the_operation(device: str) -> None:
    with pytest.warns(HostFallbackWarning) as caught:
        ko.run(segment(), frame_with_disk(), backend=device)
    assert any("ops.contour.find " in str(warning.message) for warning in caught)


@pytest.mark.usefixtures("quiet")
def test_cache_entries_never_mix_backends(device: str) -> None:
    cache = ko.MemoryCache()
    frame = frame_with_disk()
    with ko.context(cache=cache):
        ko.run(segment(), frame)
        ko.run(segment(), frame, backend=device)
    assert cache.hits == 0
    with ko.context(cache=cache):
        ko.run(segment(), frame, backend=device)
    assert cache.hits > 0


@pytest.mark.usefixtures("quiet")
def test_batches_and_experiments_take_the_backend(device: str) -> None:
    samples = [ko.Sample(id=str(index), frame=frame_with_disk().replace(reference=disk())) for index in range(2)]
    results = ko.run_batch(segment(), samples, backend=device, executor=ko.exec.Thread(2))
    assert [result.frame.backend for result in results] == [ko.backend.NUMPY] * 2
    with ko.context(backend=device):
        traces = ko.trace_batch(segment(), samples)
    assert all(trace.transfers() for trace in traces)
    table = ko.Experiment(segment(), [ko.Variant(label="base")]).run(samples, backend=device)
    assert table.data["dice"].min() > 0.9


@pytest.mark.usefixtures("quiet")
def test_profile_compares_backends_step_by_step(device: str) -> None:
    table = ko.profile(segment(), frame_with_disk(), backends=[ko.backend.NUMPY, device], repeat=2)
    assert isinstance(table, pd.DataFrame) and table.index[-1] == TOTAL
    columns = ["numpy ms", "numpy fallbacks", f"{device} ms", f"{device} fallbacks", f"{device} speedup"]
    assert list(table.columns) == columns and table["numpy fallbacks"].sum() == 0
    expected = sum(len(operations) for operations in expected_fallbacks(device).values())
    assert table.loc["segment / find", f"{device} fallbacks"] == 1
    assert table.loc[TOTAL, f"{device} fallbacks"] == expected and (table["numpy ms"] > 0).all()


def test_morphology_by_name_matches_the_shortcuts() -> None:
    mask = disk() | (np.arange(64 * 64).reshape(64, 64) % 97 == 0)
    assert np.array_equal(ops.morph.morphology(mask, ops.morph.Operation.OPEN, 3), ops.morph.opening(mask, 3))
    assert np.array_equal(ops.morph.morphology(mask, ops.morph.Operation.TOP_HAT, 5), ops.morph.top_hat(mask, 5))
    assert ops.morph.morphology(mask, ops.morph.Operation.ERODE, 0) is mask

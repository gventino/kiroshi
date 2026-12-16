"""CPU against GPU for kiroshi's operations: the measurements behind DESIGN.md section 10.

`kiroshi cupy` is the library itself: the same `ops` call given CuPy arrays (operations without a GPU version
fall back to the CPU, which this benchmark shows rather than hides). `stacked` is a prototype of batched
execution (one kernel over a stack of images), which the library does not do yet. `opencl` is OpenCV's
transparent API (`cv2.UMat`). Run with `just bench`; results go to `bench/results/`.
"""

# The OpenCL cases return OpenCV's results unconverted (cv2.UMat), which OpenCV types as unknown.
# pyright: reportUnknownLambdaType=false

import argparse
import json
import platform
import statistics
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import cv2
import numpy as np
import pandas as pd

import kiroshi as ko
from kiroshi import ops
from kiroshi.errors import HostFallbackWarning

cp: Any = ko.backend.get(ko.backend.CUPY).xp
ndimage: Any = import_module("cupyx.scipy.ndimage")

SIZES = {"0.25mp": (512, 512), "1mp": (1024, 1024), "6mp": (2000, 3000), "12mp": (3000, 4000)}
RESULTS = Path(__file__).parent / "results"
SATURATION = ops.color.Channel.SATURATION
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
SQUARE = np.ones((3, 3), bool)
OPENING = ops.morph.kernel(15)

type Fn = Callable[[Any], Any]


def synthetic(height: int, width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width * rng.uniform(0.4, 0.6), height * rng.uniform(0.4, 0.6)
    angle = np.arctan2(y - cy, x - cx)
    wobble = 1 + 0.15 * np.sin(5 * angle + rng.uniform(0, 6)) + 0.08 * np.sin(11 * angle)
    radius = np.hypot((x - cx) / (0.22 * width), (y - cy) / (0.18 * height)) / wobble
    lesion = 1 / (1 + np.exp((radius - 1) * 12))
    skin = np.array([228, 186, 165], np.float32)
    mole = np.array([120, 70, 50], np.float32)
    image = skin * (1 - lesion[..., None]) + mole * lesion[..., None]
    image += rng.normal(0, 10, image.shape).astype(np.float32)
    for _ in range(6):
        speck = np.hypot(x - rng.uniform(0, width), y - rng.uniform(0, height)) < rng.uniform(4, 25)
        image[speck] *= 0.5
    return np.clip(image, 0, 255).astype(np.uint8)


def segment(rgb: Any) -> Any:
    smooth = ops.filters.gaussian(ops.color.channel(rgb, SATURATION), 8)
    return ops.regions.largest(ops.regions.fill_holes(ops.threshold.otsu(smooth)))


def segment_tail_on_cpu(rgb: Any) -> Any:
    head = ko.backend.to_host(ops.threshold.otsu(ops.filters.gaussian(ops.color.channel(rgb, SATURATION), 8)))
    return ko.backend.move(ops.regions.largest(ops.regions.fill_holes(head)), ko.backend.name_of(rgb))


def planar(element: np.ndarray) -> Any:
    layered = np.zeros((3, 3, 3), bool)
    layered[1] = element
    return cp.asarray(layered)


def stacked_saturation(rgb: Any) -> Any:
    channels = rgb.astype(cp.float32)
    high, low = channels.max(axis=-1), channels.min(axis=-1)
    return cp.where(high > 0, cp.rint((high - low) * 255 / cp.maximum(high, 1)), 0).astype(cp.uint8)


def stacked_gaussian(gray: Any, sigma: float) -> Any:
    truncate = 3.0 if gray.dtype == cp.uint8 else 4.0
    return ndimage.gaussian_filter(gray, (0, sigma, sigma), mode="mirror", truncate=truncate)


def stacked_median(gray: Any, size: int) -> Any:
    return ndimage.median_filter(gray, (1, size, size), mode="nearest")


def stacked_opening(mask: Any, size: int) -> Any:
    element = cp.asarray(ops.morph.kernel(size).astype(bool)).reshape(1, size, size)
    return ndimage.binary_dilation(ndimage.binary_erosion(mask, element, border_value=1), element, border_value=0)


def stacked_otsu(gray: Any) -> Any:
    images = gray.reshape(gray.shape[0], -1).astype(cp.int32)
    offsets = cp.arange(images.shape[0], dtype=cp.int32)[:, None] * 256
    counts = cp.bincount((images + offsets).ravel(), minlength=images.shape[0] * 256)
    p = counts.reshape(images.shape[0], 256).astype(cp.float64)
    p /= p.sum(axis=1, keepdims=True)
    omega, mu = cp.cumsum(p, axis=1), cp.cumsum(p * cp.arange(256), axis=1)
    between = (mu[:, -1:] * omega - mu) ** 2 / (omega * (1 - omega))
    levels = cp.argmax(cp.nan_to_num(between, nan=0, posinf=0, neginf=0), axis=1)
    return gray > levels[:, None, None]


def stacked_fill_holes(mask: Any) -> Any:
    labels, count = ndimage.label(~mask, planar(CROSS))
    edges = [labels[..., 0, :], labels[..., -1, :], labels[..., :, 0], labels[..., :, -1]]
    outside = cp.zeros(int(count) + 1, bool)
    outside[cp.concatenate([edge.ravel() for edge in edges])] = True
    outside[0] = False
    return mask | ~outside[labels]


def stacked_largest(mask: Any) -> Any:
    labels, count = ndimage.label(mask, planar(SQUARE))
    areas = cp.bincount(labels.ravel(), minlength=int(count) + 1).astype(cp.int64)
    owner = cp.zeros(int(count) + 1, cp.int64)
    owner[labels.ravel()] = cp.broadcast_to(cp.arange(mask.shape[0])[:, None, None], mask.shape).ravel()
    key = areas * (count + 1) + cp.arange(int(count) + 1)
    best = cp.full(mask.shape[0], -1, cp.int64)
    cp.maximum.at(best, owner[1:], key[1:])
    keep = cp.zeros(int(count) + 1, bool)
    keep[best[best >= 0] % (count + 1)] = True
    return keep[labels]


def stacked_magnitude(gray: Any) -> Any:
    derivative, smoothing = cp.array([-1, 0, 1], cp.float32), cp.array([1, 2, 1], cp.float32)
    values = gray.astype(cp.float32)
    dx = ndimage.correlate1d(
        ndimage.correlate1d(values, derivative, axis=-1, mode="mirror"), smoothing, axis=-2, mode="mirror"
    )
    dy = ndimage.correlate1d(
        ndimage.correlate1d(values, derivative, axis=-2, mode="mirror"), smoothing, axis=-1, mode="mirror"
    )
    return cp.sqrt(dx * dx + dy * dy)


def stacked_low_pass(gray: Any, cutoff: float = 0.1) -> Any:
    rows, cols = gray.shape[-2:]
    y, x = cp.ogrid[-(rows // 2) : rows - rows // 2, -(cols // 2) : cols - cols // 2]
    window = cp.exp(-((x / (cols / 2)) ** 2 + (y / (rows / 2)) ** 2) / (2 * cutoff**2)).astype(cp.float32)
    axes = (-2, -1)
    spectrum = cp.fft.fftshift(cp.fft.fft2(gray, axes=axes), axes=axes)
    return cp.real(cp.fft.ifft2(cp.fft.ifftshift(spectrum * window, axes=axes), axes=axes))


def stacked_segment(rgb: Any) -> Any:
    return stacked_largest(stacked_fill_holes(stacked_otsu(stacked_gaussian(stacked_saturation(rgb), 8))))


def ocl_saturation(rgb: cv2.UMat) -> cv2.UMat:
    return cv2.extractChannel(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), 1)


def ocl_magnitude(gray: cv2.UMat) -> cv2.UMat:
    return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))


def ocl_segment(rgb: cv2.UMat) -> np.ndarray:
    smooth = cv2.GaussianBlur(ocl_saturation(rgb), (0, 0), 8)
    _, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ops.regions.largest(ops.regions.fill_holes(mask.get() > 0))


@dataclass(frozen=True)
class Case:
    name: str
    source: str
    operation: Fn
    stacked: Fn | None = None
    ocl: Fn | None = None
    batch: bool = True


CASES = [
    Case("saturation channel", "rgb", lambda a: ops.color.channel(a, SATURATION), stacked_saturation, ocl_saturation),
    Case("to gray (rgb u8)", "rgb", ops.color.to_gray, ocl=lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), batch=False),
    Case("box 15 (u8)", "gray", lambda a: ops.filters.box(a, 15), ocl=lambda a: cv2.blur(a, (15, 15)), batch=False),
    Case("sharpen (u8)", "gray", ops.filters.sharpen, batch=False),
    Case(
        "opening 5 (gray u8)",
        "gray",
        lambda a: ops.morph.opening(a, 5),
        ocl=lambda a: cv2.morphologyEx(a, cv2.MORPH_OPEN, ops.morph.kernel(5)),
        batch=False,
    ),
    Case("scharr dx (f32)", "grayf", ops.edges.scharr, ocl=lambda a: cv2.Scharr(a, cv2.CV_32F, 1, 0), batch=False),
    Case(
        "gaussian sigma=2 (f32)",
        "grayf",
        lambda a: ops.filters.gaussian(a, 2),
        lambda a: stacked_gaussian(a, 2),
        lambda a: cv2.GaussianBlur(a, (0, 0), 2),
    ),
    Case(
        "gaussian sigma=8 (f32)",
        "grayf",
        lambda a: ops.filters.gaussian(a, 8),
        lambda a: stacked_gaussian(a, 8),
        lambda a: cv2.GaussianBlur(a, (0, 0), 8),
    ),
    Case(
        "median 5 (u8)",
        "gray",
        lambda a: ops.filters.median(a, 5),
        lambda a: stacked_median(a, 5),
        lambda a: cv2.medianBlur(a, 5),
    ),
    Case(
        "median 15 (u8)",
        "gray",
        lambda a: ops.filters.median(a, 15),
        lambda a: stacked_median(a, 15),
        lambda a: cv2.medianBlur(a, 15),
    ),
    Case(
        "bilateral 9 (rgb u8)", "rgb", ops.filters.bilateral, None, lambda a: cv2.bilateralFilter(a, 9, 75, 75), False
    ),
    Case(
        "nl-means denoise (u8)",
        "gray",
        lambda a: ops.filters.denoise(a, 10),
        None,
        lambda a: cv2.fastNlMeansDenoising(a, None, 10),
        batch=False,
    ),
    Case(
        "opening 15 (mask)",
        "mask",
        lambda a: ops.morph.opening(a, 15),
        lambda a: stacked_opening(a, 15),
        lambda a: cv2.morphologyEx(a, cv2.MORPH_OPEN, OPENING),
    ),
    Case(
        "otsu (u8)",
        "gray",
        ops.threshold.otsu,
        stacked_otsu,
        lambda a: cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
    ),
    Case(
        "canny (u8)",
        "gray",
        ops.edges.canny,
        None,
        lambda a: cv2.Canny(a, 50, 150, apertureSize=3, L2gradient=True),
        batch=False,
    ),
    Case("sobel magnitude (f32)", "grayf", ops.edges.magnitude, stacked_magnitude, ocl_magnitude),
    Case("fft low-pass (f32)", "grayf", ops.frequency.low_pass, stacked_low_pass),
    Case("components (mask)", "mask", lambda a: ops.regions.components(a).areas, batch=False),
    Case("fill holes (mask)", "mask", ops.regions.fill_holes, stacked_fill_holes),
    Case("largest component (mask)", "mask", ops.regions.largest, stacked_largest),
    Case("central component (mask)", "mask", ops.regions.central, batch=False),
    Case("touching border (mask)", "mask", ops.regions.touching_border, batch=False),
    Case("find contour (mask)", "mask", ops.contour.find, batch=False),
    Case("segment: every step on the GPU", "rgb", segment, stacked_segment, ocl_segment),
    Case("segment: fill/largest on the CPU", "rgb", segment_tail_on_cpu, batch=False),
]


def sync_cuda() -> None:
    cp.cuda.get_current_stream().synchronize()


def sync_ocl() -> None:
    cv2.ocl.finish()


def sync_none() -> None:
    return None


def measure(fn: Callable[[], Any], sync: Callable[[], None], budget: float, max_reps: int = 30) -> float:
    started = perf_counter()
    fn()
    sync()
    if perf_counter() - started < 2:
        fn()
        sync()
    times: list[float] = []
    started = perf_counter()
    while len(times) < 3 or (perf_counter() - started < budget and len(times) < max_reps):
        tick = perf_counter()
        fn()
        sync()
        times.append(perf_counter() - tick)
    return statistics.median(times) * 1000


def to_host(result: Any) -> np.ndarray:
    if isinstance(result, cv2.UMat):
        return result.get()
    if isinstance(result, list):
        return np.stack([to_host(item) for item in cast(list[Any], result)])
    return np.asarray(ko.backend.to_host(result))


def difference(expected: Any, actual: Any) -> str:
    want, got = to_host(expected), to_host(actual)
    if want.shape != got.shape:
        return f"shape {got.shape} vs {want.shape}"
    if want.dtype == np.bool_:
        return f"{np.mean(want != (got > 0)):.4%} px differ"
    return f"max|d| {np.max(np.abs(want.astype(np.float64) - got.astype(np.float64)), initial=0):.3g}"


@dataclass
class Inputs:
    host: dict[str, np.ndarray]
    ocl_host: dict[str, np.ndarray]
    device: dict[str, Any]


def prepare(stack: np.ndarray) -> Inputs:
    gray = np.stack([ops.color.channel(image, SATURATION) for image in stack])
    mask = np.stack([ops.threshold.otsu(ops.filters.gaussian(g, 4)) for g in gray])
    host = {"rgb": stack, "gray": gray, "grayf": (gray / np.float32(255)).astype(np.float32), "mask": mask}
    ocl_host = {**host, "mask": mask.astype(np.uint8) * 255}
    if stack.shape[0] == 1:
        host = {key: value[0] for key, value in host.items()}
        ocl_host = {key: value[0] for key, value in ocl_host.items()}
    return Inputs(host, ocl_host, {key: cp.asarray(value) for key, value in host.items()})


def per_image(fn: Fn) -> Fn:
    return lambda stack: [fn(image) for image in stack]


def single(case: Case, inputs: Inputs, budget: float) -> dict[str, Any]:
    print(f"  {case.name} ...", flush=True)
    host, ocl_host, device = (inputs.host[case.source], inputs.ocl_host[case.source], inputs.device[case.source])
    operation = case.operation
    expected = operation(host)
    row: dict[str, Any] = {"case": case.name, "cpu": measure(lambda: operation(host), sync_none, budget)}
    row["kiroshi_cupy"] = measure(lambda: operation(device), sync_cuda, budget)
    row["kiroshi_cupy_roundtrip"] = measure(lambda: to_host(operation(cp.asarray(host))), sync_cuda, budget)
    row["cupy_vs_cpu"] = difference(expected, operation(device))
    if case.ocl is not None:
        ocl, resident = case.ocl, cv2.UMat(ocl_host)
        row["opencl"] = measure(lambda: ocl(resident), sync_ocl, budget)
        row["opencl_roundtrip"] = measure(lambda: to_host(ocl(cv2.UMat(ocl_host))), sync_ocl, budget)
    return row


def batched(case: Case, inputs: Inputs, budget: float, pool: ThreadPoolExecutor) -> dict[str, Any]:
    print(f"  {case.name} ...", flush=True)
    host, device = inputs.host[case.source], inputs.device[case.source]
    operation, images = case.operation, list(device)
    row: dict[str, Any] = {"case": case.name, "cpu": measure(lambda: per_image(operation)(host), sync_none, budget)}
    row["cpu_threads"] = measure(lambda: list(pool.map(operation, host)), sync_none, budget)
    row["kiroshi_cupy"] = measure(lambda: [operation(image) for image in images], sync_cuda, budget)
    if case.stacked is not None:
        stacked = case.stacked
        row["stacked"] = measure(lambda: stacked(device), sync_cuda, budget)
        row["stacked_roundtrip"] = measure(lambda: cp.asnumpy(stacked(cp.asarray(host))), sync_cuda, budget)
        row["stacked_vs_cpu"] = difference(per_image(operation)(host), stacked(device))
    if case.ocl is not None:
        ocl, resident = case.ocl, [cv2.UMat(image) for image in inputs.ocl_host[case.source]]
        row["opencl"] = measure(lambda: [ocl(image) for image in resident], sync_ocl, budget)
    return row


def transfers(budget: float) -> pd.DataFrame:
    shapes = {
        "gray u8 1MP": ((1024, 1024), np.uint8),
        "rgb u8 1MP": ((1024, 1024, 3), np.uint8),
        "gray f32 6MP": ((2000, 3000), np.float32),
        "rgb u8 6MP": ((2000, 3000, 3), np.uint8),
        "rgb u8 32x1MP": ((32, 1024, 1024, 3), np.uint8),
    }
    rows: list[dict[str, Any]] = []
    for name, (shape, dtype) in shapes.items():
        array = np.ones(shape, dtype)
        on_device = cp.asarray(array)
        megabytes = array.nbytes / 1e6
        upload = measure(lambda a=array: cp.asarray(a), sync_cuda, budget)
        download = measure(lambda d=on_device: cp.asnumpy(d), sync_cuda, budget)
        rows.append(
            {
                "array": name,
                "MB": round(megabytes, 1),
                "upload ms": round(upload, 2),
                "download ms": round(download, 2),
                "upload GB/s": round(megabytes / upload, 1),
                "download GB/s": round(megabytes / download, 1),
            }
        )
    return pd.DataFrame(rows)


def cell(ms: float | None, baseline: float) -> str:
    if ms is None or pd.isna(ms):
        return "-"
    return f"{ms:8.2f} ({baseline / ms:5.2f}x)"


TIMES = ("cpu_threads", "kiroshi_cupy", "kiroshi_cupy_roundtrip", "stacked", "stacked_roundtrip", "opencl")
CHECKS = ("cupy_vs_cpu", "stacked_vs_cpu")


def render(frame: pd.DataFrame) -> pd.DataFrame:
    shown = pd.DataFrame({"case": frame["case"], "cpu ms": frame["cpu"].map(lambda v: f"{v:8.2f}")})
    baseline = frame["cpu"]
    for column in [*TIMES, "opencl_roundtrip"]:
        if column in frame:
            shown[column] = [cell(value, base) for value, base in zip(frame[column], baseline, strict=True)]
    for column in CHECKS:
        if column in frame:
            shown[column] = frame[column].fillna("-")
    return shown


def environment() -> dict[str, Any]:
    props = cp.cuda.runtime.getDeviceProperties(0)
    return {
        "gpu": props["name"].decode(),
        "cpu": platform.processor(),
        "cpu_threads": cv2.getNumThreads(),
        "opencl_device": cv2.ocl.Device.getDefault().name(),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        "cupy": cp.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "kiroshi": ko.__version__,
        "python": platform.python_version(),
    }


def scenario(label: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    print(f"\n== {label} ==")
    print(render(frame).to_string(index=False), flush=True)
    return frame.assign(scenario=label)


def main() -> None:
    parser = argparse.ArgumentParser(description="kiroshi ops: CPU vs CuPy (CUDA) vs cv2.UMat (OpenCL)")
    parser.add_argument("--sizes", nargs="+", default=list(SIZES), choices=list(SIZES))
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--only", default="", help="substring filter on case names")
    args = parser.parse_args()

    warnings.simplefilter("ignore", HostFallbackWarning)
    cv2.ocl.setUseOpenCL(True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    env = environment()
    print(json.dumps(env, indent=2))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"gpu-{stamp}-env.json").write_text(json.dumps(env, indent=2))

    moved = transfers(args.budget)
    print("\n== transfers (pageable host memory) ==")
    print(moved.to_string(index=False))
    moved.to_csv(RESULTS / f"gpu-{stamp}-transfers.csv", index=False)

    cases = [case for case in CASES if args.only in case.name]
    tables: list[pd.DataFrame] = []
    for size in args.sizes:
        inputs = prepare(synthetic(*SIZES[size], seed=0)[None])
        tables.append(scenario(size, [single(case, inputs, args.budget) for case in cases]))
        cp.get_default_memory_pool().free_all_blocks()
    if args.batch > 1:
        inputs = prepare(np.stack([synthetic(*SIZES["1mp"], seed=seed) for seed in range(args.batch)]))
        with ThreadPoolExecutor(max_workers=cv2.getNumThreads()) as pool:
            rows = [batched(case, inputs, args.budget, pool) for case in cases if case.batch]
        tables.append(scenario(f"batch {args.batch}x1mp", rows))
    pd.concat(tables).to_csv(RESULTS / f"gpu-{stamp}.csv", index=False)
    print(f"\nsaved to {RESULTS}")


if __name__ == "__main__":
    main()

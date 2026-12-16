# Changelog

All notable changes to kiroshi are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version (0.x) may change
the public API; every such change is listed under **Changed** or **Removed**.

## [Unreleased]

## [0.2.0] - 2026-12-16

Runs on an NVIDIA GPU, with CuPy.

### Added

- GPU backend: `ko.run`, `ko.trace`, `ko.run_batch`, `ko.trace_batch`, `Experiment.run` and `ko.context`
  take `backend="cupy"` to keep frames on an NVIDIA GPU (CuPy, installed separately for your CUDA
  version). The frame moves once per run and comes back to the host; `ko.backend.available()` lists what
  runs here.
- GPU versions of `color.to_gray` / `channel`, `filters.gaussian` / `box` / `sharpen`, every morphology
  operation, Otsu, `regions.components` / `fill_holes` and the region selectors, `edges.sobel` / `scharr` /
  `magnitude`, and `frequency`, matching OpenCV exactly or within one level on `uint8` filters.
- Operations without a GPU version run on the CPU with a `HostFallbackWarning`, and are recorded as
  `TraceEvent.transfers`, `Trace.transfers()` and a `transfers` column in `ko.tables.of_trace`.
- `ko.profile(node, frame)`: median time per step on each backend, with fallbacks and speedups.
- `ko.backend`: `device_aware`, `implements` and `register` for your own GPU operations and backends;
  `move`, `to_host`, `xp_of` and `available`.
- `Frame.to(backend)` and `Frame.backend`; `to` also moves the arrays inside `meta` values, so a run returns
  every array to the host. Frames accept arrays of any registered backend, and `describe()` marks arrays
  that are not in host memory.
- Observers may define `on_transfers(path, transfers)` to receive each node's CPU fallbacks (the
  `Observer` protocol itself is unchanged).
- `ko.viz` views, `ko.io.write` and `ko.io.write_video` copy GPU arrays to the host before using them.
- `ops.morph.morphology(array, Operation.X, size)`: any morphological operation by name.
- `just test-gpu` and `just bench` (`bench/gpu.py`, the CPU against GPU benchmark behind DESIGN.md).

### Fixed

- `ko.exec.Process` works on Windows: workers start with `spawn` where `forkserver` does not exist
  (`ko.exec.START_METHOD`).

### Changed

- Cache keys include the backend of the root frame's arrays, so CPU and GPU results never mix.
- The cache keys of `ops` steps changed, because every `ops` function that calls OpenCV is now wrapped by
  the backend dispatch. A `DiskCache` filled by 0.1.0 misses once and refills; it never returns stale
  results.

## [0.1.0] - 2026-12-08

The first public release.

### Added

- `ko.Frame`: immutable, read-only state with `image`, `mask`, `contour`, `reference`, `extras` and `meta`.
- `ko.ops`: typed pure functions by task (`color`, `filters`, `morph`, `threshold`, `regions`, `contour`,
  `geometry`, `edges`, `features`, `transforms`, `frequency`, `histogram`, `draw`, `inpaint`).
- Steps: `@ko.step` with pydantic-validated `ko.Params`, declared `reads` / `writes` and flags;
  `ko.apply(...).on(..., into=)` over any function, with optional inputs.
- Composition: `ko.Pipeline.linear`, `ko.Machine` with guarded transitions, `ko.Parallel` with `strict`,
  `last_wins` and `namespaced` merges, `ko.configure` by path, `ko.to_mermaid`.
- `ko.Flags` (also from the environment), `ko.check` wiring analysis and `StepError` with the failing
  step's path and input.
- `ko.trace` and `ko.trace_batch`; `ko.run_batch` with `Serial`, `Thread` and `Process` executors,
  `MemoryCache` and `DiskCache` (byte limits, `stats`, `clear`) and a progress line.
- `ko.Experiment` with ablation, grid, sensitivity and product variants, scoring at the input resolution,
  bootstrap confidence intervals, Wilcoxon tests and Holm correction.
- `ko.metrics` (Dice, Jaccard, precision, recall, HD95, ...), `ko.tables` (pandas views of results,
  traces, datasets and flags) and `ko.viz` (overlays, trails, GIF/MP4 animations, heatmaps; matplotlib or
  seaborn backend).
- `ko.PipelineSpec` and `ko.MachineSpec` (YAML/JSON), `ko.register`, `ko.register_guard`,
  `ko.register_merge` and `ko.spec_of`.
- Six demos, including the PDI skin lesion pipeline reproduced pixel for pixel.
- Documentation site (Zensical): getting started, a guide to each part, the demos and the API reference.

[Unreleased]: https://github.com/gventino/kiroshi/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/gventino/kiroshi/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/gventino/kiroshi/releases/tag/v0.1.0

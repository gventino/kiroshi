# Changelog

All notable changes to kiroshi are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version (0.x) may change
the public API; every such change is listed under **Changed** or **Removed**.

## [Unreleased]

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

[Unreleased]: https://github.com/gventino/kiroshi/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/gventino/kiroshi/releases/tag/v0.1.0

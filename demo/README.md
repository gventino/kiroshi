# Demos

Each demo is a single script. Together they use every major feature of kiroshi at least once:

| Feature | [segment_lesions](segment_lesions.py) | [lesion_features](lesion_features.py) | [adaptive_segmentation](adaptive_segmentation.py) | [parameter_study](parameter_study.py) | [classic_vision](classic_vision.py) | [video_tracking](video_tracking.py) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| `@ko.step`, `ko.Params`, `ko.register` (steps and plain functions) | x | x | x | | | |
| Declared `reads` / `writes`, wiring checked by `ko.check` | x | x | x | | x | |
| `StepError` (where and with what input), read-only frames | | | | | x | |
| `ko.apply` over `ko.ops` (optional inputs `?`) | x (x) | x | x (x) | | x | x |
| Nested `ko.Pipeline.linear` | x | x | x | x | x | x |
| `ko.Machine` with guarded transitions | | | x | | | |
| `ko.Parallel`: `strict` / `namespaced` / `last_wins` merge | | strict | | | namespaced | last_wins |
| Feature flags (`ko.run(flags=)`, `Flags.from_env`) | x | x | x (env) | x | | |
| `ko.configure` (parameters by path) | | | x | x | | |
| `ko.trace`, `viz.trail`, `viz.animate` | x | x | x | | | |
| `ko.trace_batch` (traces from worker processes) | | | | | | x |
| `ko.to_mermaid` | x | x | x | | | |
| Executors `Thread` / `Process` (`run_batch`, `Experiment`, `ko.run`) | Thread | Thread | Thread | Process | Thread | Process |
| `DiskCache` (reused between runs; `max_bytes`, `stats`, `clear`) | | | | | | x |
| Progress line (`progress=True`) | x | | | x | | x |
| `ko.Experiment`: ablation / grid / sensitivity / product | ablation | | | all four | | |
| `ko.Experiment(resolution="input")`: scores at the original size | x | | | | | |
| `ResultTable`: summary, ranking, `against` (Holm) | x | | | x | | |
| `ko.metrics` (Dice, Jaccard, HD95, ...) | x | | x | x | | |
| `ko.PipelineSpec` (YAML, parallel blocks) | x | x | | | | |
| `ko.MachineSpec`, `ko.register_guard` (machines in YAML) | | | x | | | |
| `ko.tables`: `of_results` / `of_dataset` / `step_times` | of_results, of_dataset | of_results | | | | step_times |
| `ko.viz` backends: matplotlib / seaborn | matplotlib | | | seaborn | matplotlib | matplotlib |
| `ko.viz.heatmap`, plot titles | | | | x | | |
| `ko.io`: images / video, `ImageFolder`, `PairedFolder`, `Samples` | x | x | x | x | images, ImageFolder | video, Samples |
| `ko.context(validate_frames=True)` | | | | | x | |
| GPU backend (`ko.context(backend=)`), `ko.profile` | x (`--backend`, `--profile`) | | | | | |
| `ops`: color, filters, morph, threshold, regions, contour, geometry | x | x | x | x | x | x |
| `ops`: edges, features, transforms, frequency, histogram, draw, inpaint | inpaint, draw | | histogram | | all but inpaint | draw |

The lesion demos read the ISIC 2018 Task 1 validation images and ground truth: download
`ISIC2018_Task1-2_Validation_Input.zip` and `ISIC2018_Task1_Validation_GroundTruth.zip` from the
[ISIC challenge site](https://challenge.isic-archive.com/data/#2018), extract them into `data/` at the
repository root (or a folder named by the `ISIC_DATA` environment variable), or pass `--images` and
`--masks`. The images are not part of this repository; they are used under the terms given on the ISIC
challenge site. `classic_vision` and `video_tracking` make
their own synthetic data. Outputs go to
`demo/output/` (ignored by git).

## Skin lesion segmentation

[`segment_lesions.py`](segment_lesions.py) rebuilds the final pipeline of the PDI project (classic
segmentation of skin lesions, ISIC 2018 Task 1) with kiroshi, in a single script:

| Stage | Steps (feature flag in parentheses) |
| --- | --- |
| Pre-processing | longest side to 1024 px; hair removal: black-hat 9x9, threshold 40, dilation, Navier-Stokes inpainting (`remove_hair`) |
| Segmentation | saturation channel, gaussian sigma 8 (`smooth_channel`), vignette exclusion (`exclude_vignette`), Otsu on the valid pixels |
| Post-processing | opening (`opening`) and closing (`closing`) 9x9, hole filling (`fill_holes`), central region (`select_region`), Fourier contour with 8 harmonics (`smooth_contour`), shape measures |

```bash
uv run python demo/segment_lesions.py --images <ISIC images> --masks <ISIC ground truth> --limit 12
```

It writes to `demo/output/`: the pipeline diagram (`pipeline.mmd`) and spec (`pipeline.yaml`), the
step-by-step figure and GIF of the first image, the per-image results, and a "remove one step" ablation
(`ablation.csv`, `ablation.png`). `--save-masks` also writes the predicted masks and `measures.csv` (from `ko.tables.of_results`).
The custom steps declare what they read and write, so `ko.check` verifies the wiring before anything runs.
`--original-size` scores the masks at the images' original size (`ko.Experiment(resolution="input")`),
as ISIC reports them, instead of at the standardized 1024 px; on 12 images the mean Dice moves from 0.789
to 0.788.
`--backend cupy` runs everything on an NVIDIA GPU (see the [GPU guide](https://kiroshi.gventino.com/guide/gpu/)) and `--profile` first writes
`profile.csv`: every step's time on each available backend, with its CPU fallbacks. For this pipeline the
table says to stay on the CPU: at 1024 px the images are small, and hair inpainting, the contour and the shape
measures have no GPU version, so the frame goes back and forth (on an RTX 3060 against 12 CPU threads, about
0.4x on synthetic lesions). Profiling is how to find that out before running a dataset.

**Checked against the original project:** on the 100 ISIC 2018 validation images, the masks are
pixel-identical to the PDI pipeline's (mean Dice 0.8243 in both), the shape measures (asymmetry,
compactness, solidity, convexity, high-frequency energy) are equal up to floating-point rounding, and the
ablation reproduces its step contributions (no optional step 0.763; without channel smoothing -0.029;
without region selection -0.019). Only standardization, contour smoothing and the measures are custom
`@ko.step`s; everything else is `ko.apply` over `ko.ops`.

## ABCD features in a parallel block

[`lesion_features.py`](lesion_features.py) adds the ABCD rule of dermoscopy on top of the segmentation:
**A**symmetry, **B**order irregularity, **C**olor variety (how many of six reference colors cover at least 5%
of the lesion) and **D**iameter. Each feature only reads the segmented lesion, so they are the branches of one
`ko.Parallel` block:

```python
border = ko.Pipeline.linear(
    [ko.apply(ops.contour.resample, points=512).on("contour", into="extras.border"), border_feature],
    name="border",
)
features = ko.Parallel(
    {"asymmetry": asymmetry_feature, "border": border, "color": color_feature, "diameter": diameter_feature},
    name="abcd",
    flag="features",
)
analysis = ko.Pipeline.linear([pipeline(measures=False), features], name="lesion_analysis")
```

- Every branch receives the same frame and writes its own `meta` keys; the default `strict` merge combines
  them and would raise `MergeConflictError` if two branches wrote the same key.
- A branch can be a whole sub-pipeline (`border`), and the block has a flag (`features`) like any step.
- With `executor=ko.exec.Thread()` the branches run in threads; the trace shows them as children of the block.
- The YAML spec describes the block as `parallel: abcd` with its `branches` and is checked to round-trip.
- Each feature step declares the `meta` keys it writes (`@ko.step(reads=["mask"], writes=["meta.asymmetry"])`),
  and the feature table is `ko.tables.of_results(results, meta=COLUMNS)`.

```mermaid
stateDiagram-v2
    state "abcd" as s0 {
        state "asymmetry" as s1
        --
        state "border" as s2 {
            state "resample" as s3
            state "border_feature" as s4
            [*] --> s3
            s3 --> s4
            s4 --> [*]
        }
        --
        state "color" as s5
        --
        state "diameter" as s6
    }
    [*] --> s0
    s0 --> [*]
```

```bash
uv run python demo/lesion_features.py --images <ISIC images> --masks <ISIC ground truth> --limit 12
```

It writes to `demo/output/features/`: the diagram, the YAML spec and `features.csv` (one row per image).
The high-frequency energy is close to zero by construction: the contour it measures was already smoothed by
keeping 8 Fourier harmonics, which removes exactly those frequencies.

## Adaptive segmentation with a guarded state machine

[`adaptive_segmentation.py`](adaptive_segmentation.py) replaces the fixed pipeline with a `ko.Machine` that
measures the lesion's contrast and branches: CLAHE before Otsu for low contrast, region growing as a
fallback when Otsu finds almost nothing. Guards are plain functions (`low_contrast`, `found_nothing`), so
they label the diagram's transitions, and the trace tells which path each image took. It also shows a
machine rejected on construction, `ko.configure` (`--clahe-clip`) and flags from the environment
(`KIROSHI_FLAG_REMOVE_HAIR=0`). The machine is written to `machine.yaml` as a `machine:` block, where the
guards (`ko.register_guard`) and the demo's own functions (`ko.register`) appear by name, and the machine
that runs is the one built back from that file (its masks are identical to the one built in code). On the 100 validation images the CLAHE path does not change the Dice of the
24 low-contrast images (0.581 against 0.582), which is the kind of hypothesis the machine makes cheap to test.

## Parameter study

[`parameter_study.py`](parameter_study.py) runs 28 variants of the segmentation in one `ko.Experiment`:
one-at-a-time sensitivity of three parameters, a 3x3 grid, and the product of a flag ablation with two
closing sizes. Samples run in worker processes (`ko.exec.Process`), the ranking and the Holm-corrected
comparison with the baseline are saved, a progress line follows the samples, and the sensitivity curves and
the grid's heatmap (`ko.viz.heatmap`) are drawn with the seaborn backend. The ablation is over two of the
pipeline's flags, so its all-off variant is labelled `none of remove_hair, opening`.

## Classic computer vision

[`classic_vision.py`](classic_vision.py) runs on synthetic images with known answers: counting touching
coins (distance transform and watershed), registering a warped image (ORB, matching, RANSAC homography),
three edge detectors in a parallel block merged with `namespaced` (`extras.canny.edges`, ...), and frequency
filters, CLAHE, Hough lines and template matching used as plain functions. With `--images` it also runs the
edge block on real images read with `ImageFolder`. It ends with three mistakes caught early: a miswired
pipeline (`ko.check` raises `WiringError` naming the step and the missing field), a failing OpenCV call
(`StepError` names the step and describes its input frame) and an in-place write to a frame's array, which
is refused because frames are read-only.

## Video tracking

[`video_tracking.py`](video_tracking.py) writes a synthetic video, reads it back frame by frame and tracks a
moving disk with `ko.run_batch` in worker processes and a `DiskCache`: the second run reads every step's
output from the cache. The position is estimated by two branches that both write `meta.position`, merged
with `last_wins`. The cache is limited to 200 MB (`max_bytes`) and reports its size (`stats()`); a progress
line follows the first run, and `ko.trace_batch` with `ko.tables.step_times` lists the slowest steps from
traces recorded in the worker processes. It writes the annotated video and the trajectory against the true
path.

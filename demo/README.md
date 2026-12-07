# Demos

Each demo is a single script. Together they use every major feature of kiroshi at least once:

| Feature | [segment_lesions](segment_lesions.py) | [lesion_features](lesion_features.py) | [adaptive_segmentation](adaptive_segmentation.py) | [parameter_study](parameter_study.py) | [classic_vision](classic_vision.py) | [video_tracking](video_tracking.py) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| `@ko.step`, `ko.Params`, `ko.register` | x | x | x | | | |
| `ko.apply` over `ko.ops` (optional inputs `?`) | x (x) | x | x (x) | | x | x |
| Nested `ko.Pipeline.linear` | x | x | x | x | x | x |
| `ko.Machine` with guarded transitions | | | x | | | |
| `ko.Parallel`: `strict` / `namespaced` / `last_wins` merge | | strict | | | namespaced | last_wins |
| Feature flags (`ko.run(flags=)`, `Flags.from_env`) | x | x | x (env) | x | | |
| `ko.configure` (parameters by path) | | | x | x | | |
| `ko.trace`, `viz.trail`, `viz.animate` | x | x | x | | | |
| `ko.to_mermaid` | x | x | x | | | |
| Executors `Thread` / `Process` (`run_batch`, `Experiment`, `ko.run`) | Thread | Thread | Thread | Process | Thread | Process |
| `DiskCache` (results reused between runs) | | | | | | x |
| `ko.Experiment`: ablation / grid / sensitivity / product | ablation | | | all four | | |
| `ResultTable`: summary, ranking, `against` (Holm) | x | | | x | | |
| `ko.metrics` (Dice, Jaccard, HD95, ...) | x | | x | x | | |
| `ko.PipelineSpec` (YAML, parallel blocks) | x | x | | | | |
| `ko.viz` backends: matplotlib / seaborn | matplotlib | | | seaborn | matplotlib | matplotlib |
| `ko.io`: images / video, `ImageFolder`, `PairedFolder`, `Samples` | x | x | x | x | images, ImageFolder | video, Samples |
| `ko.context(validate_frames=True)` | | | | | x | |
| `ops`: color, filters, morph, threshold, regions, contour, geometry | x | x | x | x | x | x |
| `ops`: edges, features, transforms, frequency, histogram, draw, inpaint | inpaint, draw | | histogram | | all but inpaint | draw |

The lesion demos read ISIC 2018 images (by default from `~/Documents/PDI/dados`, or `--images` and
`--masks`); `classic_vision` and `video_tracking` make their own synthetic data. Outputs go to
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
(`ablation.csv`, `ablation.png`). `--save-masks` also writes the predicted masks.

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
(`KIROSHI_FLAG_REMOVE_HAIR=0`). On the 100 validation images the CLAHE path does not change the Dice of the
24 low-contrast images (0.581 against 0.582), which is the kind of hypothesis the machine makes cheap to test.

## Parameter study

[`parameter_study.py`](parameter_study.py) runs 28 variants of the segmentation in one `ko.Experiment`:
one-at-a-time sensitivity of three parameters, a 3x3 grid, and the product of a flag ablation with two
closing sizes. Samples run in worker processes (`ko.exec.Process`), the ranking and the Holm-corrected
comparison with the baseline are saved, and the curves are drawn with the seaborn backend.

## Classic computer vision

[`classic_vision.py`](classic_vision.py) runs on synthetic images with known answers: counting touching
coins (distance transform and watershed), registering a warped image (ORB, matching, RANSAC homography),
three edge detectors in a parallel block merged with `namespaced` (`extras.canny.edges`, ...), and frequency
filters, CLAHE, Hough lines and template matching used as plain functions. With `--images` it also runs the
edge block on real images read with `ImageFolder`.

## Video tracking

[`video_tracking.py`](video_tracking.py) writes a synthetic video, reads it back frame by frame and tracks a
moving disk with `ko.run_batch` in worker processes and a `DiskCache`: the second run reads every step's
output from the cache. The position is estimated by two branches that both write `meta.position`, merged
with `last_wins`. It writes the annotated video and the trajectory against the true path.

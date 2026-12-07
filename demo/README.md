# Demos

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

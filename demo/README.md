# Demo: skin lesion segmentation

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

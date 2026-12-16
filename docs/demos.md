# Demos

Each demo is one commented script in
[`demo/`](https://github.com/gventino/kiroshi/tree/master/demo). Together they use every major feature at
least once; the [feature table](https://github.com/gventino/kiroshi/blob/master/demo/README.md) says which
demo shows what. Read them in this order:

| Demo | Data | Shows |
| --- | --- | --- |
| [Classic computer vision](#classic-computer-vision) | synthetic | `ops` tour, `namespaced` parallel block, mistakes caught early |
| [Skin lesion segmentation](#skin-lesion-segmentation) | ISIC 2018 | custom steps, flags, traces, YAML spec, ablation |
| [ABCD features](#abcd-features) | ISIC 2018 | a `strict` parallel block of measures |
| [Adaptive segmentation](#adaptive-segmentation) | ISIC 2018 | a guarded machine built from YAML |
| [Parameter study](#parameter-study) | ISIC 2018 | 28 variants in worker processes, statistics, heatmap |
| [Video tracking](#video-tracking) | synthetic | video, disk cache, `last_wins`, step timings |

The lesion demos read the [ISIC 2018 Task 1](https://challenge.isic-archive.com/data/#2018) images and
ground truth, passed with `--images` and `--masks`. Outputs go to `demo/output/`.

## Classic computer vision

Synthetic images with known answers: counting touching coins (distance transform and watershed), registering
a warped image (ORB, matching, RANSAC homography), three edge detectors in a parallel block merged with
`namespaced`, and frequency filters, CLAHE, Hough lines and template matching as plain functions. It ends
with three mistakes caught early: a miswired pipeline (`ko.check`), a failing OpenCV call (`StepError`) and a
write into a read-only frame.

```bash
python demo/classic_vision.py
```

<details class="example" markdown>
<summary>Source: <code>classic_vision.py</code></summary>

```python
--8<-- "demo/classic_vision.py"
```

</details>

## Skin lesion segmentation

The final pipeline of the PDI project (classic segmentation of skin lesions), rebuilt with kiroshi:
standardization, hair removal by black-hat and inpainting, Otsu on a smoothed saturation channel, morphology,
region selection and a Fourier-smoothed contour, each optional step behind a flag. On the 100 ISIC 2018
validation images, its masks are pixel-identical to the original project's (mean Dice 0.8243 in both). It
writes the diagram, the YAML spec, the trail and GIF of the first image, per-image results and a "remove one
step" ablation.

```bash
python demo/segment_lesions.py --images <ISIC images> --masks <ISIC ground truth> --limit 12
```

`--backend cupy` runs everything on an NVIDIA GPU (see the [GPU guide](guide/gpu.md)) and `--profile` first writes
`profile.csv`: every step's time on each available backend, with its CPU fallbacks. For this pipeline the
table says to stay on the CPU: at 1024 px the images are small, and hair inpainting, the contour and the shape
measures have no GPU version, so the frame goes back and forth (on an RTX 3060 against 12 CPU threads, about
0.4x on synthetic lesions). Profiling is how to find that out before running a dataset.

<details class="example" markdown>
<summary>Source: <code>segment_lesions.py</code></summary>

```python
--8<-- "demo/segment_lesions.py"
```

</details>

## ABCD features

The ABCD rule of dermoscopy (asymmetry, border irregularity, color variety, diameter) on top of the
segmentation. Each feature only reads the segmented lesion, so they are the branches of one `ko.Parallel`
block with the `strict` merge; one branch is a sub-pipeline.

```bash
python demo/lesion_features.py --images <ISIC images> --masks <ISIC ground truth> --limit 12
```

<details class="example" markdown>
<summary>Source: <code>lesion_features.py</code></summary>

```python
--8<-- "demo/lesion_features.py"
```

</details>

## Adaptive segmentation

A `ko.Machine` that measures the lesion's contrast and branches: CLAHE before Otsu for low contrast, region
growing when Otsu finds almost nothing. The machine is saved as YAML with registered guards and the one that
runs is built back from that file. Flags come from the environment (`KIROSHI_FLAG_REMOVE_HAIR=0`).

```bash
python demo/adaptive_segmentation.py --images <ISIC images> --masks <ISIC ground truth> --limit 12
```

<details class="example" markdown>
<summary>Source: <code>adaptive_segmentation.py</code></summary>

```python
--8<-- "demo/adaptive_segmentation.py"
```

</details>

## Parameter study

28 variants in one `ko.Experiment`: one-at-a-time sensitivity of three parameters, a 3x3 grid, and a flag
ablation combined with two closing sizes, in worker processes, with the ranking, Holm-corrected comparisons,
sensitivity curves and a heatmap drawn with the seaborn backend.

```bash
python demo/parameter_study.py --images <ISIC images> --masks <ISIC ground truth> --limit 24
```

<details class="example" markdown>
<summary>Source: <code>parameter_study.py</code></summary>

```python
--8<-- "demo/parameter_study.py"
```

</details>

## Video tracking

A synthetic video read frame by frame, a moving disk tracked with `ko.run_batch` in worker processes and a
`DiskCache` (the second run reads every step from the cache), two position estimates merged with
`last_wins`, and the slowest steps from traces recorded in the workers.

```bash
python demo/video_tracking.py
```

<details class="example" markdown>
<summary>Source: <code>video_tracking.py</code></summary>

```python
--8<-- "demo/video_tracking.py"
```

</details>

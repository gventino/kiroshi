# Benchmarks

`gpu.py` measures kiroshi's operations on the CPU and on an NVIDIA GPU: the numbers behind section 10 of
[DESIGN.md](../DESIGN.md) and the tables of the [GPU guide](../docs/guide/gpu.md). It needs CuPy and a GPU.
`just bench` measures every size and a batch of 32 images (about 10 minutes); the options narrow it down:

```bash
just bench
just bench --sizes 1mp --batch 1 --only otsu
```

Images are synthetic lesions (0.25, 1, 6 and 12 megapixels). Every time is the median of repeated runs after
a warm-up, waiting for the GPU to finish. The columns:

| Column | What runs |
| --- | --- |
| `cpu` | the `ops` call on NumPy arrays |
| `cpu_threads` | (batch) the same, one image per thread, 12 threads |
| `kiroshi_cupy` | the same `ops` call on CuPy arrays already on the GPU; operations without a GPU version fall back to the CPU, and the benchmark includes that |
| `kiroshi_cupy_roundtrip` | the same, including the upload of the input and the download of the result |
| `stacked` | (batch) a prototype of batched execution: one CuPy kernel over the stack of images (not in the library yet) |
| `opencl` | OpenCV's transparent API (`cv2.UMat`) on the same GPU, for comparison |
| `*_vs_cpu` | the largest difference from the CPU result (pixels that differ, for masks) |

Speedups are against `cpu`. Results go to `bench/results/` (ignored by git), with the environment.

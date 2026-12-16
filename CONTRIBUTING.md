# Contributing to kiroshi

Thanks for your interest. Bug reports, questions, documentation fixes and new operations are all welcome.
Before a large change (a new module, a change to the core API), please open an issue first, so we can agree
on the design before you write the code; [DESIGN.md](DESIGN.md) explains the choices made so far.

## Setting up

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/). With [mise](https://mise.jdx.dev),
`mise install` installs the versions in `mise.toml`.

```bash
git clone https://github.com/gventino/kiroshi
cd kiroshi
uv sync --all-extras   # .venv with every optional dependency
just check             # the whole CI; it should pass before you change anything
```

## The checks

There is no hosted CI: `just check` is the CI, and every pull request must pass it. It runs:

| Recipe | What |
| --- | --- |
| `just lint` | `ruff format --check` and `ruff check` (`just fmt` fixes most findings) |
| `just types` | pyright in strict mode, on the library, the tests, the demos and the scripts |
| `just complexity` | xenon: every function, module and average rated A |
| `just test` | pytest and hypothesis, including every Python example in `docs/` |
| `just matrix` | the tests on Python 3.13 and 3.14 |
| `just lowest` | the tests with the oldest dependency versions `pyproject.toml` allows |
| `just smoke` | the demos that make their own data |
| `just package` | the built wheel, installed in a clean environment |
| `just docs` | the documentation site, in strict mode |

Run single recipes while you work; run `just check` before you push.

GPU code is checked apart, because it needs an NVIDIA GPU: `just test-gpu` runs the tests marked `gpu`
(CuPy against OpenCV) on Python 3.14 with the `gpu` dependency group, and `just bench` runs the CPU against
GPU benchmark (`bench/gpu.py`). Without a GPU, `tests/test_backend.py` still covers the backend machinery
with a fake device (`tests/fakes.py`). A pull request that touches `ops/_cupy` or `backend.py` should say
which GPU it was tested on.

### Adding a GPU version of an operation

1. Measure first: add a case to `bench/gpu.py` and check with `just bench --only <name>` that the GPU wins
   once the data is there. An operation that does not win (CuPy's median filter, for example) is better
   left to the CPU fallback.
2. Write it in `src/kiroshi/ops/_cupy/<module>.py` with `@implements(ops.<module>.<function>)`. It receives
   the same arguments, already on the GPU, and returns `NotImplemented` for any argument it does not
   reproduce exactly (dtypes, sizes, modes), so those fall back to the CPU instead of giving different
   results.
3. Reproduce OpenCV's conventions, not SciPy's: kernel sizes, the reflect-101 border (`mode="mirror"`),
   rounding and saturation for `uint8`, OpenCV's label order. Exact when possible; at most one level on
   `uint8` when OpenCV computes in fixed point.
4. The OpenCV function must be decorated with `@device_aware` (every `ops` function that calls OpenCV is).
   Functions that only use NumPy need no GPU version: take the module from the data with `xp_of(array)`.
5. Test it in `tests/test_cupy.py` against the CPU result (a row in `CASES`, hypothesis for masks), list it
   in the table of `docs/guide/gpu.md` and in the changelog.

## Conventions

- **English** everywhere: code, comments, docs and commit messages.
- **Types:** full type hints; pyright strict must pass without new `# pyright: ignore` comments unless there
  is no other way, with the reason next to it.
- **Small functions:** complexity A. If xenon complains, split the function rather than silence it.
- **Library conventions:** RGB images, boolean masks, `(x, y)` points; `ops` functions are pure, typed and
  take arrays, not frames. Steps receive a frame and return a new one.
- **Tests:** every change comes with tests. Property-based tests (hypothesis) suit invariants such as "this
  never writes outside the mask".
- **Docs:** public functions have a docstring. A new feature gets a section in the guide (`docs/guide/`),
  and every major feature is used by at least one demo (the coverage table is in `demo/README.md`).
- **Changelog:** add a line under `## [Unreleased]` in `CHANGELOG.md` for anything a user would notice.
- **Dependencies:** new runtime dependencies are avoided; optional ones go in an extra. Lower bounds are the
  oldest versions `just lowest` passes with.

## Commits and pull requests

Commit messages start with the kind of change: `feat:`, `fix:`, `docs:`, `demo:`, `build:`, `test:` or
`refactor:`, followed by what changed in the imperative ("add", not "added"). Keep pull requests focused on
one thing; the template asks for what changed, why, and how it was checked.

## Working on the docs

```bash
just docs-serve     # live preview on http://localhost:8000
just docs-figures   # regenerate the figures and diagrams in docs/assets
```

Code blocks marked `python` are run by `tests/test_docs.py`, each page as one script, in a folder with a
synthetic `lesion.jpg` and an `images/` + `masks/` dataset. Keep examples runnable.

## Releases

Releases are made by the maintainer; see [RELEASING.md](RELEASING.md).

## Conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).

# Flags and tracing

```python
import kiroshi as ko
from kiroshi import ops

segment = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.filters.gaussian, sigma=2).on("extras.s").with_flag("smooth"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
        ko.Pipeline.linear(
            [
                ko.apply(ops.morph.opening, size=5).on("mask"),
                ko.apply(ops.regions.fill_holes).on("mask"),
            ],
            name="refine",
            flag="refine",
        ),
    ],
    name="segment",
)
frame = ko.Frame(image=ko.io.read("lesion.jpg"))
```

## Feature flags

Any node can carry a flag: `.with_flag(name)` on `ko.apply` steps, `flag=` on `@ko.step`, pipelines,
machines and parallel blocks. A node whose flag is off is skipped and the frame passes through unchanged.
Flags are on unless switched off.

```python
plain = ko.run(segment, frame, flags={"smooth": False, "refine": False})

flags = ko.Flags().set(smooth=False)
with ko.context(flags=flags):  # every run inside the block
    plain = ko.run(segment, frame)

print(ko.flags_of(segment))  # {'smooth': [('segment', 'gaussian')], 'refine': [('segment', 'refine')]}
```

Flags can also come from the environment, so a script can be changed without editing it:
`KIROSHI_FLAG_SMOOTH=0 python segment.py` with `flags=ko.Flags.from_env()`.

```python
env_flags = ko.Flags.from_env({"KIROSHI_FLAG_SMOOTH": "0"})
assert not env_flags.is_on("smooth")
```

## Traces

`ko.trace` runs a node and returns a `ko.Trace` with one event per step: its path, its input, its output and
how long it took. Skipped steps are recorded too.

```python
trace = ko.trace(segment, frame, flags={"smooth": False})

for event in trace.flat():
    print("/".join(event.path), f"{event.seconds * 1000:.1f} ms", "skipped" if event.skipped else "")

print(ko.tables.of_trace(trace))  # the same as a DataFrame
```

`trace.leaves()` keeps only the steps (not the pipelines around them) and `trace.tree()` gives the nesting.

On the GPU backend (see [GPU](gpu.md)), each event also lists in `event.transfers` the operations that had
no GPU version and ran on the CPU inside that node, with the bytes they copied each way; a pipeline's event
lists those of all its steps, and `trace.transfers()` lists every one of the run. On the NumPy backend they
are always empty. Step times on the GPU are measured after waiting for the GPU at the end of each node, so
they are the time of the work and not only of its launch.

```python
for transfer in trace.transfers():
    print(transfer.operation, transfer.downloaded, transfer.uploaded)
```

## Pictures of a run

`ko.viz.trail` draws every step's output in one figure; for each step it shows the field that step wrote (an
extra, the mask over the image, the contour). `ko.viz.animate` writes the same as a GIF or MP4 (needs the
`anim` extra):

```python
ko.viz.save(ko.viz.trail(trace), "trail.png")
ko.viz.animate(trace, "trail.gif", seconds=0.6)
```

## Observers

Tracing is built on observers: objects with `on_enter`, `on_exit` and `on_skip` that a run calls around every
node. Pass your own to log or profile:

```python
class Slow:
    def on_enter(self, path, frame) -> None:
        pass

    def on_exit(self, path, frame, seconds) -> None:
        if seconds > 0.5:
            print("slow:", "/".join(path), f"{seconds:.2f} s")

    def on_skip(self, path, frame) -> None:
        pass


result = ko.run(segment, frame, observers=[Slow()])
```

An observer that also defines `on_transfers(path, transfers)` receives each node's CPU fallbacks right before
its `on_exit` (only when there were some); `ko.Trace` uses it to fill `event.transfers`. The method is
optional, so existing observers keep working unchanged.

```python
class Fallbacks:
    def __init__(self) -> None:
        self.operations: list[str] = []

    def on_enter(self, path, frame) -> None:
        pass

    def on_transfers(self, path, transfers) -> None:
        self.operations += [transfer.operation for transfer in transfers]

    def on_exit(self, path, frame, seconds) -> None:
        pass

    def on_skip(self, path, frame) -> None:
        pass


watcher = Fallbacks()
ko.run(segment, frame, observers=[watcher])
assert watcher.operations == []
```

## Run settings

`ko.context(...)` sets, for a block of code, the flags, observers, executor, cache, `validate_frames`
(revalidate every step's output, slower but useful while writing new steps) and `backend` (`"numpy"` or
`"cupy"`, see [GPU](gpu.md)). Arguments to `ko.run` take precedence over the context. A backend that cannot
run on this machine raises `BackendUnavailableError` when the block starts.

```python
with ko.context(validate_frames=True, executor=ko.exec.Thread()):
    result = ko.run(segment, frame)
```

# Composition

Every step, pipeline, machine and parallel block is a *node*: something that takes a frame and returns a
frame. Nodes nest freely, so a pipeline can contain machines that contain parallel blocks.

```python
import kiroshi as ko
from kiroshi import ops

frame = ko.Frame(image=ko.io.read("lesion.jpg"))
```

## Linear pipelines

`ko.Pipeline.linear(nodes, name=...)` runs nodes in order. Each node becomes a state named after the step
(the function name, or `.named(...)`); repeated names get a suffix (`closing_2`). Pipelines nest:

```python
threshold = ko.Pipeline.linear(
    [
        ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.s"),
        ko.apply(ops.threshold.otsu).on("extras.s", into="mask"),
    ],
    name="threshold",
)
refine = ko.Pipeline.linear(
    [
        ko.apply(ops.morph.opening, size=5).on("mask"),
        ko.apply(ops.regions.largest).on("mask"),
        ko.apply(ops.regions.fill_holes).on("mask"),
    ],
    name="refine",
)
segment = ko.Pipeline.linear([threshold, refine], name="segment")
```

## State machines

A `ko.Machine` has named states (nodes) and transitions between them. After a state runs, the first
transition out of it whose guard holds is taken; a transition without a guard always holds. The machine
stops after a final state:

```python
def is_dark(frame: ko.Frame) -> bool:
    return float(frame.extra("gray").mean()) < 100


adaptive = ko.Machine(
    name="adaptive",
    nodes={
        "measure": ko.apply(ops.color.to_gray).on("image", into="extras.gray"),
        "dark": ko.apply(ops.threshold.otsu).on("extras.gray", into="mask"),
        "light": ko.apply(ops.threshold.adaptive, block=31).on("extras.gray", into="mask"),
    },
    transitions=[
        ko.Transition("measure", "dark", when=is_dark),
        ko.Transition("measure", "light"),
    ],
    initial="measure",
    finals={"dark", "light"},
)
result = ko.run(adaptive, frame)
```

Machines are checked when they are built: unknown or unreachable states, states that can never reach a final
state, and guards hidden behind an unconditional transition raise `ko.errors.InvalidMachineError`. A run
that loops longer than `step_limit` raises `StepLimitError`.

## Parallel blocks

`ko.Parallel` runs several branches on the same frame (with the run's executor, so threads or processes
can run them at once) and merges what they wrote:

```python
edges = ko.Pipeline.linear(
    [
        ko.apply(ops.color.to_gray).on("image", into="extras.gray"),
        ko.Parallel(
            {
                "loose": ko.apply(ops.edges.canny, low=20, high=60).on("extras.gray", into="extras.edges"),
                "tight": ko.apply(ops.edges.canny, low=100, high=200).on("extras.gray", into="extras.edges"),
            },
            name="canny",
            merge=ko.merge.namespaced,
        ),
    ],
    name="edges",
)
result = ko.run(edges, frame)
print(sorted(result.extras))  # ['gray', 'loose.edges', 'tight.edges']
```

| Merge | When two branches write the same field |
| --- | --- |
| `ko.merge.strict` (default) | Raises `MergeConflictError` |
| `ko.merge.last_wins` | The later branch wins |
| `ko.merge.namespaced` | Extras and meta are prefixed with the branch name; no conflicts |

## Changing parameters deep inside

`ko.configure(node, path, **changes)` returns a copy where the step at `path` (state names joined by dots)
has new parameters. `ko.configure_all` takes several paths at once. Nothing is mutated:

```python
gentler = ko.configure(segment, "refine.opening", size=3)
variants = ko.configure_all(segment, {"refine.opening": {"size": 9}, "threshold.otsu": {"above": True}})
```

## Looking inside

`ko.walk(node)` yields every node with its path, `ko.flags_of(node)` lists the flags and where they are, and
`ko.to_mermaid(node)` draws the structure, with machines as states and parallel blocks as concurrent
regions:

```python
for path, node in ko.walk(segment):
    print(".".join(path), type(node).__name__)

print(ko.to_mermaid(edges))
```

```mermaid
--8<-- "docs/assets/edges.mmd"
```

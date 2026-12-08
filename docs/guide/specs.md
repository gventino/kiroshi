# Specs

A spec describes a pipeline or a machine as data, in YAML or JSON. Specs let you keep the configuration
that produced a result next to the result, change parameters without touching code, and build pipelines
from configuration files. YAML needs the `yaml` extra; JSON needs nothing.

## Pipelines

```yaml
name: segment
steps:
  - {op: ops.color.channel, args: {name: saturation}, into: extras.s}
  - {op: ops.filters.gaussian, args: {sigma: 2}, inputs: [extras.s], flag: smooth}
  - {op: ops.threshold.otsu, inputs: [extras.s], into: mask}
  - name: refine
    steps:
      - {op: ops.morph.opening, args: {size: 5}, inputs: [mask]}
      - {op: ops.regions.fill_holes, inputs: [mask]}
  - parallel: shape
    merge: strict
    branches:
      find: {op: ops.contour.find, inputs: [mask], into: contour}
      area: {op: ops.regions.moments, inputs: [mask], into: meta.moments}
```

Each step has an `op`, and optionally `args`, `inputs` (default `[image]`), `into` (default: the first
input), `name` and `flag`. `op` is one of:

- a function in `kiroshi.ops`: `ops.<module>.<function>`;
- any importable function: `package.module:function`;
- a name registered with `ko.register` (a `@ko.step` step or a plain function).

```python
import kiroshi as ko

spec = ko.PipelineSpec.from_yaml("""
name: segment
steps:
  - {op: ops.color.channel, args: {name: saturation}, into: extras.s}
  - {op: ops.filters.gaussian, args: {sigma: 2}, inputs: [extras.s], flag: smooth}
  - {op: ops.threshold.otsu, inputs: [extras.s], into: mask}
""")
segment = spec.build()
result = ko.run(segment, ko.Frame(image=ko.io.read("lesion.jpg")))
```

## Machines

A `machine:` block has states, an initial state, final states and transitions. Guards are functions
registered by name with `ko.register_guard`:

```python
def is_dark(frame: ko.Frame) -> bool:
    return float(frame.extra("gray").mean()) < 100


ko.register_guard(is_dark)

adaptive = ko.MachineSpec.from_yaml("""
machine: adaptive
initial: measure
finals: [dark, light]
states:
  measure: {op: ops.color.to_gray, into: extras.gray}
  dark: {op: ops.threshold.otsu, inputs: [extras.gray], into: mask}
  light: {op: ops.threshold.adaptive, args: {block: 31}, inputs: [extras.gray], into: mask}
transitions:
  - {from: measure, to: dark, when: is_dark}
  - {from: measure, to: light}
""").build()
```

Custom merge functions for parallel blocks are registered the same way, with `ko.register_merge`.

## Your own steps

```python
@ko.step(reads=["mask"], writes=["meta"])
def area(frame: ko.Frame) -> ko.Frame:
    return frame.with_meta(area=int(frame.mask.sum()))


ko.register(area)

measured = ko.PipelineSpec.from_yaml("""
name: measured
steps:
  - {op: ops.color.to_gray, into: extras.gray}
  - {op: ops.threshold.otsu, inputs: [extras.gray], into: mask}
  - {op: area}
""").build()
```

## From pipelines to specs

`ko.spec_of(node)` turns a pipeline or machine built in code into a spec, which can be saved and built back.
It works when every step can be named: `ops` functions, importable functions and registered steps.

```python
saved = ko.spec_of(segment).save("segment.yaml")
same = ko.PipelineSpec.load("segment.yaml").build()
print(ko.spec_of(segment).to_json())
```

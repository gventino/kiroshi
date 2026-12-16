"""kiroshi: opinionated, typed image processing on top of OpenCV, NumPy and matplotlib.

Pipelines as state machines, feature flags, parallel blocks, tracing, caching and experiments.
Imported as `import kiroshi as ko`; the guide is at https://kiroshi.gventino.com/.
"""

from importlib.metadata import version

from kiroshi import array, backend, cache, errors, exec, experiments, io, metrics, ops, spec, tables, viz
from kiroshi.api import run, run_batch, trace, trace_batch
from kiroshi.cache import DiskCache, MemoryCache
from kiroshi.core import merge, wiring
from kiroshi.core.apply import Apply, apply
from kiroshi.core.configure import configure, configure_all
from kiroshi.core.flags import Flags
from kiroshi.core.frame import Frame
from kiroshi.core.inspect import flags_of, to_mermaid, walk
from kiroshi.core.machine import Machine, Pipeline, Transition, replace_node
from kiroshi.core.node import Composite, Node
from kiroshi.core.parallel import Parallel
from kiroshi.core.params import Params
from kiroshi.core.runtime import Observer, RunContext, context
from kiroshi.core.step import FunctionStep, step
from kiroshi.core.trace import Trace, TraceEvent
from kiroshi.core.wiring import check
from kiroshi.data import Dataset, ImageFolder, PairedFolder, Sample, Samples
from kiroshi.experiments import Experiment, ResultTable, Variant
from kiroshi.profiling import profile
from kiroshi.progress import Progress
from kiroshi.spec import (
    MachineSpec,
    ParallelSpec,
    PipelineSpec,
    StepSpec,
    TransitionSpec,
    register,
    register_guard,
    register_merge,
    spec_of,
)
from kiroshi.types import Contour, Gray, Image, Kernel, Mask, Points

__version__ = version("kiroshi-optics")

__all__ = [
    "Apply",
    "Composite",
    "Contour",
    "Dataset",
    "DiskCache",
    "Experiment",
    "Flags",
    "Frame",
    "FunctionStep",
    "Gray",
    "Image",
    "ImageFolder",
    "Kernel",
    "Machine",
    "MachineSpec",
    "Mask",
    "MemoryCache",
    "Node",
    "Observer",
    "PairedFolder",
    "Parallel",
    "ParallelSpec",
    "Params",
    "Pipeline",
    "PipelineSpec",
    "Points",
    "Progress",
    "ResultTable",
    "RunContext",
    "Sample",
    "Samples",
    "StepSpec",
    "Trace",
    "TraceEvent",
    "Transition",
    "TransitionSpec",
    "Variant",
    "__version__",
    "apply",
    "array",
    "backend",
    "cache",
    "check",
    "configure",
    "configure_all",
    "context",
    "errors",
    "exec",
    "experiments",
    "flags_of",
    "io",
    "merge",
    "metrics",
    "ops",
    "profile",
    "register",
    "register_guard",
    "register_merge",
    "replace_node",
    "run",
    "run_batch",
    "spec",
    "spec_of",
    "step",
    "tables",
    "to_mermaid",
    "trace",
    "trace_batch",
    "viz",
    "walk",
    "wiring",
]

"""kiroshi: opinionated, typed image processing on top of OpenCV, NumPy and matplotlib."""

from importlib.metadata import version

from kiroshi import array, cache, errors, exec, experiments, io, metrics, ops, viz
from kiroshi.api import run, run_batch, trace
from kiroshi.cache import DiskCache, MemoryCache
from kiroshi.core import merge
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
from kiroshi.data import Dataset, ImageFolder, PairedFolder, Sample, Samples
from kiroshi.experiments import Experiment, ResultTable, Variant
from kiroshi.spec import ParallelSpec, PipelineSpec, StepSpec, register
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
    "ResultTable",
    "RunContext",
    "Sample",
    "Samples",
    "StepSpec",
    "Trace",
    "TraceEvent",
    "Transition",
    "Variant",
    "__version__",
    "apply",
    "array",
    "cache",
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
    "register",
    "replace_node",
    "run",
    "run_batch",
    "step",
    "to_mermaid",
    "trace",
    "viz",
    "walk",
]

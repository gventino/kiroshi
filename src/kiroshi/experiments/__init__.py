"""Experiments: variants of a pipeline (flags and parameters) evaluated on a dataset, with statistics."""

from kiroshi.experiments.experiment import Experiment, ResultTable
from kiroshi.experiments.variants import Variant, ablation, baseline, grid, product, sensitivity

__all__ = ["Experiment", "ResultTable", "Variant", "ablation", "baseline", "grid", "product", "sensitivity"]

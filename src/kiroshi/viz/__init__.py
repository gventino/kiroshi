"""Figures: images, overlays, step-by-step trails, animations and data plots, with a swappable backend."""

from kiroshi.viz.animate import animate, frames_of
from kiroshi.viz.plotter import Backend, MatplotlibPlotter, Plotter, SeabornPlotter, current, use, using
from kiroshi.viz.views import (
    bars,
    boxes,
    changed_field,
    compare,
    figure,
    grid,
    heatmap,
    histogram,
    lines,
    overlay,
    render,
    save,
    show,
    trail,
)

__all__ = [
    "Backend",
    "MatplotlibPlotter",
    "Plotter",
    "SeabornPlotter",
    "animate",
    "bars",
    "boxes",
    "changed_field",
    "compare",
    "current",
    "figure",
    "frames_of",
    "grid",
    "heatmap",
    "histogram",
    "lines",
    "overlay",
    "render",
    "save",
    "show",
    "trail",
    "use",
    "using",
]

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from PIL import Image as PILImage

import kiroshi as ko
from kiroshi import ops, viz
from kiroshi.viz.plotter import pivot
from shapes import disk, frame_with_disk, rgb_with_disk


def segmentation() -> ko.Machine:
    return ko.Pipeline.linear(
        [
            ko.apply(ops.color.channel, name=ops.color.Channel.SATURATION).on("image", into="extras.saturation"),
            ko.apply(ops.threshold.otsu).on("extras.saturation", into="mask"),
            ko.apply(ops.morph.opening, size=3).on("mask").with_flag("open"),
            ko.apply(ops.contour.find).on("mask", into="contour"),
        ],
        name="segment",
    )


@pytest.fixture
def table() -> pd.DataFrame:
    return pd.DataFrame(
        {"sigma": [1, 2, 4, 1, 2, 4], "dice": [0.7, 0.8, 0.75, 0.6, 0.7, 0.72], "method": list("aaabbb")}
    )


def test_image_figures(tmp_path: Path) -> None:
    image = rgb_with_disk()
    assert isinstance(viz.show(image, "rgb"), Figure)
    assert isinstance(viz.show(image[..., 0]), Figure)
    fig = viz.grid({"a": image, "b": image, "c": image, "d": image}, columns=3)
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 4
    viz.overlay(image, disk())
    viz.compare(image, disk(64, 16), disk(64, 14))
    path = viz.save(viz.show(image), tmp_path / "out" / "show.png")
    assert path.exists() and path.stat().st_size > 0


def test_trail_has_one_panel_per_executed_or_skipped_step() -> None:
    trace = ko.trace(segmentation(), frame_with_disk(), flags={"open": False})
    fig = viz.trail(trace)
    titles = [ax.get_title() for ax in fig.axes if ax.get_visible()]
    assert titles == ["channel", "otsu", "opening (skipped)", "find"]


def test_render_prefers_contour_then_mask() -> None:
    frame = frame_with_disk()
    assert viz.render(frame) is frame.image
    with_mask = frame.replace(mask=disk())
    assert not np.array_equal(viz.render(with_mask), frame.image)
    assert viz.render(with_mask, field="image") is frame.image


def test_animation(tmp_path: Path) -> None:
    trace = ko.trace(segmentation(), frame_with_disk(), flags={"open": False})
    frames = viz.frames_of(trace, width=200)
    assert len(frames) == 3 and frames[0].shape[1] == 200
    path = viz.animate(trace, tmp_path / "trace.gif", width=200)
    with PILImage.open(path) as gif:
        assert getattr(gif, "n_frames", 1) == 3


def test_animation_of_an_empty_trace_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no executed steps"):
        viz.animate(ko.Trace(), tmp_path / "empty.gif")


@pytest.mark.parametrize("backend", ["matplotlib", "seaborn"])
def test_data_plots_with_each_backend(backend: viz.Backend, table: pd.DataFrame) -> None:
    with viz.using(backend) as plotter:
        assert isinstance(plotter, viz.SeabornPlotter if backend == "seaborn" else viz.MatplotlibPlotter)
        for fig in (
            viz.lines(table, "sigma", "dice", hue="method"),
            viz.bars(table, "sigma", "dice", hue="method"),
            viz.histogram(table, "dice", hue="method", bins=5),
            viz.boxes(table, "method", "dice"),
        ):
            assert fig.axes[0].get_xlabel() in {"sigma", "dice", "method"}
    assert isinstance(viz.current(), viz.MatplotlibPlotter) and not isinstance(viz.current(), viz.SeabornPlotter)


def test_use_sets_the_global_backend() -> None:
    try:
        assert isinstance(viz.use("seaborn"), viz.SeabornPlotter) and isinstance(viz.current(), viz.SeabornPlotter)
    finally:
        viz.use("matplotlib")
    assert isinstance(viz.current(), viz.MatplotlibPlotter)


def test_figure_layout() -> None:
    fig, axes = viz.figure(5, columns=2)
    assert len(axes) == 5 and len(fig.axes) == 6


def test_trail_shows_what_each_step_wrote() -> None:
    trace = ko.trace(segmentation(), frame_with_disk(), flags={"open": False})
    fields = [viz.changed_field(event) for event in trace.leaves()]
    assert fields == ["extras.saturation", "mask", "auto", "contour"]  # the skipped step wrote nothing
    assert all(event.input is not event.frame for event in trace.leaves() if not event.skipped)
    assert viz.render(trace.leaves()[0].frame, "extras.saturation").ndim == 2


def test_constant_masks_are_not_normalized_to_black() -> None:
    fig = viz.show(np.ones((8, 8), bool))
    assert fig.axes[0].get_images()[0].get_clim() == (0, 1)


def test_heatmap_of_a_two_parameter_grid() -> None:
    data = pd.DataFrame({"a": [1, 1, 2, 2, 2], "b": [3, 4, 3, 4, 4], "dice": [0.1, 0.2, 0.3, 0.4, 0.6]})
    table = pivot(data, "a", "b", "dice")
    assert table.loc[4, 2] == pytest.approx(0.5) and list(table.columns) == [1, 2]
    for backend in ("matplotlib", "seaborn"):
        with ko.viz.using(backend):
            figure = ko.viz.heatmap(data, "a", "b", "dice", title="grid")
            assert figure.axes[0].get_title() == "grid"
            plt.close(figure)

"""The plotting backend: what to draw is decided by `kiroshi.viz`, how to draw it by a `Plotter`."""
# pyright: reportUnknownMemberType=false
# (matplotlib's own stubs leave some Axes/Figure method types partially unknown)

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from kiroshi.array import is_color
from kiroshi.types import Image

type Backend = Literal["matplotlib", "seaborn"]


@runtime_checkable
class Plotter(Protocol):
    """Draws on an existing matplotlib `Axes`. Data plots take a long-format DataFrame."""

    def image(self, ax: Axes, image: Image, title: str = "") -> None: ...

    def lines(self, ax: Axes, data: pd.DataFrame, x: str, y: str, hue: str | None = None) -> None: ...

    def bars(self, ax: Axes, data: pd.DataFrame, x: str, y: str, hue: str | None = None) -> None: ...

    def histogram(self, ax: Axes, data: pd.DataFrame, x: str, hue: str | None = None, bins: int = 30) -> None: ...

    def boxes(self, ax: Axes, data: pd.DataFrame, x: str, y: str) -> None: ...

    def heatmap(self, ax: Axes, data: pd.DataFrame, x: str, y: str, value: str, fmt: str = ".3f") -> None: ...


class MatplotlibPlotter:
    """Plain matplotlib: no extra dependency."""

    def image(self, ax: Axes, image: Image, title: str = "") -> None:
        if is_color(image):
            ax.imshow(image)
        else:  # masks on a fixed 0-1 scale, so an all-True mask is white instead of normalized to black
            limits = (0, 1) if image.dtype == np.bool_ else (None, None)
            ax.imshow(image, cmap="gray", vmin=limits[0], vmax=limits[1])
        ax.set_title(title)
        ax.set_axis_off()

    def lines(self, ax: Axes, data: pd.DataFrame, x: str, y: str, hue: str | None = None) -> None:
        for label, group in _groups(data, hue):
            ax.plot(group[x], group[y], marker="o", label=label)
        _finish(ax, x, y, hue)

    def bars(self, ax: Axes, data: pd.DataFrame, x: str, y: str, hue: str | None = None) -> None:
        categories = data[x].drop_duplicates().tolist()
        groups = _groups(data, hue)
        width = 0.8 / len(groups)
        for i, (label, group) in enumerate(groups):
            offset = (i - (len(groups) - 1) / 2) * width
            ax.bar([categories.index(value) + offset for value in group[x]], group[y], width=width, label=label)
        ax.set_xticks(range(len(categories)), [str(category) for category in categories])
        _finish(ax, x, y, hue)

    def histogram(self, ax: Axes, data: pd.DataFrame, x: str, hue: str | None = None, bins: int = 30) -> None:
        for label, group in _groups(data, hue):
            ax.hist(group[x], bins=bins, alpha=0.6, label=label)
        _finish(ax, x, "count", hue)

    def boxes(self, ax: Axes, data: pd.DataFrame, x: str, y: str) -> None:
        groups = _groups(data, x)
        ax.boxplot([group[y].to_numpy() for _, group in groups], tick_labels=[label for label, _ in groups])
        _finish(ax, x, y, None)

    def heatmap(self, ax: Axes, data: pd.DataFrame, x: str, y: str, value: str, fmt: str = ".3f") -> None:
        table = pivot(data, x, y, value)
        picture = ax.imshow(table.to_numpy(dtype=float), cmap="viridis", aspect="auto")
        for (row, column), cell in np.ndenumerate(table.to_numpy(dtype=float)):
            ax.text(column, row, format(cell, fmt), ha="center", va="center", color="white", fontsize="small")
        ax.set_xticks(range(len(table.columns)), [str(label) for label in table.columns])
        ax.set_yticks(range(len(table.index)), [str(label) for label in table.index])
        ax.figure.colorbar(picture, ax=ax, label=value)
        _finish(ax, x, y, None)


class SeabornPlotter(MatplotlibPlotter):
    """seaborn for the data plots (`pip install kiroshi-optics[seaborn]`); images still use matplotlib."""

    def __init__(self) -> None:
        self.sns: Any = import_module("seaborn")

    def lines(self, ax: Axes, data: pd.DataFrame, x: str, y: str, hue: str | None = None) -> None:
        self.sns.lineplot(data=data, x=x, y=y, hue=hue, marker="o", ax=ax)

    def bars(self, ax: Axes, data: pd.DataFrame, x: str, y: str, hue: str | None = None) -> None:
        self.sns.barplot(data=data, x=x, y=y, hue=hue, ax=ax)

    def histogram(self, ax: Axes, data: pd.DataFrame, x: str, hue: str | None = None, bins: int = 30) -> None:
        self.sns.histplot(data=data, x=x, hue=hue, bins=bins, ax=ax)

    def boxes(self, ax: Axes, data: pd.DataFrame, x: str, y: str) -> None:
        self.sns.boxplot(data=data, x=x, y=y, ax=ax)

    def heatmap(self, ax: Axes, data: pd.DataFrame, x: str, y: str, value: str, fmt: str = ".3f") -> None:
        self.sns.heatmap(
            pivot(data, x, y, value), annot=True, fmt=fmt, cmap="viridis", cbar_kws={"label": value}, ax=ax
        )


def pivot(data: pd.DataFrame, x: str, y: str, value: str) -> pd.DataFrame:
    """Long format to a `y` x `x` table of mean `value` (rows and columns sorted)."""
    return data.pivot_table(index=y, columns=x, values=value, aggfunc="mean").sort_index().sort_index(axis=1)


def _groups(data: pd.DataFrame, column: str | None) -> list[tuple[str, pd.DataFrame]]:
    if column is None:
        return [("", data)]
    return [(str(value), data[data[column] == value]) for value in data[column].drop_duplicates()]


def _finish(ax: Axes, x: str, y: str, hue: str | None) -> None:
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if hue is not None:
        ax.legend(title=hue)


_PLOTTERS: dict[Backend, type[MatplotlibPlotter]] = {"matplotlib": MatplotlibPlotter, "seaborn": SeabornPlotter}
_current: ContextVar[Plotter | None] = ContextVar("kiroshi_plotter", default=None)
_global: list[Plotter] = [MatplotlibPlotter()]


def current() -> Plotter:
    return _current.get() or _global[0]


def use(backend: Backend | Plotter) -> Plotter:
    """Sets the plotting backend for the whole program."""
    _global[0] = _make(backend)
    return _global[0]


@contextmanager
def using(backend: Backend | Plotter) -> Generator[Plotter]:
    """Uses `backend` inside the block only."""
    token = _current.set(_make(backend))
    try:
        yield current()
    finally:
        _current.reset(token)


def _make(backend: Backend | Plotter) -> Plotter:
    return _PLOTTERS[backend]() if isinstance(backend, str) else backend

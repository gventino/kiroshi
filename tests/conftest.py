from collections.abc import Iterator

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")  # no windows during tests

import kiroshi as ko
from steps import blank


@pytest.fixture
def frame() -> ko.Frame:
    return blank()


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")

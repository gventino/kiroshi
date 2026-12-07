import pytest

import kiroshi as ko
from steps import blank


@pytest.fixture
def frame() -> ko.Frame:
    return blank()

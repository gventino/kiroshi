from importlib.metadata import version

import kiroshi as ko


def test_version_is_exposed() -> None:
    assert ko.__version__ == version("kiroshi-optics")

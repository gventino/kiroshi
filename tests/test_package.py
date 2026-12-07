import kiroshi as ko


def test_version_is_exposed() -> None:
    assert ko.__version__ == "0.0.1"

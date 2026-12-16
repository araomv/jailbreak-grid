import pytest

from jbl.core import Registry


def test_register_get_build():
    reg: Registry[object] = Registry("thing")

    @reg.register("box")
    class Box:
        def __init__(self, size: int = 1) -> None:
            self.size = size

    assert reg.get("box") is Box
    assert reg.build("box", size=3).size == 3
    assert "box" in reg and reg.names() == ["box"]


def test_unknown_and_duplicate_names():
    reg: Registry[object] = Registry("thing")
    reg.register("a")(int)
    with pytest.raises(KeyError, match="registered: a"):
        reg.get("b")
    with pytest.raises(KeyError, match="already registered"):
        reg.register("a")(str)

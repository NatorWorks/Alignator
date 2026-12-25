"""Wayland und X11: Vorgaben des Systems dürfen den Start nicht verhindern."""
import pytest

from alignator import desktop


@pytest.mark.parametrize("wish,result", [
    ("", None), ("wayland", "wayland;xcb"), ("wayland-egl", "wayland-egl;xcb"), ("xcb", "xcb;wayland"),
    ("wayland;xcb", None), ("offscreen", None)])
def test_choice(wish, result):
    assert desktop.display_choice({"QT_QPA_PLATFORM": wish}) == result


def test_session(tmp_path):
    assert desktop.has_display({"DISPLAY": ":0"}) and desktop.has_display({"WAYLAND_DISPLAY": "wayland-0"})
    assert desktop.has_display({"QT_QPA_PLATFORM": "offscreen"})
    assert not desktop.has_display({"XDG_RUNTIME_DIR": str(tmp_path)}) and not desktop.has_display({})
    (tmp_path / "wayland-0").touch()
    assert desktop.has_display({"XDG_RUNTIME_DIR": str(tmp_path)})

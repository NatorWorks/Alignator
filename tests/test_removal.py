"""Deinstallation: erkennt die Installationsart und löscht nur, was zu Alignator gehört."""
import os
import subprocess

import pytest

from alignator import removal


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "share"))
    for name in ("config/alignator/einstellungen.json", "config/anderes/wichtig.txt",
                 "share/alignator-modelle/skyseg.onnx", "share/fotos/stern.dng"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    return tmp_path


def test_removes_only_own_folders(home):
    assert len(removal.personal_folders()) == 2
    removal.remove_personal()
    assert not (home / "config/alignator").exists() and not (home / "share/alignator-modelle").exists()
    assert (home / "config/anderes/wichtig.txt").exists() and (home / "share/fotos/stern.dng").exists()


def test_never_follows_links(home):
    removal.remove_personal()
    os.symlink(home / "share/fotos", home / "config/alignator")
    removal.remove_personal()
    assert (home / "share/fotos/stern.dng").exists()


def test_kind(monkeypatch):
    for k in ("FLATPAK_ID", "APPIMAGE"):
        monkeypatch.delenv(k, raising=False)
    assert removal.kind() == ""  # Quellcode
    monkeypatch.setenv("APPIMAGE", "/x/Alignator.AppImage")
    assert removal.kind() == "appimage"
    monkeypatch.setenv("FLATPAK_ID", removal.FLATPAK_ID)
    assert removal.kind() == "flatpak"


@pytest.mark.parametrize("code,done", [(0, True), (126, False), (127, False), (1, False)])
def test_answers(monkeypatch, code, done):
    monkeypatch.setattr(removal.shutil, "which", lambda name: "/usr/bin/" + name)
    seen = []

    def fake(command, **k):
        seen.append(command)
        return subprocess.CompletedProcess(command, code, "", "Fehler: gesperrt\n")
    monkeypatch.setattr(removal.subprocess, "run", fake)
    ok, note = removal.remove_package("rpm")
    assert ok is done and seen == [["pkexec", "rpm", "-e", "alignator"]]
    assert ("nichts entfernt" in note) == (code in (126, 127)) and ("gesperrt" in note) == (code == 1)

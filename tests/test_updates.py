import hashlib
import io as stdio
import json
import os

import pytest

from alignator import ai, updates


class Answer(stdio.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


@pytest.fixture
def server(monkeypatch, tmp_path):
    files = {}
    monkeypatch.setattr(updates, "_open", lambda url, timeout=15: Answer(files[url]))
    monkeypatch.setattr(ai, "_folder", lambda: str(tmp_path / "modelle"))

    def publish(tag, assets, digest=True):
        entries = []
        for name, data in assets.items():
            url = "https://example.org/" + name
            files[url] = data
            entries.append({"name": name, "browser_download_url": url,
                            "digest": "sha256:" + hashlib.sha256(data).hexdigest() if digest else None})
        files[updates.API.format("a/b")] = json.dumps([{"tag_name": tag, "assets": entries}]).encode()

    return publish


def test_appimage_update(server, monkeypatch, tmp_path):
    old = tmp_path / "Alignator.AppImage"
    old.write_bytes(b"alt")
    monkeypatch.setenv("APPIMAGE", str(old))
    server("v0.9", {"Alignator-0.9-x86_64.AppImage": b"x"})
    assert updates.check("a/b")["program"] is None
    server("v99.1", {"Alignator-99.1-Fedora.rpm": b"r", "Alignator-99.1-x86_64.AppImage": b"neu"})
    info = updates.check("a/b")["program"]
    assert info["version"] == "99.1" and info["name"].endswith("AppImage")
    updates.install_program(info)
    assert old.read_bytes() == b"neu" and os.access(old, os.X_OK)
    info["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="beschädigt"):
        updates.install_program(info)
    assert old.read_bytes() == b"neu" and len(list(tmp_path.glob("*.AppImage*"))) == 1
    server("v99.2", {"Alignator-99.2-x86_64.AppImage": b"n"}, digest=False)
    with pytest.raises(ValueError, match="Prüfsumme"):
        updates.install_program(updates.check("a/b")["program"])


def test_model_update(server):
    good = open(ai.SMALL, "rb").read()
    server("v1.0", {"ki-modell-2.onnx": b"kaputt"})
    with pytest.raises(ValueError, match="verworfen"):
        updates.install_model(updates.check("a/b")["model"])
    assert ai.model_version() == 1
    server("v1.0", {"ki-modell-2.onnx": good})
    updates.install_model(updates.check("a/b")["model"])
    assert ai.model_version() == 2 and updates.check("a/b")["model"] is None


def test_addresses():
    assert updates.clean_repo("https://github.com/name/alignator/releases") == "name/alignator"
    assert updates.clean_repo("name/alignator") == "name/alignator"
    assert updates.clean_repo("http://böse.example/x") == "" and updates.clean_repo("") == ""
    assert updates.number("1.10") > updates.number("1.9")
    with pytest.raises(ValueError):
        updates._open("http://example.org/x")


@pytest.mark.parametrize("tag, name, version", [
    ("v2.2", "Alignator-2.2-Fedora.rpm", "2.2"), ("MilkywayStacking", "Alignator-2.2.1-x86_64.AppImage", "2.2.1"),
    ("MilkywayStacking", "Alignator.rpm", ""), ("Version 3.0", "Alignator-Setup.exe", "3.0"),
    ("v9", "Alignator_2.10_Setup.exe", "2.10")])
def test_version_from_any_name(tag, name, version):
    """Auch ohne sauber benannte Veröffentlichung wird die Version erkannt."""
    assert updates._version_of(name, {"tag_name": tag, "name": None}) == version


def test_release_without_version_number(server, monkeypatch, tmp_path):
    monkeypatch.setenv("APPIMAGE", str(tmp_path / "Alignator.AppImage"))
    server("MilkywayStacking", {"Alignator-1.0-x86_64.AppImage": b"a", "Alignator-99.2-x86_64.AppImage": b"n",
                                "Alignator-99.1-x86_64.AppImage": b"m", "bild-99.9.png": b"b"})
    found = updates.check("a/b")
    assert found["program"]["version"] == found["newest"] == "99.2" and not found["note"]
    server("MilkywayStacking", {"Alignator-99.2-Fedora.rpm": b"r"})
    found = updates.check("a/b")
    assert found["program"] is None and found["newest"] == "99.2" and "kein Paket" in found["note"]
    server("MilkywayStacking", {})
    assert "noch kein Installationspaket" in updates.check("a/b")["note"]


def test_default_address():
    assert updates.default_repo() == "NatorWorks/Alignator"
    assert updates.clean_repo("https://github.com/NatorWorks/Alignator/releases/tag/x") == "NatorWorks/Alignator"

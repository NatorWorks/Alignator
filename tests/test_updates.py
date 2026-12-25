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
        files[updates.API.format("a/b")] = json.dumps({"tag_name": tag, "assets": entries}).encode()

    return publish


def test_appimage_update(server, monkeypatch, tmp_path):
    old = tmp_path / "Alignator.AppImage"
    old.write_bytes(b"alt")
    monkeypatch.setenv("APPIMAGE", str(old))
    server("v1.1", {"Alignator-1.1-x86_64.AppImage": b"x"})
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

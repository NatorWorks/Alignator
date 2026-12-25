"""Exif-Fenster und Belichtungssumme."""
import numpy as np
import pytest

from alignator import imageio as io
from alignator.pipeline import Pipeline, Settings
from test_all import frame, seq  # noqa: F401
from test_milkyway import CAMERA

pytest.importorskip("alignator.qt")


def test_texts():
    assert [io.seconds_text(t) for t in (None, 0, 0.004, 0.625, 2.5, 10, 160, 3725)] == [
        "", "", "1/250 s", "0.62 s", "2.5 s", "10 s", "2 min 40 s", "1 h 2 min 5 s"]


def test_colour_temperature():
    matrix = CAMERA["matrix"]

    def wb(x, y):  # Weißabgleich für Licht der Farbe x, y
        return 1 / (matrix @ [x / y, 1, (1 - x - y) / y])

    assert abs(io.colour_temperature(matrix, wb(0.3127, 0.3290)) - 6500) < 60  # Tageslicht D65
    assert abs(io.colour_temperature(matrix, wb(0.4476, 0.4074)) - 2856) < 60  # Glühlampe A
    assert io.colour_temperature(np.zeros((3, 3)), [1, 1, 1]) is None


def test_total_exposure(seq, tmp_path):  # noqa: F811
    paths = []
    for i in range(5):
        paths.append(str(tmp_path / f"{i}.dng"))
        io.write_image(paths[-1], frame(i), info=dict(CAMERA, shutter=10.0 if i else 8.0))
    out = str(tmp_path / "stapel.dng")
    p = Pipeline(Settings(lights=paths, output=out), log=lambda m: None)
    p.run()
    assert p.info["frames"] == 5 and p.info["total"] == pytest.approx(48) and p.info["isos"] == [6400]
    assert [(t, used) for _, t, used in p.info["images"]] == [(8, True)] + [(10, True)] * 4
    from alignator.dialogs import exif_rows
    rows = {k: (a, b) for k, a, b in exif_rows(paths[1], io.photo_data(paths[1]), p.info, out)}
    assert rows["Kamera"] == ("Nikon D750", "Nikon D750") and rows["Objektiv"][1] == "20mm f/1.8"
    assert rows["Gesamte Belichtungszeit"] == ("10 s", "48 s") and rows["Verschlusszeit"][1] == "8 s – 10 s"
    assert rows["Aufnahmen"] == ("1", "5") and " K" in rows["Weißabgleich"][0]
    assert "20,0" not in rows["Brennweite"][0] and rows["ISO-Wert"][1] == "6400"
    # ohne Angaben: nichts erfinden
    q = Pipeline(Settings(lights=seq, output=""), log=lambda m: None)
    q.run()
    rows = {k: (a, b) for k, a, b in exif_rows(seq[0], io.photo_data(seq[0]), q.info)}
    assert q.info["total"] is None and rows["Gesamte Belichtungszeit"] == ("–", "–") and rows["Kamera"][0] == "–"


def test_skipped_frames_do_not_count(seq, tmp_path):  # noqa: F811
    paths = []
    for i in range(4):
        paths.append(str(tmp_path / f"{i}.dng"))
        io.write_image(paths[-1], frame(i), info=dict(CAMERA, shutter=10.0))
    paths.append(str(tmp_path / "zz_wolken.dng"))
    grey = np.random.default_rng(1).normal(0.2, 0.01, frame(0).shape).astype(np.float32)
    io.write_image(paths[-1], grey, info=dict(CAMERA, shutter=10.0))
    p = Pipeline(Settings(lights=paths, base=paths[1], output=""), log=lambda m: None)
    p.run()
    assert p.info["frames"] == 4 and p.info["total"] == pytest.approx(40)


def test_unused_images_are_listed(seq, tmp_path):  # noqa: F811
    """Ein nicht ausrichtbares Bild steht in der Liste, zählt aber nicht zur Belichtungszeit."""
    paths = []
    for i in range(6):
        paths.append(str(tmp_path / f"{i}.dng"))
        image = frame(i) if i != 5 else np.full_like(frame(0), 0.05)
        io.write_image(paths[-1], image, info=dict(CAMERA, shutter=30.0))
    p = Pipeline(Settings(lights=paths, output=str(tmp_path / "s.dng")), log=lambda m: None)
    p.run()
    assert [used for *_, used in p.info["images"]] == [True] * 5 + [False]
    assert p.info["frames"] == 5 and p.info["total"] == pytest.approx(150)


def test_gear_text():
    """Kamera und Objektiv in der Leiste; Fehlendes und Platzhalter erscheinen nicht."""
    from alignator import dialogs
    assert dialogs.gear_text({"make": "Sony", "model": "ILCE-7M3", "lens": "SAMYANG AF 24mm F1.8", "aperture": 2.0}) == "Sony ILCE-7M3 · SAMYANG AF 24mm F1.8 · f/2"
    assert dialogs.gear_text({"make": "Canon", "model": "Canon EOS 1300D", "lens": "----"}) == "Canon EOS 1300D"
    assert dialogs.gear_text({"lens": "35mm f/2"}) == "35mm f/2"
    assert dialogs.gear_text({}) == ""

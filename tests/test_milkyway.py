"""Milchstraße: Signal muss jede Bearbeitung überstehen und im RAW-Konverter ankommen."""
import os
import stat
import sys

import cv2
import numpy as np
import pytest

from alignator import handover, imageio as io, post
from alignator.pipeline import Pipeline, Settings

H, W = 600, 900


@pytest.fixture(scope="module")
def scene():
    """(Bild, Himmelsmaske, Milchstraße, Dunst) mit bekannten Anteilen."""
    r = np.random.default_rng(3)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = ((xx - 480) * 0.9 + (yy - 250) * 0.43) / W
    band = np.exp(-(d / 0.09) ** 2 / 2) * (1 - 0.6 * np.exp(-((d + 0.02) / 0.02) ** 2))
    milky = (band[..., None] * [0.008, 0.007, 0.006]).astype(np.float32)
    glow = (0.015 + (yy / H)[..., None] ** 3 * np.array([0.03, 0.02, 0.01])).astype(np.float32)
    ground = yy > 480 + 30 * np.sin(xx / 60)
    img = np.where(ground[..., None], 0.003, milky + glow).astype(np.float32)
    for x, y in zip(r.integers(5, W - 5, 300), r.integers(5, 440, 300)):
        img[y - 1:y + 2, x - 1:x + 2] += 0.2
    img += r.normal(0, 3e-4, img.shape).astype(np.float32)
    return img, (~ground).astype(np.float32), milky, glow


def shares(img, scene):
    """Wie viel von Milchstraße und Dunst im Bild steckt (1.0 = unverändert)."""
    _, mask, milky, glow = scene
    s = np.dstack([cv2.GaussianBlur(cv2.medianBlur(np.ascontiguousarray(img[..., c]), 5), (0, 0), 3)
                   for c in range(3)])
    sel = cv2.erode(mask, np.ones((31, 31))) > 0.5
    sel[:20], sel[:, :20], sel[:, -20:] = False, False, False
    out = []
    for c in range(3):
        A = np.c_[milky[sel][:, c], glow[sel][:, c], np.ones(sel.sum())]
        out.append(np.linalg.lstsq(A, s[sel][:, c], rcond=None)[0][:2])
    return np.array(out).T


def test_light_pollution_keeps_milky_way(scene):
    milky, glow = shares(post.reduce_light_pollution(scene[0], scene[1], "uneven", 1.0), scene)
    assert (milky > 0.85).all() and (glow < 0.15).all(), (milky, glow)


def test_enhancement_is_clear_and_faithful(scene):
    img, mask = scene[:2]
    out = post.enhance_milky_way(img, mask, 1.0)
    milky, glow = shares(out, scene)
    assert (milky > 2.2).all() and (milky < 3.0).all() and np.ptp(milky) < 0.1, milky
    assert np.abs(glow - 1).max() < 0.2, glow
    assert np.abs(out - img)[560:].max() < 2e-4  # Boden unberührt
    grain = [np.std(a[:, 1:] - a[:, :-1]) for a in (img[100:140, 20:200, 1], out[100:140, 20:200, 1])]
    assert abs(grain[1] / grain[0] - 1) < 0.02  # kein zusätzliches Rauschen


@pytest.mark.parametrize("shift", [0, 7, -5])
def test_no_seam_even_with_wrong_mask(scene, shift):
    """Liegt die Maske neben dem Horizont, darf man das am Himmel nicht sehen."""
    img, true = scene[:2]
    k = np.ones((2 * abs(shift) + 1,) * 2, np.uint8)
    mask = cv2.erode(true, k) if shift > 0 else cv2.dilate(true, k)
    for change in (post.enhance_milky_way(img, mask, 1.0), post.reduce_light_pollution(img, mask, "uneven", 0.8)):
        d = (change - img).mean(axis=2)
        edge = (true < 0.5).argmax(axis=0)
        jumps = [abs(d[y - 24:y - 16, x].mean() - d[y - 6:y - 2, x].mean()) / img[y - 24:y - 2, x].mean()
                 for x, y in list(enumerate(edge))[20:-20:5]]
        assert np.mean(jumps) < 0.08, np.mean(jumps)


def test_enhancement_without_structure_or_sky():
    flat = np.full((300, 400, 3), 0.02, np.float32)
    flat += np.random.default_rng(1).normal(0, 1e-3, flat.shape).astype(np.float32)
    assert np.abs(post.enhance_milky_way(flat, np.ones((300, 400), np.float32), 1.0) - flat).max() < 1.5e-3
    assert np.array_equal(post.enhance_milky_way(flat, np.zeros((300, 400), np.float32), 1.0), flat)


CAMERA = {"make": "Nikon", "model": "D750", "lens": "20mm f/1.8", "focal": 20.0, "aperture": 1.8,
          "shutter": 10.0, "iso": 6400.0, "time": [2026, 8, 12, 23, 5, 0], "wb": np.array([2.0, 1.0, 1.5]),
          "matrix": np.array([[0.9020, -0.2890, -0.0715], [-0.4535, 1.2436, 0.2348],
                              [-0.0934, 0.1919, 0.7086]])}


@pytest.mark.parametrize("info", [{}, CAMERA])
def test_dng_round_trip(tmp_path, scene, info):
    path = str(tmp_path / "ä.dng")
    img = np.clip(scene[0], 0.001, 0.9)
    io.write_image(path, img, info=info)
    assert np.percentile(np.abs(io.read_image(path) - img), 99.9) < 1e-3
    back = io.camera_info(path)
    if info:
        assert back["model"].endswith("D750") and np.isclose(back["shutter"], 10) and back["iso"] == 6400
        assert np.allclose(back["wb"] / back["wb"][1], info["wb"], atol=0.01)
    assert 0 < io.baseline_exposure(img) <= 3


def test_one_white_balance_for_all(tmp_path):
    """Aufnahmen mit wechselndem automatischem Weißabgleich dürfen keine Farbe verschieben."""
    from alignator.calibrate import Calibrator
    path = []
    img = np.full((200, 300, 3), 0.2, np.float32)
    for k, red in enumerate((2.0, 2.3)):
        path.append(str(tmp_path / f"{k}.dng"))
        info = dict(CAMERA, wb=np.array([red, 1.0, 1.5]))
        # gleiche Sensorwerte, nur die Angabe zum Weißabgleich ist verschieden
        cam = info["matrix"] @ io.SRGB_TO_XYZ
        cam /= cam.sum(axis=1, keepdims=True)
        rgb = np.linalg.inv(cam) @ (cam @ [0.2, 0.2, 0.2] * [red / 2.0, 1, 1])
        io.write_image(path[-1], (img * 0 + rgb).astype(np.float32), info=info)
    own = [Calibrator().load(p).mean(axis=(0, 1)) for p in path]
    same = [Calibrator(white_balance=[2.0, 1.0, 1.5, 1.0]).load(p).mean(axis=(0, 1)) for p in path]
    assert np.abs(own[0] - own[1]).max() > 0.01 and np.abs(same[0] - same[1]).max() < 1e-3


def test_faint_values_below_zero_survive():
    s = Settings(milky_way=0.3)
    img = np.random.default_rng(2).normal(0, 1e-3, (300, 400, 3)).astype(np.float32)
    out = Pipeline(s)
    out.size = (400, 300)
    assert abs(float(out._finish(img, np.ones((300, 400), np.float32)).mean())) < 1e-3


@pytest.mark.skipif(sys.platform == "win32", reason="Linux")
def test_desktop_files_and_formats(tmp_path):
    entry = tmp_path / "org.darktable.darktable.desktop"
    entry.write_text("[Desktop Entry]\nName=Mein Konverter\nExec=/usr/bin/env \"a b\" --x %U\n[Action]\nExec=nein\n")
    assert handover.command(str(entry), "/b/ä b.dng") == ["/usr/bin/env", "a b", "--x", "/b/ä b.dng"]
    assert handover.label(str(entry)) == "Mein Konverter" and handover.problem(str(entry)) == ""
    assert handover.suggested_format(r"C:\Program Files\DxO\DxO PhotoLab 9\DxO.PhotoLab.exe") == "tif"
    assert handover.suggested_format("/usr/bin/darktable") == "dng"
    tool = tmp_path / "x.AppImage"
    tool.write_text("#!/bin/sh\n")
    assert "kein ausführbares" in handover.problem(str(tool))
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    assert handover.problem(str(tool)) == "" and handover.label(str(tool)) == "x"
    with pytest.raises(ValueError):
        handover.start(str(tmp_path / "fehlt"), os.fspath(tool))


def test_motion_does_not_eat_the_horizon():
    """Säume entlang des Horizonts sind Scheinbewegung, große Gebiete echte Korrekturen."""
    from alignator import sky
    old = np.ones((400, 600), np.uint8)
    old[300:] = 0
    new = old.copy()
    new[260:300] = 0          # 40 Pixel Saum, Sterne sind 40 Pixel gewandert
    assert np.array_equal(sky._only_thick(new, old, 40), old)
    new[60:260, 100:400] = 0  # großer Boden, den die KI übersehen hat
    out = sky._only_thick(new, old, 40)
    assert (out[90:230, 130:370] == 0).all() and (out[262:300, 520:] == 1).all()


needs_team = pytest.mark.skipif(not __import__("alignator.ai").ai.team_available(), reason="KI-Modelle fehlen")


def night(tree=True):
    r = np.random.default_rng(8)
    yy, xx = np.mgrid[0:500, 0:750].astype(np.float32)
    soil = (yy > 380 + 25 * np.sin(xx / 70)).astype(np.uint8)
    if tree:
        cv2.line(soil, (500, 400), (500, 150), 1, 9)
        for a in range(-60, 61, 20):
            cv2.line(soil, (500, 260), (500 + 2 * a, 150 + abs(a)), 1, 4)
    img = np.where(soil[..., None] > 0, 0.002, 0.012 + 0.02 * (yy / 500)[..., None] ** 3).astype(np.float32).repeat(3, 2)
    img[r.integers(0, 370, 250), r.integers(0, 750, 250)] += 0.15
    return np.clip(img + r.normal(0, 4e-4, img.shape), 0, 1).astype(np.float32), 1 - soil.astype(np.float32)


@needs_team
def test_team_mask_is_precise(tmp_path, monkeypatch):
    from alignator import config, sky
    monkeypatch.setattr(config, "folder", lambda: str(tmp_path))
    img, truth = night()
    mask = sky.fine_mask(img)
    assert mask.shape == truth.shape and ((mask > 0.5) != (truth > 0.5)).mean() < 0.01
    assert ((mask[160:370, 495:506] < 0.5).mean()) > 0.9  # der Stamm gehört zum Boden
    painted = cv2.erode(truth, np.ones((7, 7)))           # ungenau gemalt
    better = sky.refine_painted(img, painted)
    assert np.abs(better - truth).mean() < 0.6 * np.abs(painted - truth).mean()


@needs_team
def test_small_gaps_stay_sky(tmp_path, monkeypatch):
    """Himmel zwischen Stamm und Ästen ist klein, aber Himmel; ein helles Fenster ist keiner."""
    from alignator import config, sky
    monkeypatch.setattr(config, "folder", lambda: str(tmp_path))
    img, truth = night()
    cv2.rectangle(img, (420, 230), (580, 290), (0.002, 0.002, 0.002), 12)  # Rahmen am Baum mit Himmel darin
    cv2.rectangle(truth, (420, 230), (580, 290), 0.0, 12)
    img[430:445, 200:215] = (0.09, 0.07, 0.03)
    mask = sky.fine_mask(img)
    assert (mask[250:270, 435:480] > 0.5).mean() > 0.9 and (mask[430:445, 200:215] > 0.5).mean() < 0.1
    assert ((mask > 0.5) != (truth > 0.5)).mean() < 0.012


@needs_team
def test_learns_from_corrections(tmp_path, monkeypatch):
    """Dieselbe Verwechslung in mehreren Bildern korrigiert: danach macht die KI sie nicht mehr."""
    from alignator import config, learning
    monkeypatch.setattr(config, "folder", lambda: str(tmp_path))
    learning._cache.clear()
    r = np.random.default_rng(4)

    def case():  # rötlicher Fels oben im Bild, den alle KIs für Himmel halten
        t = np.clip(r.normal(0.4, 0.03, (120, 160, 3)), 0, 1).astype(np.float32)
        truth = np.ones((120, 160), np.float32)
        truth[90:] = 0
        t[90:] *= 0.4
        x = int(r.integers(0, 110))
        truth[10:60, x:x + 50] = 0
        t[10:60, x:x + 50] = t[10:60, x:x + 50] * [1.7, 0.8, 0.5]
        p = np.where(np.arange(120)[:, None] < 90, 0.85, 0.05).astype(np.float32) * np.ones((120, 160), np.float32)
        return (t, p, p, p), truth

    error = lambda p, truth: float(((p > 0.5) != (truth > 0.5)).mean())
    for _ in range(5):
        seen, truth = case()
        learning.learn(*seen, truth)
    seen, truth = case()
    assert learning.count() == 5 and learning.active()
    assert error(learning.adjust(*seen), truth) < 0.3 * error(seen[3], truth)
    # widersprüchliche Beispiele dürfen nichts verschlechtern
    learning.forget()
    assert learning.count() == 0 and learning.adjust(*seen) is seen[3]
    for _ in range(4):
        seen, truth = case()
        learning.learn(*seen, (r.random(truth.shape) > 0.5).astype(np.float32))
    assert not learning.active()


def test_flares_and_bright_stars_stay_sky():
    """Linsenreflex und heller Stern sind Himmel, ein scharf umrissenes Blatt daneben bleibt Boden."""
    from alignator import sky
    h, w = 600, 900
    sky_img = np.full((h, w, 3), 0.3, np.float32)
    flare, star, leaf = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    cv2.circle(flare, (650, 200), 40, 1, -1)
    cv2.circle(star, (400, 150), 4, 1, -1)
    cv2.ellipse(leaf, (200, 200), (14, 6), 20, 0, 360, 1, -1)
    t = sky_img + 0.2 * cv2.GaussianBlur(flare, (0, 0), 6)[..., None] + 0.6 * cv2.GaussianBlur(star, (0, 0), 1)[..., None]
    t = t * (1 - 0.8 * cv2.GaussianBlur(leaf, (0, 0), 0.7)[..., None])
    p = 1 - np.maximum(np.maximum(flare, star), leaf)
    p[500:] = 0
    t[500:] = 0.05
    out = sky._without_specks(t, p, np.where(np.arange(h)[:, None] < 500, 0.7, 0.0).repeat(w, 1).astype(np.float32))
    assert out[200, 650] > 0.9 and out[150, 400] > 0.9 and out[200, 200] < 0.1 and out[550, 400] < 0.1


def test_changes_are_documented():
    import pathlib

    from alignator import __version__
    text = (pathlib.Path(__file__).parent.parent / "AENDERUNGEN.txt").read_text(encoding="utf-8")
    assert f"Version {__version__} " in text[:400]


def test_ai_lifts_only_the_milky_way(scene):
    """Dieselbe Szene mit Milchstraße und mit einer gleich hellen, glatten Lichtglocke ohne Sterndichte."""
    from alignator import galaxy
    assert galaxy.available()
    img, mask, milky, _ = scene
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dome = np.exp(-((xx - 200) / 200) ** 2 - ((yy - 480) / 130) ** 2)[..., None] * np.float32([0.012, 0.008, 0.004])
    ground = mask[..., None] < 0.5
    only_dome = np.where(ground, img, img - milky + dome).astype(np.float32)
    texts = []
    lifted = [(post.enhance_milky_way(i, mask, 1.0, log=texts.append) - i)[mask > 0.5].mean() for i in (img, only_dome)]
    assert lifted[0] > 5 * max(lifted[1], 0), lifted
    assert "erkannt" in texts[0]


def test_enhancement_without_ai_still_works(scene, monkeypatch):
    img, mask = scene[:2]
    milky, _ = shares(post.enhance_milky_way(img, mask, 1.0, use_ai=False), scene)
    assert (milky > 1.7).all()

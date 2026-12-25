"""Tests mit künstlichem Sternhimmel: python3 -m pytest tests"""
import numpy as np
import cv2
import pytest
import tifffile

from alignator import align, imageio as io
from alignator.pipeline import Pipeline, Settings

W, H, HORIZON = 900, 600, 430
rng = np.random.default_rng(3)
STARS = np.c_[rng.uniform(-100, W + 100, 500), rng.uniform(-100, H, 500), rng.uniform(.08, .9, 500)]


def pose(i, k1=0.0):
    a = np.radians(0.25 * i)
    c = np.array([W / 2, H / 2])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = (STARS[:, :2] - c) @ R.T + [3.0 * i, 1.0 * i]
    r2 = (p ** 2).sum(1, keepdims=True) / (W / 2) ** 2
    return p * (1 + k1 * r2) + c


def frame(i, ground=True, k1=0.0, noise=0.012, plane=False):
    img = np.zeros((H, W), np.float32)
    for (x, y), b in zip(pose(i, k1), STARS[:, 2]):
        if 5 < x < W - 6 and 5 < y < H - 6:
            x0, y0 = int(x) - 4, int(y) - 4
            yy, xx = np.mgrid[y0:y0 + 9, x0:x0 + 9]
            img[y0:y0 + 9, x0:x0 + 9] += b * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.3 ** 2))
    img += 0.06
    if ground:
        img[HORIZON:] = 0.02
        img[HORIZON + 40:HORIZON + 90, 200:320] = 0.2  # "Haus"
    if plane:
        cv2.line(img, (100, 80), (700, 300), 0.9, 2)
    img += np.random.default_rng(100 + i).normal(0, noise, img.shape).astype(np.float32)
    return np.repeat(np.clip(img, 0, 1)[:, :, None], 3, 2)


@pytest.fixture(scope="module")
def seq(tmp_path_factory):
    d = tmp_path_factory.mktemp("lights")
    paths = []
    for i in range(8):
        p = str(d / f"img_{i:02d}.tif")
        io.write_image(p, frame(i, plane=i == 2), "srgb")
        paths.append(p)
    return paths


def run(seq, tmp_path, name="out.tif", **kw):
    s = Settings(lights=seq, output=str(tmp_path / name), **kw)
    out = Pipeline(s, log=lambda m: None).run()
    return out


def test_distortion_alignment():
    a, b = frame(0, False, k1=0.04), frame(6, False, k1=0.04)
    sa, sb = align.detect_stars(a), align.detect_stars(b)
    good = align.estimate(sa, sb, (W, H), "complex")
    plain = align.estimate(sa, sb, (W, H), "off")
    assert good.rms < 0.35 and good.matches > 100
    assert plain is None or good.rms < plain.rms


def test_align_removes_plane_and_noise(seq, tmp_path):
    out = io.read_image(run(seq, tmp_path, sky="boundary",
                            boundary=[(0, HORIZON / H), (1, HORIZON / H)]))
    clean = frame(4, noise=0)
    err = np.abs(out - clean)[20:HORIZON - 30, 40:W - 40]
    single = np.abs(frame(4) - clean)[20:HORIZON - 30, 40:W - 40]
    assert err.mean() < 0.6 * single.mean()
    assert abs(out[190, 400].mean() - clean[190, 400].mean()) < 0.05  # Flugzeug weg


@pytest.mark.parametrize("sky", ["boundary", "auto"])
def test_freeze_ground(seq, tmp_path, sky):
    out = io.read_image(run(seq, tmp_path, mode="freeze", sky=sky,
                            boundary=[(0, HORIZON / H), (1, HORIZON / H)]))
    clean = frame(4, noise=0)
    assert np.abs(out - clean)[HORIZON + 15:].mean() < 0.01
    assert np.abs(out - clean)[20:HORIZON - 30, 40:W - 40].mean() < 0.012


@pytest.mark.parametrize("kw", [
    dict(method="mean"), dict(method="median"), dict(mode="accumulate"), dict(mode="trails"),
    dict(upscale2=True), dict(merge_pixels=True, light_pollution="deepsky"),
    dict(light_pollution="iaa", star_enhance=0.7, denoise=True, neutralize=True,
         auto_brightness=True, hdr=True, color_space="adobe"),
    dict(distortion="lens", unify_exposure=True, min_quality=0.2),
])
def test_modes(seq, tmp_path, kw):
    out = io.read_image(run(seq, tmp_path, **kw))
    factor = 2 if kw.get("upscale2") else 0.5 if kw.get("merge_pixels") else 1
    assert out.shape == (H * factor, W * factor, 3) and np.isfinite(out).all()


@pytest.mark.parametrize("ext", ["jpg", "png", "fits"])
def test_formats(seq, tmp_path, ext):
    assert io.read_image(run(seq, tmp_path, "o." + ext, method="mean")).shape == (H, W, 3)


def test_align_only_and_timelapse(seq, tmp_path):
    import os
    assert len(os.listdir(run(seq, tmp_path, mode="align_only"))) == 8
    folder = run(seq, tmp_path, "t.jpg", timelapse=5, video=True)
    assert len(os.listdir(folder)) == 4 and (tmp_path / "t.mp4").stat().st_size > 1000


def test_never_overwrites_input(seq):
    with pytest.raises(ValueError):
        Settings(lights=seq, output=seq[0]).validate()


def write_dng(path, mosaic):
    """Minimales DNG mit RGGB-Mosaik, um den RAW-Weg zu prüfen."""
    ident = (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1)
    tags = [(33421, "H", 2, (2, 2), True), (33422, "B", 4, (0, 1, 1, 2), True),
            (50706, "B", 4, (1, 4, 0, 0), True), (50708, "s", 0, "Test", True),
            (50714, "H", 1, 512, True), (50717, "I", 1, 16383, True),
            (50721, "2i", 9, ident, True), (50728, "2I", 3, (1, 1, 1, 1, 1, 1), True)]
    tifffile.imwrite(path, mosaic, photometric=32803, extratags=tags, subfiletype=0)


def test_raw_with_darks_and_flats(tmp_path):
    pytest.importorskip("rawpy")
    hot = (rng.integers(20, 400, 200), rng.integers(20, 800, 200))

    def raw(img, name):
        m = (img * 15000 + 512).astype(np.uint16)
        m[hot] = 15000
        write_dng(str(tmp_path / name), m)
        return str(tmp_path / name)

    lights = [raw(frame(i)[:, :, 0], f"l{i}.dng") for i in range(5)]
    darks = [raw(np.zeros((H, W)), f"d{i}.dng") for i in range(2)]
    flats = [raw(np.full((H, W), 0.5), "f.dng")]
    out = io.read_image(run(lights, tmp_path, darks=darks, flats=flats, hot_pixels=False))
    assert out.shape == (H, W, 3)
    assert np.median(out[hot]) < 0.25


def test_fast_maps_are_exact():
    t = align.estimate(align.detect_stars(frame(0, False, k1=0.04)),
                       align.detect_stars(frame(6, False, k1=0.04)), (W, H))
    for scale in (1, 2):
        mx, my = t.maps(scale)
        ys, xs = np.mgrid[0:H * scale:37, 0:W * scale:41]
        exact = t.apply((np.c_[xs.ravel(), ys.ravel()] + 0.5) / scale - 0.5)
        fast = np.c_[mx[ys, xs].ravel(), my[ys, xs].ravel()]
        assert np.abs(exact - fast).max() < 0.02


def test_auto_mask_and_local_normalisation(seq, tmp_path):
    from alignator import sky
    for use_ai in (True, False):
        img = frame(3)
        m = sky.auto_mask(img, align.detect_stars(img), use_ai)
        assert m.shape == (H, W) and 0 <= m.min() <= m.max() <= 1


def test_ai_model_runs():
    from alignator import ai
    p = ai.sky_probability(frame(0))
    assert p is not None and p.shape == (H, W)

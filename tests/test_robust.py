"""Rechenkern, Speichermangel, Abbruch und defekte Dateien."""
import os

import numpy as np
import pytest

from alignator import imageio as io, kernel
from alignator.pipeline import Cancelled, Pipeline, Settings
from test_all import H, W, frame, seq  # noqa: F401


@pytest.mark.skipif(kernel.LIB is None, reason="C-Kern nicht vorhanden")
@pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 33])
def test_kernel_matches_numpy(n, monkeypatch):
    r = np.random.default_rng(n)
    data = [np.clip(r.normal(5000, 200, (30, 70, 3)), 0, 65534).astype(np.uint16) for _ in range(n)]
    data[0][r.random((30, 70)) < 0.05] = 40000
    valid = [(r.random((30, 70)) > 0.05).astype(np.uint8) for _ in range(n)]
    args = (data, valid, r.integers(-50, 50, (n, 3)), r.uniform(0.3, 1, n))
    model = np.array([[30000, 1.5]] * 3)
    for method in ("mean", "median", "sigma"):
        a, ra = kernel.stack(*args, method, 2.5, model)
        with monkeypatch.context() as m:
            m.setattr(kernel, "LIB", None)
            b, rb = kernel.stack(*args, method, 2.5, model)
        assert ra == rb and np.array_equal(np.isnan(a), np.isnan(b))
        assert np.nanmax(np.abs(a - b)) < 2e-5


def test_disk_and_ram_give_same_result(seq, tmp_path):
    results = []
    for ram in (0, 1):  # 1 MB erzwingt temporäre Dateien
        out = str(tmp_path / f"{ram}.tif")
        Pipeline(Settings(lights=seq, output=out, mode="freeze", sky="auto", ram_mb=ram),
                 log=lambda m: None).run()
        results.append(io.read_image(out))
    assert np.abs(results[0] - results[1]).max() < 1e-4
    assert not [f for f in os.listdir(tmp_path) if f.startswith("alignator-")]


def test_cancel_cleans_up(seq, tmp_path):
    calls = [0]

    def cancel():
        calls[0] += 1
        return calls[0] > 12

    with pytest.raises(Cancelled):
        Pipeline(Settings(lights=seq, output=str(tmp_path / "x.tif"), ram_mb=1),
                 log=lambda m: None, cancel=cancel).run()
    assert os.listdir(tmp_path) == []


def test_unusable_frame_is_skipped(seq, tmp_path):
    cloudy = str(tmp_path / "zz_wolken.tif")
    noise = np.random.default_rng(9).normal(0.2, 0.01, (H, W, 1)).repeat(3, 2).astype(np.float32)
    io.write_image(cloudy, noise)
    log = []
    out = Pipeline(Settings(lights=seq + [cloudy], base=seq[4], output=str(tmp_path / "o.tif")),
                   log=log.append).run()
    assert any("ÜBERSPRUNGEN" in line for line in log)
    clean = frame(4, noise=0)
    assert np.abs(io.read_image(out) - clean)[20:400, 40:-40].mean() < 0.01


def test_broken_file_gives_clear_error(seq, tmp_path):
    bad = tmp_path / "kaputt.jpg"
    bad.write_bytes(b"kein Bild")
    with pytest.raises(ValueError):
        Pipeline(Settings(lights=seq + [str(bad)], output=str(tmp_path / "o.tif")),
                 log=lambda m: None).run()


def software_gpu(monkeypatch):
    """Vulkan-Softwaretreiber (llvmpipe) als Ersatz für eine Grafikkarte."""
    from alignator import gpu
    wgpu = pytest.importorskip("wgpu")
    found = [a for a in wgpu.gpu.enumerate_adapters_sync() if a.info["backend_type"] == "Vulkan"]
    if not found:
        pytest.skip("kein Vulkan")
    monkeypatch.setattr(gpu, "_adapters", [("Test", found[0])])
    return gpu


@pytest.mark.parametrize("kw", [{}, {"mode": "freeze", "sky": "auto"}, {"upscale2": True},
                                {"method": "median"}, {"method": "mean"}, {"ai_denoise": 1.0}])
def test_gpu_equals_cpu(seq, tmp_path, monkeypatch, kw):
    software_gpu(monkeypatch)
    results = []
    everything = {"stack": 1e6, "warp": 1.0, "ai": 1e6}  # die Karte bekommt so viel wie möglich
    for use in (False, True):
        log = []
        p = Pipeline(Settings(lights=seq, output="", gpu=use, gpu_use=everything, **kw), log=log.append)
        p.run()
        if use:
            assert p._gpu_done["rows"] > 0 and p._gpu_done["warps"] > 0, p._gpu_done
        assert any("Grafikkarte: Test" in x for x in log) == use
        assert not any("ausgefallen" in x for x in log), log
        results.append(p.result)
    d = np.abs(results[0] - results[1])
    assert np.median(d) < 1e-4 and np.percentile(d, 99) < 4e-3


@pytest.mark.parametrize("job", ["stack", "warp", "denoise"])
def test_gpu_failure_falls_back(seq, monkeypatch, job):
    """Fällt die Karte mitten in der Arbeit aus, ist das Ergebnis trotzdem vollständig."""
    gpu = software_gpu(monkeypatch)
    plain = Pipeline(Settings(lights=seq, output="", ai_denoise=0.5), log=lambda m: None)
    plain.run()
    real, calls = getattr(gpu.Gpu, job), [0]

    def breaks(*a, **k):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("Karte weg")
        return real(*a, **k)

    monkeypatch.setattr(gpu.Gpu, job, breaks)
    monkeypatch.setattr(gpu.Gpu, "block_rows", lambda self, n, w: 64)
    log = []
    p = Pipeline(Settings(lights=seq, output="", gpu=True, ai_denoise=0.5,
                          gpu_use={"stack": 5, "warp": 1, "ai": 5}), log=log.append)
    p.run()
    if calls[0] >= 2:
        assert any("ausgefallen" in x for x in log)
    d = np.abs(p.result - plain.result)
    assert np.median(d) < 1e-4 and np.percentile(d, 99) < 4e-3


@pytest.mark.skipif(kernel.LIB is None, reason="Zeitmessung nur mit C-Kern sinnvoll")
def test_gpu_shares_work_without_slowing_down(monkeypatch):
    """Nachgestellte Karte mit bekanntem Tempo: gemeinsam schneller, und nie viel langsamer als allein."""
    import time
    from alignator import pipeline as pl
    n, h, w = 8, 1200, 200
    r = np.random.default_rng(1)
    frames = [r.integers(4000, 6000, (h, w, 3)).astype(np.uint16) for _ in range(n)]

    class Cube:
        def __init__(self):
            self.n, self.h, self.w = n, h, w

        def rows(self, i, y, k):
            return frames[i][y:y + k]

        def valid_rows(self, i, y, k):
            return np.ones((k, w), np.uint8)

    plain, clock = kernel.stack, 0.0005

    def slow(data, *a, **k):  # Prozessor: 0,5 ms je Zeile und Kern
        time.sleep(clock * len(data[0]))
        return plain(data, *a, **k)

    class Card:
        name, factor, rows = "Test", 1.0, 0

        def block_rows(self, n, w):
            return 400

        def stack(self, data, valid, offsets, weights, method, kappa, model, strong_kappa=None):
            time.sleep(clock / pl.hardware.cores() / self.factor * len(data[0]))
            Card.rows += len(data[0])
            img, _ = plain(data, valid, offsets, weights, method, kappa, model)
            return img if strong_kappa is None else (img, np.zeros((*img.shape[:2], 1), np.uint32))

    monkeypatch.setattr(pl.kernel, "stack", slow)
    times, results = {}, {}
    for factor in (0, 3.0, 1.0, 0.25):
        p = Pipeline(Settings(gpu_use={"stack": 1.0}), log=lambda m: None)
        p.budget = 1e9
        if factor:
            p.gpu = Card()
            p.gpu.factor = factor
        t = time.perf_counter()
        results[factor] = p._combine(Cube(), list(range(n)), np.ones(n, np.float32), None, (0, 1))
        times[factor] = time.perf_counter() - t
    assert all(np.abs(results[f] - results[0]).max() < 1e-6 for f in results)
    assert Card.rows > 0 and times[3.0] < 0.6 * times[0] and times[1.0] < 0.8 * times[0], times
    assert times[0.25] < 1.15 * times[0], times


@pytest.mark.parametrize("ext", ["tif", "tiff", "fits", "jpg", "png", "dng"])
def test_save_formats_keep_colours(tmp_path, ext):
    img = np.full((80, 120, 3), 0.05, np.float32)
    img[20:60, 20:60], img[20:60, 60:100] = (0.6, 0.2, 0.1), (0.1, 0.3, 0.7)
    path = str(tmp_path / f"a.{ext}")
    io.write_image(path, img)
    back = io.read_image(path)
    assert back.shape == img.shape
    assert np.abs(back - img)[24:56, 24:56].max() < 0.02 and np.abs(back - img)[24:56, 64:96].max() < 0.02


def test_ai_denoise_keeps_stars(seq):
    from alignator import align, denoise
    p = Pipeline(Settings(lights=seq, output=""), log=lambda m: None)
    p.run()
    clean = frame(4, noise=0)
    roi = (slice(20, 400), slice(40, -40))
    before, after = p.result, denoise.apply(p.result, 1.0)[0]
    assert np.abs(after - clean)[roi].mean() < 0.6 * np.abs(before - clean)[roi].mean()
    a, b = align.detect_stars(before[:400]), align.detect_stars(after[:400])
    ok, j, d = align._nearest(a[:100], b, 1.0)
    assert ok.mean() >= 0.95 and np.median(d[ok]) < 0.05
    assert abs(np.median(b[j[ok], 2] / a[:100][ok, 2]) - 1) < 0.03
    assert abs(np.median(b[j[ok], 3]) - np.median(a[:100, 3])) < 0.2


def test_translation_is_complete():
    from alignator import i18n
    for line in i18n.TEXTS.strip("\n").split("\n"):
        sep = " => " if " => " in line else " = "
        de, en = line.split(sep, 1)
        assert de and en and de.count("{}") == en.count("{}"), line


def test_all_themes_are_readable():
    from alignator import themes
    for t in themes.THEMES.values():
        for a, b in ((t.text, t.side), (t.text, t.button), (t.text, t.selected), (t.muted, t.side),
                     (t.muted, t.back), (t.on_accent, t.accent)):
            assert themes.contrast(a, b) >= 4.5, (t.name, a, b)


def test_mask_falls_back_when_memory_is_short(monkeypatch):
    from alignator import sky
    from test_milkyway import night
    img = night()[0]
    img = np.repeat(np.repeat(img, 3, 0), 3, 1)[:, :2400]
    real, sizes = sky._tiles, []

    def tiles(t, *rest):
        sizes.append(max(t.shape))
        if max(t.shape) > 1600:
            raise MemoryError
        return real(t, *rest)
    monkeypatch.setattr(sky, "_tiles", tiles)
    mask = sky.fine_mask(img.astype(np.float32))
    assert mask.shape == img.shape[:2] and max(sizes) > 1600 and sizes[-1] <= 1600

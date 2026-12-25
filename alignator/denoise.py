"""KI-Entrauschen: kleines Faltungsnetz (selbst trainiert, siehe tools/ki_training.py).

Das Netz sieht das Bild in Einheiten des gemessenen Rauschens und schätzt je Pixel den Rauschanteil,
begrenzt auf +-3 Sigma. Sterne und Nebel, die deutlich über dem Rauschen liegen, bleiben dadurch
erhalten. Rechnet auf der Grafikkarte oder dem Prozessor mit demselben Ergebnis.
"""
import os
from threading import Lock, Thread

import cv2
import numpy as np

from .hardware import parallel

LIMIT, PAD = 3.0, 16
ONNX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "entrauschen.onnx")
WEIGHTS = ONNX[:-4] + "npz"
_net = None


def available():
    return os.path.exists(ONNX) and os.path.exists(WEIGHTS)


def weights():
    """Liste (w: 3x3xEinxAus, b: Aus)."""
    with np.load(WEIGHTS) as f:
        return [(f[f"w{i}"], f[f"b{i}"]) for i in range(len(f.files) // 2)]


def _tiles(img, size=64):
    h, w = img.shape[0] // size * size, img.shape[1] // size * size
    return img[:h, :w].reshape(h // size, size, w // size, size, 3).transpose(0, 2, 1, 3, 4)


def noise_level(img):
    """Rauschen je Kanal als Varianz = a + b * Helligkeit, gemessen an ruhigen Kacheln.

    Verglichen werden Pixel im Abstand 5: so zählt auch verwaschenes Rauschen voll mit.
    """
    t = _tiles(img[::1, ::1])
    t = t.reshape(-1, *t.shape[2:])
    if len(t) > 3000:
        t = t[np.linspace(0, len(t) - 1, 3000).astype(int)]
    level = np.median(t[:, ::3, ::3], axis=(1, 2))
    d = np.concatenate([(t[:, ::4, 5:] - t[:, ::4, :-5]).reshape(len(t), -1, 3),
                        (t[:, 5:, ::4] - t[:, :-5, ::4]).reshape(len(t), -1, 3)], axis=1)
    sigma = 1.4826 * np.median(np.abs(d), axis=1) / np.sqrt(2)
    out = np.zeros((3, 2))
    for c in range(3):
        order = np.argsort(level[:, c])
        pts = []
        for part in np.array_split(order, max(1, min(12, len(order) // 20))):
            # die ruhigsten Kacheln jeder Helligkeitsstufe zeigen das reine Rauschen
            pts.append((np.median(level[part, c]), np.percentile(sigma[part, c], 25) ** 2))
        x, v = np.array(pts).T
        b = 0.0
        if len(x) > 3 and np.ptp(x) > 1e-4:
            b = max(0.0, np.polyfit(x, v, 1, w=1 / np.maximum(v, 1e-12))[0])
        a = np.median(v - b * x)
        if a <= 0:
            a, b = float(np.median(v)), 0.0
        out[c] = max(a, 1e-12), b
    return out


def _background(img, size=32):
    """Grober Hintergrund: das Netz soll nur Abweichungen davon sehen."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(4, w // 4), max(4, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 5)
    small = cv2.resize(small, (max(3, w // size), max(3, h // size)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 1), (w, h), interpolation=cv2.INTER_LINEAR)


def _down(z):
    """(h, w, 3) -> (12, h/2, w/2) mit gedämpften Spitzen."""
    h, w = z.shape[:2]
    y = np.arcsinh(z * 0.5).reshape(h // 2, 2, w // 2, 2, 3).transpose(1, 3, 4, 0, 2)
    return np.ascontiguousarray(y.reshape(12, h // 2, w // 2), np.float32)


def _up(y):
    h, w = y.shape[1:]
    return LIMIT * np.tanh(y.reshape(2, 2, 3, h, w).transpose(3, 0, 4, 1, 2).reshape(2 * h, 2 * w, 3) / LIMIT)


def residual_cpu(z):
    """Geschätzter Rauschanteil einer Kachel mit geraden Maßen."""
    global _net
    if _net is None:
        _net = cv2.dnn.readNetFromONNX(np.fromfile(ONNX, np.uint8))
    _net.setInput(_down(z)[None])
    return _up(_net.forward()[0])


def apply(img, strength=1.0, gpu=None, progress=lambda f: None, tile=512, failed=lambda e: None, speed=1.0):
    """Entrauscht ein lineares Bild; Prozessor und Grafikkarte teilen sich die Kacheln.

    Liefert (Bild, Anteil der Karte). Fällt die Karte aus, macht der Prozessor alles fertig.
    """
    h, w = img.shape[:2]
    if min(h, w) < 128 or strength <= 0:
        return img, 0.0
    model = noise_level(img).astype(np.float32)
    bg = _background(img)
    sigma = np.empty_like(img)

    def prepare(a, b):
        sigma[a:b] = np.sqrt(model[:, 0] + model[:, 1] * np.maximum(cv2.blur(img[max(0, a - 2):b + 2], (3, 3))
                                                                   [a - max(0, a - 2):][:b - a], 0))

    parallel(prepare, h)
    z = cv2.copyMakeBorder((img - bg) / sigma, PAD, PAD + 2, PAD, PAD + 2, cv2.BORDER_REFLECT_101)
    out = np.empty_like(img)
    tiles = [(y, x) for y in range(0, h, tile) for x in range(0, w, tile)]
    total, by_gpu, lock = len(tiles), 0, Lock()

    def work(run, y, x):
        th, tw = min(tile, h - y), min(tile, w - x)
        eh, ew = th + 2 * PAD + th % 2, tw + 2 * PAD + tw % 2
        res = run(np.ascontiguousarray(z[y:y + eh, x:x + ew]))[PAD:PAD + th, PAD:PAD + tw]
        part = (slice(y, y + th), slice(x, x + tw))
        out[part] = img[part] - np.float32(strength) * sigma[part] * res

    def on_gpu():
        nonlocal by_gpu
        while True:
            with lock:  # die letzten Kacheln schafft der Prozessor allein schneller
                if len(tiles) * speed < 1:
                    return
                job = tiles.pop()
            try:
                work(gpu.denoise, *job)
                by_gpu += 1
            except Exception as e:
                with lock:
                    tiles.append(job)
                failed(e)
                return

    helper = Thread(target=on_gpu, daemon=True) if gpu and speed > 0 else None
    if helper:
        helper.start()
    try:
        while True:
            with lock:
                job = tiles.pop(0) if tiles else None
            if job is None:
                if helper and helper.is_alive():  # letzte Kachel der Karte abwarten
                    helper.join()
                    continue
                break
            work(residual_cpu, *job)
            progress(1 - len(tiles) / total)
    except BaseException:
        with lock:
            tiles.clear()
        if helper:
            helper.join()
        raise
    return np.clip(out, -0.024, 1, out=out), by_gpu / total  # Untergrenze wie in post.LOW

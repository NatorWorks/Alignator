"""KI, die Milchstraße von Dunst, Wolken, Airglow und Lichtglocken unterscheidet.

Das Netz sieht den verkleinerten Himmel ohne Sterne, die Dichte schwacher Sterne und die Himmelsmaske. Es
antwortet je Farbe mit dem Anteil des Lichts, der von Milchstraße und Nebeln kommt (0 bis 1). Angehoben wird
später nur gemessenes Licht, multipliziert mit diesem Anteil: Erfinden kann das Netz nichts.
"""
import os

import cv2
import numpy as np

MODEL = os.path.join(os.path.dirname(__file__), "models", "milchstrasse.onnx")
LONG = 352   # längste Seite, die das Netz sieht
FINE = 3     # Sterne werden in dreifacher Größe gezählt


def available():
    return os.path.exists(MODEL)


def _size(shape):
    k = LONG / max(shape[:2])
    return tuple(max(64, int(round(s * k / 16)) * 16) for s in (shape[1], shape[0]))


def features(img, mask):
    """(Eingabe 6×h×w, Himmel ohne Sterne h×w×3, mittlere Helligkeit) oder None bei zu wenig Himmel."""
    size = _size(img.shape)
    big = (size[0] * FINE, size[1] * FINE)
    way = cv2.INTER_AREA if img.shape[1] > big[0] else cv2.INTER_LINEAR
    fine = cv2.resize(img, big, interpolation=way).astype(np.float32)
    calm = cv2.medianBlur(fine, 5)
    points = np.clip(fine - calm, 0, None).mean(axis=2)
    calm = cv2.medianBlur(calm, 5)
    seen = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    clean = cv2.erode(seen, np.ones((3, 3), np.uint8), borderValue=1)
    sky = clean > 0.95
    if sky.sum() < 0.03 * sky.size:
        return None
    small = cv2.resize(calm, size, interpolation=cv2.INTER_AREA)
    level = max(float(np.median(small[sky].mean(axis=1))), 1e-6)
    density = cv2.resize(np.minimum(points, 0.5 * level), size, interpolation=cv2.INTER_AREA) * clean
    density = cv2.GaussianBlur(density, (0, 0), 1.5) / np.maximum(cv2.GaussianBlur(clean, (0, 0), 1.5), 0.1)
    density /= max(float(np.median(density[sky])), 1e-7)
    x = np.zeros((6, size[1], size[0]), np.float32)
    x[:3] = (np.log2(np.clip(small / level, 0, 15) + 0.1) * 0.7 * clean[:, :, None]).transpose(2, 0, 1)
    x[3] = np.log2(np.clip(density, 0, 15) + 0.1) * 0.7 * clean
    x[4] = clean * 2 - 1
    x[5] = np.linspace(-1, 1, size[1], dtype=np.float32)[:, None]
    return x, small, level


def share(img, mask):
    """(Anteil der Milchstraße je Farbe in kleiner Größe, Himmel ohne Sterne, Helligkeit) oder None."""
    from . import ai
    got = features(img, mask)
    if got is None or not available():
        return None
    x, small, level = got
    h, w = x.shape[1:]
    full = np.zeros((1, 6, LONG, LONG), np.float32)
    full[:, 4] = -1
    full[0, :, :h, :w] = x
    return ai._forward(MODEL, full)[:, :h, :w].transpose(1, 2, 0), small, level

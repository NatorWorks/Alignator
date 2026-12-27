"""KI-Himmelserkennung (U²-Net-small, MIT, xiongzhu666), läuft lokal über OpenCV.

Optional kann das große Modell (176 MB) geladen werden.
"""
import glob
import os
import re
import threading

import cv2
import numpy as np

SMALL = os.path.join(os.path.dirname(__file__), "models", "skyseg_small.onnx")
LARGE_URL = "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx"
LARGE_SHA256 = "ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39"
LARGE_INPUT = 320
_nets = {}


def large_path():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "alignator-modelle", "skyseg.onnx")


def _folder():
    return os.path.dirname(large_path())


def updated_path(version):
    return os.path.join(_folder(), f"ki-modell-{version}.onnx")


def model_version():
    """Nummer des neuesten kleinen Modells; 1 = im Programm enthalten."""
    found = [int(m[1]) for f in glob.glob(updated_path("*"))
             if (m := re.search(r"ki-modell-(\d+)\.onnx$", f))]
    return max(found + [1])


def small_path():
    v = model_version()
    return updated_path(v) if v > 1 else SMALL


def check_model(path, size=384):
    net = cv2.dnn.readNetFromONNX(np.fromfile(path, np.uint8))
    net.setInput(np.zeros((1, 3, size, size), np.float32))
    if np.squeeze(net.forward()).shape[-2:] != (size, size):
        raise ValueError("unerwartete Modellausgabe")


def large_installed():
    return os.path.exists(large_path())


def install_large(progress=lambda f: None, stopped=lambda: False):
    """Lädt das große Modell; eingesetzt wird es nur mit richtiger Prüfsumme und nach einem Probelauf."""
    from . import updates
    target = large_path()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    new = target + ".neu"
    try:
        updates.download({"url": LARGE_URL, "sha256": LARGE_SHA256}, new, progress, stopped)
        try:
            check_model(new, LARGE_INPUT)
        except Exception as e:
            raise ValueError("Das neue KI-Modell lässt sich nicht laden und wurde verworfen.") from e
        _nets.pop(target, None)
        os.replace(new, target)
    finally:
        if os.path.exists(new):
            os.remove(new)


def remove_large():
    _nets.pop(large_path(), None)
    if large_installed():
        os.remove(large_path())


def stretch(img):
    """Nachtaufnahme so aufhellen, dass sie einem normalen Foto ähnelt."""
    top = max(float(np.percentile(img, 99)), 1e-4)
    return (np.clip(img / top, 0, 1) ** 0.45 * 255).astype(np.uint8)


def _midtones(img, target, clip_black):
    """Automatische Streckung: der Median landet bei 'target'."""
    low = np.percentile(img, 0.5) if clip_black else 0.0
    a = np.clip((img - low) / max(float(np.percentile(img, 99.5) - low), 1e-5), 0, 1)
    median = float(np.clip(np.median(a), 1e-4, 0.999))
    return (a ** np.clip(np.log(target) / np.log(median), 0.15, 1.5)).astype(np.float32)


def sky_probability(img):
    """Wahrscheinlichkeit 'Himmel' je Pixel (0..1) oder None, wenn kein Modell da ist."""
    large = os.path.exists(large_path())
    path, size = (large_path(), LARGE_INPUT) if large else (small_path(), 384)
    if not os.path.exists(path):
        return None
    if path not in _nets:
        _nets[path] = cv2.dnn.readNetFromONNX(np.fromfile(path, np.uint8))
    net = _nets[path]
    h, w = img.shape[:2]
    small = cv2.medianBlur(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), 5)
    # Zwei Aufbereitungen mitteln: an Testbildern deutlich treffsicherer als eine
    variants = [_midtones(small, 0.75, False),
                _midtones(small, 0.5, True) * np.float32([0.8, 0.95, 1.2])]
    out = 0
    for v in variants:
        x = (np.clip(v, 0, 1) * 255).astype(np.uint8).astype(np.float32)
        x = (x - np.float32([123.675, 116.28, 103.53])) / np.float32([58.395, 57.12, 57.375])
        net.setInput(np.ascontiguousarray(x.transpose(2, 0, 1))[None])
        y = np.squeeze(net.forward())
        out = out + (y[0] if y.ndim == 3 else y).copy() / len(variants)
    if large:  # das große Modell wird laut Autor auf 0..1 gespreizt
        span = float(out.max() - out.min())
        if span > 0.2:
            out = (out - out.min()) / span
    return cv2.resize(np.clip(out, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


# ---------- Mehrere KIs zusammen ----------
# BiSeNet (CoinCheung, MIT), trainiert mit COCO-Stuff: erkennt sicher, wo Himmel ist, aber mit weichem Rand
BROAD = os.path.join(os.path.dirname(__file__), "models", "himmel_breit.onnx")
# eigenes Netz (tools/masken_training.py): lernt aus Bild und beiden Urteilen die genaue Kante
FINE = os.path.join(os.path.dirname(__file__), "models", "vordergrund.onnx")
LENS = os.path.join(os.path.dirname(__file__), "models", "lupe.onnx")  # bessert feine Stellen aus
TILE = 512
_lock = threading.Lock()  # ein Netz darf nur von einem Faden gleichzeitig benutzt werden


def team_available():
    return os.path.exists(BROAD) and os.path.exists(FINE) and os.path.exists(LENS) and os.path.exists(small_path())


def _forward(path, x):
    with _lock:
        if path not in _nets:
            _nets[path] = cv2.dnn.readNetFromONNX(np.fromfile(path, np.uint8))
        _nets[path].setInput(np.ascontiguousarray(x, np.float32))
        return np.squeeze(_nets[path].forward()).copy()


def free():
    """Gibt den Speicher aller Netze frei; beim nächsten Bedarf werden sie neu geladen."""
    with _lock:
        _nets.clear()


def broad_probability(img):
    """Zweite, unabhängig trainierte Himmelserkennung."""
    h, w = img.shape[:2]
    small = cv2.medianBlur(cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA), 3)
    out = 0
    for v in (_midtones(small, 0.45, False), _midtones(small, 0.3, True)):
        x = (np.clip(v, 0, 1) - np.float32([0.46962251, 0.4464104, 0.40718787])) \
            / np.float32([0.27469736, 0.27012361, 0.28515933])
        out = out + _forward(BROAD, x.transpose(2, 0, 1)[None]) / 2
    # das Netz verteilt unsichere Fälle auf viele Klassen: auf die volle Spanne bringen
    out = np.clip(out / max(0.6, float(np.percentile(out, 98))), 0, 1)
    return cv2.resize(out.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def tone(img):
    """Aufhellung, mit der das eigene Netz trainiert wurde."""
    a = np.divide(img, max(float(np.percentile(img[::3, ::3], 99.5)), 1e-5), dtype=np.float32)
    np.clip(a, 0, 1, out=a)  # an Ort und Stelle: das Bild kann mehrere hundert MB groß sein
    m = float(np.clip(np.median(a[::3, ::3]), 1e-4, 0.999))
    return np.power(a, np.float32(np.clip(np.log(0.4) / np.log(m), 0.15, 1.5)), out=a)


def foreground_net(t, a, b, off, net=None):
    """Eine Kachel 512x512: aufgehelltes Bild, zwei Urteile, Abstand zur Himmelsfarbe -> Himmel 0..1."""
    z = np.dstack([np.dstack([t, a, b]) * 2 - 1, np.clip(off, -1, 1) * 2]).astype(np.float32)
    return _forward(net or FINE, z.transpose(2, 0, 1)[None])

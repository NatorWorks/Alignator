"""Lernt aus den Masken, die der Benutzer selbst korrigiert hat.

Eine kleine Anpassungsschicht (logistische Regression) verschiebt die Einschätzung der KI. Sie startet
bei null, ändert also zunächst nichts, und wird nur übernommen, wenn sie an den gesammelten Beispielen
wirklich besser trifft. Gespeichert werden Messwerte einzelner Pixel, keine Bilder.
"""
import os

import cv2
import numpy as np

from . import config

IMAGES, PIXELS, FEATURES = 40, 1500, 9
_cache = {}


def _path():
    return os.path.join(config.folder(), "gelernt.npz")


def _logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def features(tone, broad, sharp, p):
    """Je Pixel: Urteile der KIs, Helligkeit, Farbe, Höhe im Bild, Unruhe."""
    h, w = p.shape
    lum = tone.mean(axis=2)
    rough = cv2.blur(np.abs(lum - cv2.blur(lum, (9, 9))), (9, 9))
    y = np.repeat(np.linspace(-1, 1, h, dtype=np.float32)[:, None], w, axis=1)
    return np.stack([np.ones((h, w), np.float32), _logit(broad) / 2, _logit(sharp) / 2, _logit(p) / 2,
                     2 * lum - 1, 3 * (tone[:, :, 0] - lum), 3 * (tone[:, :, 2] - lum), y, 10 * rough],
                    axis=-1).astype(np.float32)


def _load():
    path = _path()
    stamp = os.path.getmtime(path) if os.path.exists(path) else None
    if _cache.get("stamp", 0) != stamp:
        _cache.clear()
        _cache["stamp"] = stamp
        if stamp is not None:
            try:
                with np.load(path) as f:
                    if f["x"].shape[1:] == (PIXELS, FEATURES) and f["w"].shape == (FEATURES,):
                        _cache.update(x=f["x"], t=f["t"], w=f["w"])
            except (OSError, ValueError, KeyError):
                pass
    return _cache


def count():
    return len(_load().get("x", ()))


def active():
    return bool(np.any(_load().get("w", 0)))


def adjust(tone, broad, sharp, p):
    w = _load().get("w")
    if w is None or not np.any(w):
        return p
    z = _logit(p) + np.clip(features(tone, broad, sharp, p) @ w, -4, 4)
    return (1 / (1 + np.exp(-z))).astype(np.float32)


def _error(w, x, t):
    """Anteil falscher Pixel je Bild."""
    z = 2 * x[..., 3] + np.clip(x @ w, -4, 4)
    return ((z > 0) != (t > 0.5)).mean(axis=1)


def _fit(x, t):
    a, y, base = x.reshape(-1, FEATURES).astype(np.float64), t.ravel().astype(np.float64), 2 * x[..., 3].ravel()
    w, ridge = np.zeros(FEATURES), 0.02 * len(a) * np.eye(FEATURES)
    for _ in range(12):  # Newton-Schritte
        p = 1 / (1 + np.exp(-np.clip(base + a @ w, -30, 30)))
        grad = a.T @ (p - y) + ridge @ w
        step = np.linalg.solve((a * (p * (1 - p) + 1e-4)[:, None]).T @ a + ridge, grad)
        w = w - step
        if np.abs(step).max() < 1e-4:
            break
    return np.clip(w, -6, 6)


def learn(tone, broad, sharp, p, truth):
    """Nimmt eine korrigierte Maske auf. Liefert True, wenn die Anpassung jetzt etwas verbessert."""
    f = features(tone, broad, sharp, p).reshape(-1, FEATURES)
    t = truth.ravel()
    wrong = np.nonzero((p.ravel() > 0.5) != (t > 0.5))[0]
    r = np.random.default_rng(len(t))
    # die Hälfte aus den korrigierten Stellen, der Rest aus dem ganzen Bild: Gutes soll gut bleiben
    pick = r.integers(0, len(t), PIXELS)
    if len(wrong):
        pick[:PIXELS // 2] = wrong[r.integers(0, len(wrong), PIXELS // 2)]
    old = _load()
    x = np.concatenate([old["x"], f[pick][None]] if "x" in old else [f[pick][None]])[-IMAGES:]
    y = np.concatenate([old["t"], t[pick][None]] if "t" in old else [t[pick][None]])[-IMAGES:]
    w, none = _fit(x, y), np.zeros(FEATURES)
    if len(x) >= 3:  # an ausgelassenen Bildern prüfen, ob das Gelernte übertragbar ist
        parts = np.arange(len(x)) % min(len(x), 5)
        tested = np.concatenate([_error(_fit(x[parts != k], y[parts != k]), x[parts == k], y[parts == k])
                                 for k in range(parts.max() + 1)])
        better = tested.mean() < 0.97 * _error(none, x, y).mean()
    else:
        better = _error(w, x, y).mean() < 0.8 * _error(none, x, y).mean()
        w = 0.5 * w  # wenige Beispiele: vorsichtig
    w = w if better else none
    try:
        os.makedirs(config.folder(), exist_ok=True)
        np.savez(_path() + ".neu.npz", x=x.astype(np.float32), t=y.astype(np.float32), w=w)
        os.replace(_path() + ".neu.npz", _path())
    except OSError:
        return False
    _cache.clear()
    return bool(better)


def forget():
    _cache.clear()
    if os.path.exists(_path()):
        os.remove(_path())

"""Darks, Flats und Hotpixel. Bei RAW wird VOR dem Demosaicing auf dem Sensormosaik gerechnet."""
import threading

import cv2
import numpy as np

from . import develop
from . import imageio as io


def _raw_mosaic(path):
    with io.open_raw(path) as raw:
        if raw.raw_image_visible.ndim != 2:
            raise ValueError("Darks und Flats sind bei diesem RAW-Format nicht möglich.")
        black = np.array(raw.black_level_per_channel, np.float32)
        colors = raw.raw_colors_visible
        return raw.raw_image_visible.astype(np.float32) - black[colors], colors.copy()


def _black_mosaic(raw, black):
    """Schwarzwert je Pixel; bei gleichem Wert für alle Farben genügt eine Zahl."""
    return float(black[0]) if np.all(black == black[0]) else black[raw.raw_colors_visible]


class Calibrator:
    def __init__(self, darks=(), flats=(), homogenize=False, hot_pixels=False, flip=None,
                 check=lambda: None, white_balance=None, model=""):
        self.flip = flip
        # Für alle Aufnahmen derselben Kamera gleich, auch wenn sie ihn je Bild geändert hat
        self._wb, self._model = white_balance, model
        self.hot = hot_pixels
        self.darks, self.flats = list(darks), list(flats)
        self.homogenize = homogenize
        self.check = check
        self._cache = {}
        self.exposures = {}  # Datei -> (Belichtungszeit, ISO), beim Laden nebenbei gemerkt
        self._fast = None
        self._lock = threading.Lock()  # Masterbilder nur einmal rechnen

    def _master(self, paths, kind):
        """Mittelwert der Kalibrierbilder, getrennt für Mosaik ('raw') und RGB ('rgb')."""
        total, n = None, 0
        for p in paths:
            self.check()
            a = _raw_mosaic(p)[0] if kind == "raw" else io.read_image(p, self.flip)
            if total is None:
                total = a.astype(np.float64)
            elif total.shape != a.shape:
                raise ValueError("Kalibrierbilder haben unterschiedliche Größen: " + p)
            else:
                total += a
            n += 1
        return (total / n).astype(np.float32)

    def _get(self, what, kind, shape):
        paths = self.darks if what == "dark" else self.flats
        paths = [p for p in paths if io.is_raw(p) == (kind == "raw")]
        if not paths:
            if (self.darks if what == "dark" else self.flats):
                raise ValueError("Dark-/Flat-Bilder müssen dasselbe Format (RAW bzw. "
                                 "TIFF/JPEG) wie die Sternaufnahmen haben.")
            return None
        key = (what, kind)
        with self._lock:
            if key not in self._cache:
                m = self._master(paths, kind)
                if what == "flat":
                    m = self._normalize_flat(m, kind, paths[0])
                self._cache[key] = m
            m = self._cache[key]
        if m.shape != shape:
            raise ValueError("Dark-/Flat-Bilder passen nicht zur Größe der Aufnahmen.")
        return m

    def _normalize_flat(self, m, kind, example):
        if kind == "raw":
            colors = _raw_mosaic(example)[1]
            planes = [colors == c for c in np.unique(colors)]
            for sel in planes:
                m[sel] /= max(float(np.percentile(m[sel], 99)), 1e-6)
        else:
            m /= np.maximum(np.percentile(m.reshape(-1, 3), 99, axis=0), 1e-6).astype(np.float32)
        if self.homogenize:
            step = 2 if kind == "raw" else 1
            for y in range(step):
                for x in range(step):
                    p = m[y::step, x::step]
                    h, w = p.shape[:2]
                    small = cv2.resize(p, (64, 64), interpolation=cv2.INTER_AREA)
                    small = (small + small[::-1] + small[:, ::-1] + small[::-1, ::-1]) / 4
                    small = cv2.GaussianBlur(small, (0, 0), 3)
                    m[y::step, x::step] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(m, 0.05, 4.0)

    def _white_balance(self, raw):
        same = not self._model or getattr(raw, "model", "") == self._model
        return self._wb if same else None

    def _own_development(self, raw, path):
        """Einmal je Durchlauf prüfen, ob die schnelle Entwicklung zur Kamera passt."""
        with self._lock:
            if self._fast is None:
                with io.open_raw(path) as other:  # postprocess verändert das geöffnete Bild
                    half = io.develop_raw(other, 0, True)
                self._fast = develop.usable(raw, half)
        return self._fast

    def load(self, path):
        """Lädt eine Sternaufnahme kalibriert als lineares RGB."""
        if io.is_raw(path):
            with io.open_raw(path) as raw:
                self.exposures[path] = raw.other.shutter_speed or None, raw.other.iso_speed or None
                view = raw.raw_image_visible
                if self._own_development(raw, path):
                    dark = self._get("dark", "raw", view.shape)
                    flat = self._get("flat", "raw", view.shape)
                    img = develop.Plan(raw, self._white_balance(raw)).develop(view, dark, flat, self.hot)
                    return develop.flip(img, raw.sizes.flip if self.flip is None else self.flip)
                if view.ndim == 2 and (self.darks or self.flats or self.hot):
                    black = np.array(raw.black_level_per_channel, np.float32)
                    b = _black_mosaic(raw, black)
                    data = view.astype(np.float32) - b
                    dark = self._get("dark", "raw", data.shape)
                    if dark is not None:
                        data -= dark
                    if self.hot:  # X-Trans wiederholt sein Farbmuster erst nach 6 Pixeln
                        bayer = raw.raw_pattern is not None and np.shape(raw.raw_pattern) == (2, 2)
                        data = remove_hot(data, 2) if bayer else remove_hot(data, 1, 6)
                    flat = self._get("flat", "raw", data.shape)
                    if flat is not None:
                        data /= flat
                    view[:] = np.clip(data + b, 0, np.iinfo(view.dtype).max).astype(view.dtype)
                elif view.ndim != 2 and (self.darks or self.flats):
                    raise ValueError("Darks und Flats sind bei diesem RAW-Format nicht möglich.")
                return io.develop_raw(raw, self.flip, white_balance=self._white_balance(raw))
        img = io.read_image(path)
        dark = self._get("dark", "rgb", img.shape)
        if dark is not None:
            img = img - dark
        if self.hot:
            img = remove_hot(img, 1)
        flat = self._get("flat", "rgb", img.shape)
        if flat is not None:
            img = img / flat
        return np.clip(img, 0, 1).astype(np.float32)


def remove_hot(data, step, source=None):
    """Ersetzt einzelne Ausreißerpixel durch den Median der gleichfarbigen Nachbarn.

    step: Abstand der Pixel, mit denen verglichen wird; source: Abstand der Ersatzpixel.
    Sterne bleiben erhalten, weil sie auch ihre Nachbarpixel aufhellen.
    """
    out = data.copy()
    ring = np.zeros((2 * step + 1, 2 * step + 1), np.uint8)
    ring[::step, ::step] = 1
    ring[step, step] = 0
    shifts = (np.argwhere(ring) - step) // step * (source or step)
    for c in range(1 if data.ndim == 2 else data.shape[2]):
        d = data if data.ndim == 2 else np.ascontiguousarray(data[:, :, c])
        hi = cv2.dilate(d, ring)
        sample = d[::7, ::7]
        med = float(np.median(sample))
        sigma = 1.4826 * float(np.median(np.abs(sample - med))) + 1e-6
        ys, xs = np.nonzero((d - hi > 8 * sigma) & (d - med > 3 * np.maximum(hi - med, sigma)))
        if len(ys):
            h, w = d.shape
            vals = np.stack([d[_mirror(ys + dy, h), _mirror(xs + dx, w)] for dy, dx in shifts])
            target = out if data.ndim == 2 else out[:, :, c]
            target[ys, xs] = np.median(vals, axis=0)
    return out


def _mirror(i, n):
    i = np.abs(i)
    return np.where(i >= n, 2 * n - 2 - i, i)

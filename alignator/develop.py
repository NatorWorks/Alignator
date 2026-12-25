"""Schnelle, lineare RAW-Entwicklung für Bayer-Sensoren.

Alles andere (Fuji X-Trans, Foveon, sRAW …) übernimmt LibRaw. Vor der Benutzung vergleicht
'usable' einmal Farben und Helligkeit mit LibRaw, damit exotische Kameras nicht falsch aussehen.
"""
import cv2
import numpy as np

from . import kernel
from .hardware import parallel

PAD = 4
XYZ_RGB = np.array([[0.412453, 0.357580, 0.180423],
                    [0.212671, 0.715160, 0.072169],
                    [0.019334, 0.119193, 0.950227]])


class Plan:
    """Aus den Metadaten abgeleitete Umrechnung Sensorwerte -> lineares sRGB."""

    def __init__(self, raw, white_balance=None):
        pattern = raw.raw_pattern
        if kernel.LIB is None or pattern is None or np.shape(pattern) != (2, 2) \
                or bytes(raw.color_desc) != b"RGBG":
            raise ValueError("kein Bayer-Sensor")
        # Lage der Farben im sichtbaren Ausschnitt (kann gegen den Rohdatenrand versetzt sein)
        colours = np.asarray(raw.raw_colors_visible[:2, :2]).astype(int)
        if sorted(colours.ravel().tolist()) not in ([0, 1, 1, 2], [0, 1, 2, 3]):
            raise ValueError("unbekanntes Farbmuster")
        cam = np.asarray(raw.rgb_xyz_matrix, float)[:3]
        if not np.abs(cam).sum() > 0.1:
            raise ValueError("keine Farbmatrix")
        cam_rgb = cam @ XYZ_RGB
        cam_rgb /= cam_rgb.sum(axis=1, keepdims=True)
        wb = np.array(raw.camera_whitebalance if white_balance is None else white_balance, float)
        if wb[3] <= 0:
            wb[3] = wb[1]
        if not (wb > 0).all():
            raise ValueError("kein Weißabgleich")
        black = np.asarray(raw.black_level_per_channel, float)
        self.black = black[colours].astype(np.float32).ravel()
        self.range = float(raw.white_level) - float(black.max())
        if self.range <= 0:
            raise ValueError("kein Weißpunkt")
        self.mul = (wb[colours] / wb.min() / self.range).astype(np.float32).ravel()
        self.matrix = np.linalg.inv(cam_rgb).astype(np.float32).ravel()
        ry, rx = np.argwhere(colours == 0)[0]
        self.red = int(ry), int(rx)

    def mosaic(self, raw_image, dark=None, flat=None, hot=False):
        """Kalibriertes Mosaik, 1.0 = Sättigung; mit PAD gespiegelten Randpixeln."""
        m = raw_image if raw_image.flags["ALIGNED"] and raw_image.strides[1] == 2 \
            else np.ascontiguousarray(raw_image)
        h, w = m.shape
        med = sigma = 0.0
        if hot:
            sample = m[::7, ::7].astype(np.float32) - self.black.reshape(2, 2)[
                np.ix_(np.arange(0, h, 7) % 2, np.arange(0, w, 7) % 2)]
            if dark is not None:
                sample -= dark[::7, ::7]
            med = float(np.median(sample))
            sigma = 1.4826 * float(np.median(np.abs(sample - med))) + 1e-6
        out = np.empty((h, w), np.float32)
        lib, stride = kernel.LIB, m.strides[0] // 2

        def work(y0, y1):
            lib.st_prepare(m.ctypes.data, stride, None if dark is None else dark.ctypes.data,
                           None if flat is None else flat.ctypes.data, h, w, y0, y1,
                           self.black.ctypes.data, self.mul.ctypes.data, int(hot), med, sigma, 1.0,
                           out.ctypes.data)

        parallel(work, h)
        return cv2.copyMakeBorder(out, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT_101)

    def develop(self, raw_image, dark=None, flat=None, hot=False):
        m = self.mosaic(raw_image, dark, flat, hot)
        s = m.shape[1]
        h, w = m.shape[0] - 2 * PAD, s - 2 * PAD
        ry, rx = self.red
        g = np.empty_like(m)
        # Rauschhöhe: in ruhigen Flächen werden beide Richtungen gemittelt statt ausgewählt
        d = m[PAD:-PAD:6, PAD:-PAD - 2:6] - m[PAD:-PAD:6, PAD + 2:-PAD:6]
        eps = 12.0 * float(np.median(np.abs(d))) + 1e-5
        lib = kernel.LIB
        parallel(lambda a, b: lib.st_green(m.ctypes.data, g.ctypes.data, s, w, a, b,
                                           (ry + rx + 1) & 1, eps), h)
        p = PAD
        g[p:-p, p - 1], g[p:-p, -p] = g[p:-p, p + 1], g[p:-p, -p - 2]
        g[p - 1], g[-p] = g[p + 1], g[-p - 2]
        out = np.empty((h, w, 3), np.float32)
        parallel(lambda a, b: lib.st_colour(m.ctypes.data, g.ctypes.data, s, w, a, b, ry, rx,
                                            self.matrix.ctypes.data, out.ctypes.data), h)
        return out


def flip(img, code):
    """Kameradrehung wie LibRaw (3 = 180°, 5 = 90° links, 6 = 90° rechts)."""
    k = {3: 2, 5: 1, 6: 3}.get(code, 0)
    return np.ascontiguousarray(np.rot90(img, k)) if k else img


def usable(raw, reference):
    """Vergleicht mit dem LibRaw-Ergebnis 'reference' (halbe Auflösung, ungedreht)."""
    try:
        own = Plan(raw).develop(raw.raw_image_visible)
    except (ValueError, np.linalg.LinAlgError):
        return False
    h, w = min(own.shape[0] // 2, reference.shape[0]), min(own.shape[1] // 2, reference.shape[1])
    if h < 32 or w < 32 or abs(own.shape[1] // 2 - reference.shape[1]) > 4:
        return False
    if not reference.any():  # LibRaw lieferte nichts Brauchbares
        return bool(own.max() > 0)
    grid = (32, 24)
    a = cv2.resize(np.clip(own[:2 * h, :2 * w], 0, 1), grid, interpolation=cv2.INTER_AREA)
    b = cv2.resize(reference[:h, :w], grid, interpolation=cv2.INTER_AREA)
    limit = np.maximum(0.03 * b.max(axis=2, keepdims=True), 0.004)
    return bool((np.abs(a - b) < limit).mean() > 0.9)

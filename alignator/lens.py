"""Objektivkorrektur (Verzeichnung und Vignettierung) mit der Lensfun-Datenbank."""
import re

import cv2
import numpy as np

from . import imageio as io

try:
    import lensfunpy
except ImportError:  # auf 32-Bit-Systemen nicht verfügbar
    lensfunpy = None

_db = None


def available():
    return lensfunpy is not None


def database():
    global _db
    if _db is None:
        _db = lensfunpy.Database()
    return _db


def find_camera(info):
    if not info.get("model"):
        return None
    cams = database().find_cameras(info.get("make") or None, info["model"], loose_search=True)

    def plain(text):
        return re.sub("[^a-z0-9]", "", text.lower())

    # die Suche liefert auch nur ähnliche Kameras: Name muss wirklich passen
    want = plain(info["model"])
    for c in cams:
        have = plain(c.model)
        if have == want or have.endswith(want) or want.endswith(have):
            return c
    return None


def _covers(lens, focal):
    return not focal or lens.min_focal - 0.6 <= focal <= max(lens.max_focal, lens.min_focal) + 0.6


def _same_range(lens, low, high):
    return abs(lens.min_focal - low) < 0.6 and abs(max(lens.max_focal, lens.min_focal) - high) < 0.6


def candidates(info):
    """Alle Objektive der Datenbank, die an die Kamera passen und die Brennweite abdecken."""
    cam = find_camera(info)
    if cam is None:
        return []
    f = info.get("focal")
    lenses = database().find_lenses(cam, None, None, loose_search=True)
    fit = [x for x in lenses if _covers(x, f) and x.calib_distortion]
    return sorted({x.model: x for x in fit}.values(), key=lambda x: x.model)


def find_lens(info, name=""):
    """(Kamera, Objektiv): 'name' aus der Auswahl, sonst nach EXIF. Objektiv None = unbekannt."""
    cam = find_camera(info)
    if cam is None:
        return None, None
    if name:
        return cam, next((x for x in candidates(info) if x.model == name), None)
    if info.get("lens"):
        m = re.search(r"(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?\s*mm", info["lens"], re.I)
        for x in database().find_lenses(cam, None, info["lens"], loose_search=True):
            if not _covers(x, info.get("focal")) or not x.calib_distortion:
                continue
            # Brennweitenangabe im Namen muss übereinstimmen, sonst ist es ein anderes Objektiv
            if not m or _same_range(x, float(m[1]), float(m[2] or m[1])):
                return cam, x
    fit = candidates(info)
    if info.get("range"):  # ältere Kameras nennen nur Brennweite und Lichtstärke
        low, high, fast = info["range"][:3]
        fit = [x for x in fit if _same_range(x, low, high)
               and (not fast or abs((x.min_aperture or fast) - fast) < 0.15)]
    return cam, fit[0] if len(fit) == 1 else None


class Correction:
    """Abbildung zwischen korrigiertem und aufgenommenem Bild."""

    def __init__(self, info, size, name="", vignetting=True):
        cam, lens = find_lens(info, name)
        if cam is None:
            raise ValueError(f"Kamera „{info.get('model') or 'unbekannt'}“ ist nicht in der "
                             "Lensfun-Datenbank.")
        if lens is None:
            raise ValueError("Das Objektiv steht nicht in den Bilddaten. Bitte in den erweiterten "
                             "Einstellungen von Hand auswählen.")
        if not info.get("focal"):
            raise ValueError("Die Brennweite fehlt in den Bilddaten.")
        self.name, self.size = lens.model, size
        if not name and not info.get("lens"):
            self.name += " (nach Brennweite und Lichtstärke vermutet, bitte prüfen)"
        w, h = size
        flags = lensfunpy.ModifyFlags
        mode = flags.DISTORTION | flags.SCALE
        aperture = info.get("aperture") or max(lens.min_aperture, 1.0)

        def modifier(reverse, flag):
            m = lensfunpy.Modifier(lens, cam.crop_factor, w, h)
            m.initialize(info["focal"], aperture, 1000.0, 1.0, pixel_format=np.float32,
                         flags=flag, reverse=reverse)
            return m

        self._forward = modifier(False, mode).apply_geometry_distortion(0, 0, w, h)
        self._inverse = modifier(True, mode).apply_geometry_distortion(0, 0, w, h)
        if self._forward is None or self._inverse is None:
            raise ValueError(f"Für „{lens.model}“ gibt es keine Verzeichnungsdaten.")
        self.gain = None
        if vignetting:
            ones = np.ones((h, w, 3), np.float32)
            if modifier(False, flags.VIGNETTING).apply_color_modification(ones):
                self.gain = np.clip(ones[:, :, 1], 0.2, 8.0)

    def _sample(self, table, pts):
        w, h = self.size
        inside = np.c_[np.clip(pts[:, 0], 0, w - 1), np.clip(pts[:, 1], 0, h - 1)]
        m = inside.astype(np.float32)
        out = np.empty((len(pts), 2))
        for start in range(0, len(pts), 30000):  # remap erlaubt höchstens 32767 Zeilen
            p = m[start:start + 30000]
            out[start:start + 30000] = cv2.remap(table, p[:, :1], p[:, 1:], cv2.INTER_LINEAR)[:, 0]
        return out + (pts - inside)  # außerhalb des Bildes geradlinig fortsetzen

    def forward(self, pts):
        """Korrigierte Koordinaten -> Koordinaten in der Aufnahme."""
        return self._sample(self._forward, pts)

    def inverse(self, pts):
        """Aufnahme -> korrigiert."""
        return self._sample(self._inverse, pts)

    def brighten(self, img):
        if self.gain is not None:
            for c in range(3):
                img[:, :, c] *= self.gain
        return img


def for_image(path, size, name="", vignetting=True):
    if not available():
        raise ValueError("Lensfun ist auf diesem System nicht verfügbar.")
    return Correction(io.shot_info(path), size, name, vignetting)

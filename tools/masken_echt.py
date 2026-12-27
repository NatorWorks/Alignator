"""Übungsmaterial aus echten 360°-HDR-Aufnahmen (Poly Haven und ambientCG, beide CC0).

python3 tools/masken_echt.py panoramen/ ziel/ von bis [test]
Am Tag ist der Himmel um ein Vielfaches heller als Zweige, Blätter und Leitungen davor. Weil HDR-Aufnahmen
die Helligkeit unverfälscht enthalten, lässt sich daraus je Pixel der genaue Himmelsanteil berechnen. Mit
diesem Umriss wird dieselbe Landschaft dann vor einen Nachthimmel gesetzt und dunkel beleuchtet.
Panoramen: log2-Helligkeit als JPEG, Wert = (log2(I) + 8) / 16. "test" nimmt nur die zurückgelegten.
"""
import glob
import hashlib
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from masken_szenen import colour, fractal, optics, weather  # noqa: E402

from alignator import ai  # noqa: E402

H, W = 512, 768
ELEVATION = [None]
SURE = [None]  # Stellen, deren Beschriftung sicher ist
DOUBT = 0.06  # so viel des Bildes darf zweifelhaft beschriftet sein


def held_out(path):
    """Jedes zwölfte Panorama wird nie zum Üben benutzt, sondern nur zum Messen."""
    return int(hashlib.md5(os.path.basename(path).encode()).hexdigest(), 16) % 12 == 0


def load(path):
    return np.exp2(cv2.imread(path)[:, :, ::-1].astype(np.float32) * (16 / 255) - 8)


def view(pano, yaw, pitch, fov, h=H, w=W):
    f = w / 2 / np.tan(np.radians(fov / 2))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.stack([x - w / 2, h / 2 - y, np.full((h, w), f, np.float32)], -1)
    c, s = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    up, ahead = d[..., 1] * c + d[..., 2] * s, d[..., 2] * c - d[..., 1] * s
    lon, lat = np.arctan2(d[..., 0], ahead) + np.radians(yaw), np.arctan2(up, np.hypot(d[..., 0], ahead))
    H0, W0 = pano.shape[:2]
    ELEVATION[:] = [np.degrees(lat)]  # Blickhöhe je Pixel, für separate()
    mx = ((lon / (2 * np.pi)) % 1 * W0).astype(np.float32)
    return cv2.remap(pano, mx, ((0.5 - lat / np.pi) * H0).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _spread(value, known, sigmas):
    """Setzt value über unbekannte Stellen glatt fort, nahe Stellen zuerst."""
    out, done = np.zeros_like(value), np.zeros(known.shape, np.float32)
    for s in sigmas:
        k = max(1, int(s // 5))
        size = (value.shape[1] // k, value.shape[0] // k)
        w = cv2.resize(cv2.GaussianBlur(cv2.resize(known, size, interpolation=cv2.INTER_AREA), (0, 0), s / k), known.shape[::-1])
        v = cv2.resize(cv2.GaussianBlur(cv2.resize(value * known[..., None], size, interpolation=cv2.INTER_AREA), (0, 0), s / k), known.shape[::-1])
        take = (1 - done) * np.clip(w / 0.08, 0, 1)
        out += take[..., None] * v / np.maximum(w, 1e-6)[..., None]
        done += take
    return out / np.maximum(done, 1e-6)[..., None], done


def teacher(img):
    """Erste Einschätzung durch die beiden fremden KIs, je eine Runde. Die feinen Kanten misst separate() selbst."""
    x = cv2.medianBlur(cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA), 3)
    x = (np.clip(ai._midtones(x, 0.5, True) * np.float32([0.9, 0.97, 1.1]), 0, 1) - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    sharp = ai._forward(ai.small_path(), x.transpose(2, 0, 1)[None])
    sharp = sharp[0] if sharp.ndim == 3 else sharp
    x = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    x = (np.clip(ai._midtones(x, 0.4, True), 0, 1) - np.float32([0.46962251, 0.4464104, 0.40718787])) / np.float32([0.27469736, 0.27012361, 0.28515933])
    broad = ai._forward(ai.BROAD, x.transpose(2, 0, 1)[None])
    broad = np.clip(broad / max(0.6, float(np.percentile(broad, 98))), 0, 1)
    p = sum(cv2.resize(v.astype(np.float32), img.shape[1::-1], interpolation=cv2.INTER_LINEAR) for v in (sharp, broad)) / 2
    return np.clip((p - 0.5) * 1.6 + 0.5, 0, 1)


def separate(img, height=None):
    """(Himmelsanteil 0..1, Himmelsfarbe, Bodenfarbe) eines hellen Tagbilds oder None, wenn es nicht eindeutig ist."""
    p = teacher(img / max(float(np.percentile(img, 99)), 1e-6))
    share = float((p > 0.5).mean())
    if not 0.12 < share < 0.93:
        return None
    kernel = np.ones((5, 5), np.uint8)
    air = cv2.erode((p > 0.9).astype(np.uint8), kernel).astype(np.float32)
    soil = cv2.erode((p < 0.1).astype(np.uint8), kernel).astype(np.float32)
    dark = img.max(axis=2)
    S, _ = _spread(img, air, (4, 12, 40, 120))
    # Zweige, die in 'sicherem' Himmel übersehen wurden, dürfen die Himmelsfarbe nicht verfälschen
    air = air * (dark > 0.6 * S.max(axis=2))
    S, near = _spread(img, air, (4, 12, 40, 120))
    # Zum Horizont hin wird der Himmel heller oder dunkler. Schritt für Schritt in die Lücken der Bäume folgen,
    # sonst gälte der Himmel tief im Geäst wegen seiner anderen Helligkeit als Boden
    if height is not None:
        for _ in range(2):
            off = np.abs(np.log2(np.maximum(img, 1e-6) / np.maximum(S, 1e-6))).max(axis=2)
            peak = dark > 0.8 * cv2.dilate(dark, np.ones((5, 5), np.uint8))  # die hellsten Stellen jeder Lücke
            found = (off < 0.55) & peak & (height > 1.5)
            n, labels, stats, _ = cv2.connectedComponentsWithStats((found & (p < 0.5)).astype(np.uint8))
            large = stats[:, cv2.CC_STAT_AREA] > 1500
            large[0] = False
            air = np.maximum(air, (found & ~large[labels]).astype(np.float32))
            S, near = _spread(img, air, (4, 12, 40, 120))
    soil = soil * (dark < 0.45 * S.max(axis=2))
    if soil.sum() < 500 or air.sum() < 500:
        return None
    G, _ = _spread(img, soil, (3, 9, 30, 90))
    d = S - G
    a = np.clip(((img - G) * d).sum(axis=2) / np.maximum((d * d).sum(axis=2), 1e-9), 0, 1)
    clear = np.clip(np.log2(np.maximum(S.mean(axis=2), 1e-6) / np.maximum(G.mean(axis=2), 1e-6)) - 1.2, 0, 1)
    # nur wo Himmel und Boden sich klar unterscheiden, zählt die Messung, sonst das Urteil der KIs
    reach = cv2.dilate((p > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=20)
    lit = a > 0.35
    tint = np.abs(np.log2(np.maximum(img, 1e-6) / np.maximum(S, 1e-6))).max(axis=2)
    inside = (p < 0.5) & (~(reach > 0) | (lit & (tint > 1.0)))  # helle Hauswand, Straße, Wasser: kein Himmel
    n, labels, stats, _ = cv2.connectedComponentsWithStats(((p < 0.5) & lit).astype(np.uint8))
    big = (stats[:, cv2.CC_STAT_AREA] > 900)
    big[0] = False
    inside |= big[labels]
    # Über dem Horizont ist alles Himmel, was seine Helligkeit und Farbe hat, auch tief im Geäst
    if height is not None:
        free = (height > 1.5) & lit & (tint < 0.9)
        n, labels, stats, _ = cv2.connectedComponentsWithStats((free & (p < 0.5)).astype(np.uint8))
        wall = stats[:, cv2.CC_STAT_AREA] > 2500  # so große helle Flächen, die alle KIs für Boden halten, sind Mauern
        wall[0] = False
        free &= ~wall[labels]
        inside &= ~free
        unknown = (height > 4) & lit & (p < 0.5) & ~free & ~wall[labels]
        if unknown.mean() > 0.04:
            return None
    raw = a
    a = np.where(inside, np.minimum(a, p), a)
    # Mitten im Himmel zählt nur Schmales und Dunkles (Drähte, Zweigspitzen), Wolkenränder und -schatten nicht
    grey, light = img.mean(axis=2), (S - G).mean(axis=2)
    thin = np.zeros_like(grey)
    for k in (5, 9):
        kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        thin = np.maximum(thin, cv2.morphologyEx(grey, cv2.MORPH_CLOSE, kernel2) - grey)
    thin = np.clip(thin / np.maximum(light, 1e-6), 0, 1)
    thin = np.where(thin > 0.07, thin, 0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((thin > 0).astype(np.uint8), connectivity=8)
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    weak = np.bincount(labels.ravel(), thin.ravel(), n) / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    slim = stats[:, cv2.CC_STAT_AREA] < 0.35 * length ** 1.6
    near_soil = np.bincount(labels.ravel(), (cv2.dilate((p < 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0).ravel(), n) > 0
    good = near_soil & (weak > 0.1) | (length > 60) & slim & (weak > 0.09)  # Krümel sind Wolkenstruktur
    good[0] = False
    a = np.where(p > 0.9, 1 - thin * good[labels], a)
    a = clear * a + (1 - clear) * p
    if clear[cv2.dilate((np.abs(p - 0.5) < 0.45).astype(np.uint8), kernel) > 0].mean() < 0.55:
        return None  # zu wenig Unterschied am Rand, die Lösung wäre unsicher
    a = np.clip((a - 0.06) / 0.88, 0, 1)
    # frei schwebende Krümel ohne Verbindung zum Boden sind Wolken; nur lange Drähte bleiben
    n, labels, stats, _ = cv2.connectedComponentsWithStats((a < 0.93).astype(np.uint8), connectivity=8)
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    area = stats[:, cv2.CC_STAT_AREA]
    crumb = (area < 1500) & ~((length > 90) & (area < 5 * length))
    crumb[0] = False
    a = np.where(crumb[labels], 1, a)
    # So hell wie der Himmel, aber als Boden beschriftet: Lücke oder helle Wand? Solche Stellen zählen nicht
    zone = np.ones(a.shape, bool) if height is None else height > -1
    doubt = (img.mean(axis=2) > 0.4 * S.mean(axis=2)) & (a < 0.45) & zone & (raw > 0.3)
    doubt = cv2.dilate(cv2.morphologyEx(doubt.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), kernel) > 0
    if doubt.mean() > DOUBT:
        return None
    SURE[0] = ~doubt
    return a.astype(np.float32), S, G


def lattice(r, h, w):
    """Kräne, Gittermasten, Gerüste, Geländer, Antennen: (Deckung, Farbe), oft hell angestrahlt."""
    q = 4
    m = np.zeros((h * q, w * q), np.uint8)
    line = lambda p, e, t: cv2.line(m, tuple(int(v * q) for v in p), tuple(int(v * q) for v in e), 255, max(1, int(t * q)), cv2.LINE_AA)

    def beam(p, e, wide, t):  # Gitterträger mit Streben
        p, e = np.array(p, float), np.array(e, float)
        d = (e - p) / max(np.hypot(*(e - p)), 1)
        side = np.array([-d[1], d[0]]) * wide / 2
        line(p + side, e + side, t), line(p - side, e - side, t)
        n = int(np.hypot(*(e - p)) / max(wide * r.uniform(0.7, 1.4), 2))
        for i in range(n):
            u, v = p + (e - p) * i / n, p + (e - p) * (i + 1) / n
            line(u + side * (-1) ** i, v - side * (-1) ** i, t * 0.7)

    kind, t = r.random(), r.uniform(0.6, 2.2)
    x, top, wide = r.uniform(0.1, 0.9) * w, r.uniform(0.03, 0.5) * h, r.uniform(4, 22)
    if kind < 0.5:  # Kran, auch schräg von unten gesehen
        lean = r.normal(0, 0.12) * h
        beam((x, h), (x + lean, top), wide, t)
        for sign, far in ((1, r.uniform(0.15, 0.7)), (-1, r.uniform(0.05, 0.2))):
            sign *= 1 if r.random() < 0.5 else -1
            end = (x + lean + sign * far * w, top + r.normal(0.05, 0.12) * h)
            beam((x + lean, top + wide), end, wide * r.uniform(0.4, 1), t)
            line((x + lean, top - 2 * wide), end, 0.4 * t)
        line((x + lean, top + wide), (x + lean, top - 2 * wide), t)
        if r.random() < 0.6:
            u = x + lean + r.uniform(-0.4, 0.4) * w
            line((u, top + wide), (u + r.normal(0, 4), r.uniform(top, h)), 0.4 * t)
    elif kind < 0.75:  # Gerüst oder Geländer
        x1, y1, gx, gy = x + r.uniform(30, 250), r.uniform(0.4, 1.1) * h, r.uniform(6, 30), r.uniform(6, 40)
        tilt = r.normal(0, 0.15)
        for u in np.arange(x, x1, gx):
            line((u, top + tilt * (u - x)), (u, y1 + tilt * (u - x)), t)
        for v in np.arange(top, y1, gy):
            line((x, v), (x1, v + tilt * (x1 - x)), t * 0.8)
    else:  # Masten, Antennen, Bügel
        for _ in range(int(r.integers(1, 6))):
            u, v = r.uniform(0, w), r.uniform(0.05, 0.8) * h
            line((u, h), (u + r.normal(0, 5), v), t * r.uniform(0.5, 2))
            if r.random() < 0.6:
                line((u - r.uniform(3, 40), v + 4), (u + r.uniform(3, 40), v + 4 + r.normal(0, 4)), t)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    tone = np.array([(1, 0.25, 0.2), (1, 0.75, 0.3), (1, 1, 1), (0.6, 0.6, 0.6)][r.integers(4)]) * colour(r, 0.15)
    return m, tone.astype(np.float32) * np.exp(r.uniform(-3, 1.3)) * (1 + 0.3 * fractal(r, h, w, 40))[..., None]


def branches(r, h, w):
    """Kahle Bäume, Sträucher und ins Bild hängende Äste bis zu feinsten Zweigen: (Deckung, Farbe)."""
    q = 4
    m = np.zeros((h * q, w * q), np.uint8)
    parts = []

    def grow(p, angle, length, width, depth):
        steps = 4  # leicht gebogene Äste
        bend = r.normal(0, 0.22)
        for i in range(steps):
            e = p + np.array([np.cos(angle), np.sin(angle)]) * length / steps
            parts.append((p, e, width * (1 - 0.08 * i)))
            p, angle = e, angle + bend / steps + r.normal(0, 0.06)
            if depth and i and r.random() < 0.55:  # Seitenzweige
                side = r.choice((-1, 1)) * r.uniform(0.4, 1.1)
                grow(p, angle + side, length * r.uniform(0.35, 0.7), width * r.uniform(0.35, 0.6), depth - 1)
        if depth:
            for _ in range(2):
                grow(p, angle + r.normal(0, 0.4), length * r.uniform(0.6, 0.85), width * r.uniform(0.55, 0.8), depth - 1)

    kind = r.random()
    for _ in range(1 if kind < 0.6 else int(r.integers(2, 6))):
        size = r.uniform(0.25, 1.1) * h * (1 if kind < 0.6 else 0.45)
        if kind < 0.35 or kind >= 0.6:  # stehender Baum oder Strauch
            grow(np.array([r.uniform(-0.1, 1.1) * w, r.uniform(0.7, 1.15) * h]), -np.pi / 2 + r.normal(0, 0.15),
                 size * 0.3, size * r.uniform(0.012, 0.045), int(r.integers(4, 6)))
        else:  # Ast vom Bildrand
            left = r.random() < 0.5
            grow(np.array([-5.0 if left else w + 5.0, r.uniform(-0.1, 0.7) * h]), (0 if left else np.pi) + r.normal(0, 0.5),
                 size * 0.35, size * r.uniform(0.01, 0.03), int(r.integers(3, 6)))
    least = r.uniform(0.35, 1.3)  # die feinsten Zweige sind oft schmaler als ein Pixel
    for p, e, width in parts:
        cv2.line(m, tuple(int(v * q) for v in p), tuple(int(v * q) for v in e), 255, max(1, round(max(width, least) * q)), cv2.LINE_AA)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    tone = np.array([(1, 0.85, 0.7), (0.8, 0.9, 0.7), (1, 0.7, 0.45), (0.8, 0.85, 1)][r.integers(4)]) * colour(r, 0.15)
    level = np.exp(r.uniform(-4, -1) if r.random() < 0.6 else r.uniform(-1, 1.2))  # Schattenriss oder angestrahlt
    return m, tone.astype(np.float32) * level * (1 + 0.4 * fractal(r, h, w, 30))[..., None]


def wires(r, h, w):
    """Stromleitungen mit Masten, dazu mitunter Laub."""
    from masken_szenen import foliage, power_lines
    m = np.zeros((h, w), np.float32)
    power_lines(r, m, h, w)
    if r.random() < 0.3:
        foliage(r, m, h, w)
    tone = colour(r, 0.15) * np.exp(r.uniform(-4, -0.5) if r.random() < 0.75 else r.uniform(-0.5, 0.8))
    return np.clip(m, 0, 1), np.float32(tone) * np.ones((h, w, 1), np.float32)


def night(r, img, a, S, G):
    """Setzt die Landschaft vor einen anderen Himmel und beleuchtet sie neu."""
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    kind = r.random()
    if kind < 0.25:  # echter Himmel dieser Aufnahme, nur anders gefärbt und gedimmt
        back = S * colour(r, 0.15) * (1 + 0.1 * fractal(r, h, w, 60))[..., None]
    else:
        back = colour(r, 0.18) * (1 + r.normal(0, 0.3) * (xx / w - 0.5) + r.uniform(0, 1.5) * (yy / h) ** r.uniform(1, 4))[..., None]
        if r.random() < 0.5:
            back = weather(r, back, 1.0)
        elif r.random() < 0.5:  # Milchstraße, Dunst
            back = back * (1 + r.uniform(0, 0.4) * np.clip(fractal(r, h, w, 200, 6), 0, None))[..., None]
    if r.random() < 0.2:  # kräftig bearbeitete Milchstraße mit dunklen Staubbändern
        from milchstrasse_szenen import milky_way
        way = milky_way(r, h, w)[0]
        back = back * r.uniform(0.3, 1) + way / max(float(np.percentile(way, 95)), 1e-6) * r.uniform(0.5, 4)
    back = np.maximum(back, 0) / max(float(np.median(back)), 1e-6)
    # Vordergrund: Himmelslicht aus den Mischpixeln herausrechnen
    front = np.where((a < 0.6)[..., None], np.clip((img - a[..., None] * S) / np.maximum(1 - a, 0.15)[..., None], 0, None), G)
    front = np.minimum(front, 3 * G + 1e-6)
    front = front / max(float(np.median(front[a < 0.3])) if (a < 0.3).any() else 1, 1e-6)
    front = np.minimum(front, 12) ** r.uniform(0.6, 1.1) * colour(r, 0.15)
    if r.random() < 0.25:  # Blüten, Herbstlaub, farbiges Licht
        front = front.mean(axis=2, keepdims=True) * (1 - (f := r.uniform(0.2, 0.9))) + front * f
        front = front * colour(r, 0.5)
    front = front * np.exp(r.normal(*((-2.2, 1.3) if r.random() < 0.6 else (-0.2, 0.7))))  # oft dunkel, oft angestrahlt
    if r.random() < 0.3:  # Lampenlicht von einer Seite
        c = r.uniform(0, 1, 2) * (w, h)
        front = front * (1 + r.uniform(1, 12) * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * (r.uniform(0.1, 0.4) * w) ** 2)))[..., None]
    kind = r.random()
    if kind < 0.65:
        cover, tone = (branches if kind < 0.32 else wires if kind < 0.46 else lattice)(r, h, w)
        cover = cover[..., None]
        soft = (1 - a)[..., None]
        front = (front * soft * (1 - cover) + tone * cover) / np.maximum(soft * (1 - cover) + cover, 1e-4)
        a = a * (1 - cover[..., 0])
    dots = np.zeros((h, w, 3), np.float32)
    for count, bright in ((r.uniform(1e-3, 1e-2), 0.3), (r.uniform(1e-4, 1.5e-3), 2.5), (r.uniform(0, 1e-4), 20)):
        hit = r.random((h, w)) < count
        dots[hit] = (bright * r.exponential(1, int(hit.sum())))[:, None] * colour(r, 0.2)
    back = back + cv2.GaussianBlur(dots, (0, 0), 0.7) * 3 * (r.random() < 0.85)
    out = back * a[..., None] + front * (1 - a[..., None])
    out = optics(r, out.astype(np.float32), 1 - a, 1.0)
    if r.random() < 0.6:
        out = cv2.GaussianBlur(out, (0, 0), r.uniform(0.3, 1.0))
    noise = np.exp(r.uniform(np.log(0.004), np.log(0.2)))
    out = out + r.normal(0, 1, out.shape) * noise * np.sqrt(np.clip(out, 0.02, 4))
    return np.clip(out, 0, 60).astype(np.float32), a


def main():
    folder, target, first, last = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    test = "test" in sys.argv[5:]
    os.makedirs(target, exist_ok=True)
    cv2.setNumThreads(1)
    paths = [p for p in sorted(glob.glob(folder + "/*.jpg")) if held_out(p) == test]
    made = 0
    for i in range(first, last):
        r = np.random.default_rng(i)
        path = paths[i % len(paths)]
        pano = load(path)
        got = None
        # ohne KI vorauswählen: heller Himmel, dunkler Vordergrund und dazwischen viele feine Ränder
        best = None
        for _ in range(8):
            img = view(pano, r.uniform(0, 360), r.uniform(5, 45), r.uniform(60, 105) if test else r.uniform(70, 120))
            v = np.log2(np.maximum(img.mean(axis=2), 1e-6))
            cut, _ = cv2.threshold(cv2.normalize(np.clip(v, *np.percentile(v, (2, 98))), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
            low, high = np.percentile(v, (2, 98))
            bright = v > low + (high - low) * cut / 255
            share, step = bright.mean(), (v[bright].mean() - v[~bright].mean()) if 0 < bright.mean() < 1 else 0
            if not 0.12 < share < 0.92 or step < 1.8:
                continue
            edges = float((cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))[:H * 3 // 4]).mean())
            score = edges * r.uniform(0.5, 1)
            if best is None or score > best[0]:
                best = score, img, ELEVATION[0]
        if best:
            img = best[1]
            got = separate(img, best[2])
        if not got:
            continue
        a, S, G = got
        ground = (a < 0.5).astype(np.uint8)
        fine = sum(float((x != cv2.morphologyEx(x, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))).mean()) for x in (ground, 1 - ground))
        for k in range(1 if test else 4 if fine > 0.012 else 2 if fine > 0.004 else 1):  # Feines öfter zeigen
            out, share = night(r, img, a, S, G)
            said = {}
            if k == 0 and not test:  # die echten Urteile der beiden KIs über das Nachtbild
                said = {n: np.round(np.clip(v, 0, 1) * 255).astype(np.uint8)
                        for n, v in (("a", ai.sky_probability(out / 4)), ("b", ai.broad_probability(out / 4)))}
            np.savez_compressed(os.path.join(target, f"{i:06d}_{k}.npz"), img=(out / 4).astype(np.float16),
                                sky=np.round(share * 255).astype(np.uint8), sure=SURE[0], day=np.uint8(0), **said)
        made += 1
    print(made, "von", last - first)


if __name__ == "__main__":
    main()

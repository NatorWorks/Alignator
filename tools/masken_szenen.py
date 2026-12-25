"""Künstliche Nachtlandschaften mit exakter Himmelsmaske zum Trainieren der Masken-KI.

python3 tools/masken_szenen.py ordner anfang ende [schwer|foto]     erzeugt Szenen als .npz (Bild linear, Maske 0..1)
Alles ist berechnet, es werden keine fremden Fotos benutzt.
"""
import os
import sys

import cv2
import numpy as np

W, H = 768, 512


def fractal(r, h, w, scale, octaves=5, fall=0.55):
    out = np.zeros((h, w), np.float32)
    for o in range(octaves):
        k = max(2.0, scale / 2 ** o)
        g = r.normal(size=(int(h / k) + 4, int(w / k) + 4)).astype(np.float32)
        big = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        out += fall ** o * big[int(k):int(k) + h, int(k):int(k) + w]
    return out / max(out.std(), 1e-6)


def colour(r, spread=0.25):
    c = np.exp(r.normal(0, spread, 3)).astype(np.float32)
    return c / c.mean()


def make_sky(r, h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y, x = yy / h, xx / w
    base = 0.01 * np.exp(r.uniform(-1.2, 1.2))
    img = base * (1 + r.uniform(-0.4, 0.4) * (y - 0.5) + r.uniform(-0.3, 0.3) * (x - 0.5))[..., None] * colour(r, 0.2)
    if r.random() < 0.75:  # Dunstglocke am Horizont
        d = np.exp(-((x - r.uniform(-0.2, 1.2)) / r.uniform(0.25, 1.5)) ** 2)
        img = img + (base * r.uniform(0.3, 6) * d * np.clip(y * 1.15, 0, 1.2) ** r.uniform(1.5, 6))[..., None] * colour(r, 0.35)
    if r.random() < 0.65:  # Milchstraße mit Staubbändern
        a, cx, cy = r.uniform(0, np.pi), r.uniform(0.1, 0.9), r.uniform(0, 0.8)
        u, v = (x - cx) * np.cos(a) + (y - cy) * np.sin(a), -(x - cx) * np.sin(a) + (y - cy) * np.cos(a)
        s = r.uniform(0.05, 0.16)
        dust = np.clip(1 - r.uniform(0.3, 0.9) * np.exp(-((u + 0.02 * fractal(r, h, w, 200)) / (0.3 * s)) ** 2)
                       * np.clip(0.7 + 0.5 * fractal(r, h, w, 90), 0, 1.4), 0.05, 1)
        band = np.exp(-(u / s) ** 2 / 2) * (0.5 + 0.7 * np.exp(-(v / 0.25) ** 2)) * dust * (1 + 0.15 * fractal(r, h, w, 50))
        img = img + (base * r.uniform(0.3, 2.5) * np.clip(band, 0, None))[..., None] * colour(r, 0.15)
    if r.random() < 0.35:  # Wolken, heller oder dunkler als der Himmel
        c = np.clip((fractal(r, h, w, r.uniform(120, 400), 6) - r.uniform(-0.5, 1.2)) * r.uniform(0.4, 1.5), 0, 1)
        img = img * (1 - c[..., None] * r.uniform(0, 0.8)) + (base * r.uniform(0.2, 4) * c)[..., None] * colour(r, 0.3)
    n = int(r.uniform(0, 1600))
    sx, sy, f = r.uniform(0, w - 1, n), r.uniform(0, h - 1, n), base * np.minimum(r.pareto(1.2, n) * 1.5 + 0.3, 60)
    layer = np.zeros((h, w, 3), np.float32)
    tr, ang = (r.uniform(2, 14), r.uniform(0, np.pi)) if r.random() < 0.15 else (0, 0)
    for a, b, q in zip(sx, sy, f):
        c = tuple(float(v) for v in q * colour(r, 0.12))
        if tr:
            cv2.line(layer, (int(a), int(b)), (int(a + tr * np.cos(ang)), int(b + tr * np.sin(ang))), c, 1)
        else:
            layer[int(b), int(a)] += c
    return img + cv2.GaussianBlur(layer, (0, 0), r.uniform(0.6, 1.4)) * 4


def ridge(r, w, level, rough, height):
    line = np.zeros(w)
    for o in range(1, 9):
        k = 2 ** o
        line += np.interp(np.arange(w), np.linspace(0, w - 1, k + 2), r.normal(size=k + 2)) * rough ** o
    return level + line * height


def conifer(r, m, x, y, size):
    half = size * r.uniform(0.14, 0.3)
    pts, k = [], int(size / 5) + 4
    for side in (-1, 1):
        part = []
        for i in range(k + 1):
            t = i / k
            wide = half * t ** r.uniform(0.7, 1.1)
            part.append((x + side * wide * r.uniform(0.75, 1.15), y - size * (1 - t)))
            part.append((x + side * wide * r.uniform(0.35, 0.8), y - size * (1 - t) + size / k * 0.2))
        pts += part if side < 0 else part[::-1]
    cv2.fillPoly(m, [np.int32(pts)], 1.0)
    cv2.rectangle(m, (int(x - size * 0.02 - 1), int(y - size * 0.1)), (int(x + size * 0.02 + 1), int(y + size * 0.1)), 1.0, -1)


def tree(r, m, x, y, size, leaves):
    def grow(x, y, a, length, width, depth):
        x2, y2 = x + np.cos(a) * length, y + np.sin(a) * length
        cv2.line(m, (int(x), int(y)), (int(x2), int(y2)), 1.0, max(1, int(width)), cv2.LINE_AA)
        if depth == 0 or length < 3:
            if leaves:
                for _ in range(int(r.integers(3, 9))):
                    q = size * 0.07
                    cv2.ellipse(m, (int(x2 + r.normal(0, q)), int(y2 + r.normal(0, q))),
                                (int(r.uniform(1, 0.045 * size) + 1), int(r.uniform(1, 0.03 * size) + 1)),
                                float(r.uniform(0, 180)), 0, 360, 1.0, -1)
            return
        for _ in range(int(r.integers(2, 4))):
            grow(x2, y2, a + r.normal(0, 0.45), length * r.uniform(0.62, 0.86), width * 0.68, depth - 1)

    grow(x, y, -np.pi / 2 + r.normal(0, 0.12), size * 0.28, max(1.5, size * 0.05), 5 if size > 60 else 4)


def objects(r, m, line, h, w):
    """Alles, was über den Horizont ragt."""
    def ground(x):
        return float(line[int(np.clip(x, 0, w - 1))])

    kind = r.random()
    if kind < 0.45:  # Nadelwald oder einzelne Tannen
        for _ in range(int(r.choice([3, 10, 40, 90]))):
            x = r.uniform(0, w)
            conifer(r, m, x, ground(x) + 6, r.uniform(0.03, 0.22) * h)
    if r.random() < 0.45:
        for _ in range(int(r.integers(1, 5))):
            x = r.uniform(0, w)
            tree(r, m, x, ground(x) + 6, r.uniform(0.12, 0.75) * h, r.random() < 0.6)
    if r.random() < 0.25:  # Häuser, Türme
        for _ in range(int(r.integers(1, 5))):
            x, a, b = r.uniform(0, w), r.uniform(0.04, 0.2) * w, r.uniform(0.05, 0.3) * h
            y = ground(x)
            cv2.rectangle(m, (int(x - a / 2), int(y - b)), (int(x + a / 2), int(y + 20)), 1.0, -1)
            if r.random() < 0.7:
                cv2.fillPoly(m, [np.int32([(x - a * 0.58, y - b), (x, y - b - a * r.uniform(0.2, 1.2)), (x + a * 0.58, y - b)])], 1.0)
    if r.random() < 0.25:  # Masten, Leitungen, Zäune
        xs = np.sort(r.uniform(0, w, int(r.integers(1, 7))))
        tops = []
        for x in xs:
            y, b = ground(x), r.uniform(0.08, 0.6) * h
            cv2.line(m, (int(x), int(y + 9)), (int(x + r.normal(0, 4)), int(y - b)), 1.0, int(r.integers(1, 7)), cv2.LINE_AA)
            tops.append((x, y - b))
        if r.random() < 0.5:
            for p, q in zip(tops, tops[1:]):
                t = np.linspace(0, 1, 30)
                sag = 0.05 * h * 4 * t * (1 - t)
                pts = np.c_[p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t + sag]
                cv2.polylines(m, [np.int32(pts)], False, 1.0, int(r.integers(1, 3)), cv2.LINE_AA)
    if r.random() < 0.18:  # Person oder Fels
        x, s = r.uniform(0.1, 0.9) * w, r.uniform(0.1, 0.5) * h
        y = ground(x)
        cv2.ellipse(m, (int(x), int(y - 0.88 * s)), (int(0.07 * s) + 1, int(0.1 * s) + 1), 0, 0, 360, 1.0, -1)
        cv2.fillPoly(m, [np.int32([(x - .15 * s, y - .76 * s), (x + .15 * s, y - .76 * s), (x + .19 * s, y - .35 * s), (x + .1 * s, y - .38 * s),
                                   (x + .12 * s, y + 9), (x + .02 * s, y + 9), (x, y - .33 * s), (x - .03 * s, y + 9),
                                   (x - .12 * s, y + 9), (x - .1 * s, y - .38 * s), (x - .19 * s, y - .35 * s)])], 1.0)
    if r.random() < 0.12:  # Äste oder Dachkante von oben
        x = r.uniform(0, w)
        for _ in range(int(r.integers(2, 7))):
            flip = np.zeros_like(m)
            tree(r, flip, r.uniform(0, w), h + 5, r.uniform(0.2, 0.6) * h, True)
            np.maximum(m, flip[::-1], out=m)
    if r.random() < 0.08:
        a = r.uniform(0.05, 0.3) * w
        cv2.fillPoly(m, [np.int32([(0, 0), (a, 0), (a * r.uniform(0.3, 1.2), h), (0, h)])], 1.0)


def delicate(r, m, line, h, w):
    """Feine Dinge, an denen Masken gern scheitern: Takelage, Gittermasten, kahle Äste, Gras, Kuppeln."""
    def ground(x):
        return float(line[int(np.clip(x, 0, w - 1))])

    def stroke(a, b, width):
        cv2.line(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1.0, int(width), cv2.LINE_AA)

    if r.random() < 0.3:  # Schiffsmasten mit Seilen
        for _ in range(int(r.integers(1, 5))):
            x, b = r.uniform(0, w), r.uniform(0.25, 0.8) * h
            y = ground(x) + 8
            top = (x + r.normal(0, 0.01 * w), y - b)
            stroke((x, y), top, r.integers(3, 10))
            for _ in range(int(r.integers(2, 9))):
                t = r.uniform(0.5, 1)
                stroke((x + (top[0] - x) * t, y - b * t), (x + r.normal(0, 0.12 * w), y), r.integers(1, 3))
    if r.random() < 0.2:  # Gittermast oder Kran
        x, b, a = r.uniform(0, w), r.uniform(0.2, 0.75) * h, r.uniform(0.02, 0.07) * w
        y, n = ground(x) + 8, int(r.integers(5, 16))
        for k in range(n):
            p, q = k / n, (k + 1) / n
            left, right = [(x + s0 * a * (1 - 0.8 * v), y - b * v) for s0, v in ((-1, p), (1, p))]
            left2, right2 = [(x + s0 * a * (1 - 0.8 * v), y - b * v) for s0, v in ((-1, q), (1, q))]
            for u, v in ((left, left2), (right, right2), (left, right2), (right, left2), (left2, right2)):
                stroke(u, v, r.integers(1, 5))
        if r.random() < 0.5:
            for v in (0.7, 0.85, 1.0):
                stroke((x - 2 * a, y - b * v), (x + 2 * a, y - b * v), 3)
    if r.random() < 0.3:  # Gras und Schilf am unteren Rand
        for _ in range(int(r.integers(40, 260))):
            x = r.uniform(0, w)
            y, b, lean = ground(x) + 6, r.uniform(0.01, 0.12) * h, r.normal(0, 0.02 * w)
            t = np.linspace(0, 1, 6)
            cv2.polylines(m, [np.int32(np.c_[x + lean * t ** 2, y - b * t])], False, 1.0, int(r.integers(1, 4)), cv2.LINE_AA)
    if r.random() < 0.25:  # kahler Baum
        x = r.uniform(0, w)
        tree(r, m, x, ground(x) + 6, r.uniform(0.3, 1.0) * h, False)
    if r.random() < 0.15:  # Sternwarte
        x, a = r.uniform(0, w), r.uniform(0.02, 0.09) * w
        y = ground(x)
        cv2.rectangle(m, (int(x - a), int(y - a)), (int(x + a), int(y + 15)), 1.0, -1)
        cv2.ellipse(m, (int(x), int(y - a)), (int(a), int(a)), 0, 180, 360, 1.0, -1)


def filigree(r, m, line, h, w):
    """Dichtes Feines: kahle Kronen, Riesenrad, Zäune, Laub mit Lücken."""
    def ground(x):
        return float(line[int(np.clip(x, 0, w - 1))])

    if r.random() < 0.45:  # dichte kahle Kronen
        for _ in range(int(r.integers(1, 5))):
            x = r.uniform(0, w)
            for _ in range(int(r.integers(1, 5))):
                tree(r, m, x + r.normal(0, 8), ground(x) + 6, r.uniform(0.35, 1.0) * h, False)
    if r.random() < 0.2:  # Riesenrad
        x, a = r.uniform(0.1, 0.9) * w, r.uniform(0.12, 0.4) * h
        c = (int(x), int(ground(x) - a * r.uniform(0.7, 1.3)))
        for q in (1.0, 0.93):
            cv2.circle(m, c, int(a * q), 1.0, int(r.integers(1, 5)), cv2.LINE_AA)
        n, wide, turn = int(r.integers(8, 40)), int(r.integers(1, 4)), r.uniform(0, 1)
        for i in range(n):
            v = (np.cos(2 * np.pi * i / n + turn), np.sin(2 * np.pi * i / n + turn))
            end = (int(c[0] + a * v[0]), int(c[1] + a * v[1]))
            cv2.line(m, c, end, 1.0, wide, cv2.LINE_AA)
            if n < 30:
                cv2.circle(m, end, int(0.05 * a) + 1, 1.0, -1, cv2.LINE_AA)
        for q in (-0.5, 0.5):
            cv2.line(m, c, (int(c[0] + q * a), int(ground(x) + 9)), 1.0, int(r.integers(3, 9)), cv2.LINE_AA)
    if r.random() < 0.15:  # Gitterzaun
        a, b = np.sort(r.uniform(0, w, 2))
        top, step, wide = ground((a + b) / 2) - r.uniform(0.05, 0.35) * h, r.uniform(10, 45), int(r.integers(1, 4))
        for x in np.arange(a, b, step):
            cv2.line(m, (int(x), int(top)), (int(x), h), 1.0, wide, cv2.LINE_AA)
        for y in np.arange(top, h, step * r.uniform(1, 3)):
            cv2.line(m, (int(a), int(y)), (int(b), int(y)), 1.0, wide, cv2.LINE_AA)
    if r.random() < 0.3:  # Laub mit Lücken, auch von oben hereinhängend
        x, y, a = r.uniform(0, w), r.uniform(-0.1, 0.6) * h, r.uniform(0.08, 0.35) * w
        for _ in range(int(r.integers(150, 1200))):
            u, v = x + r.normal(0, a / 2), y + r.normal(0, a / 3)
            q = r.uniform(3, 14)
            cv2.ellipse(m, (int(u), int(v)), (int(q), int(q * r.uniform(0.25, 0.7)) + 1), float(r.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA)


LEAVES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blaetter.npz")  # Umrisse echter Blätter (ambientCG, CC0)
_leaves = None


def foliage(r, m, h, w):
    """Laub aus echten Blattumrissen: Zweige mit einzelnen Blättern, dazwischen immer wieder Himmel."""
    global _leaves
    if _leaves is None:
        _leaves = np.load(LEAVES)["alpha"]
    for _ in range(int(r.integers(1, 5))):
        kind, big = int(r.integers(len(_leaves))), np.exp(r.uniform(np.log(7), np.log(70)))
        x, y = (r.uniform(0, w), r.uniform(-0.1, 0.1) * h) if r.random() < 0.5 else (r.choice([0, w]) + r.normal(0, 40), r.uniform(0, 0.8) * h)
        aim = np.arctan2(h * 0.45 - y, w / 2 - x) + r.normal(0, 0.6)
        twigs = []
        for _ in range(int(r.integers(2, 14))):  # Zweige, die sich leicht biegen
            px, py, v, n = x + r.normal(0, 30), y + r.normal(0, 30), aim + r.normal(0, 0.5), int(r.integers(6, 28))
            step, bend = big * r.uniform(0.3, 0.8), r.normal(0, 0.06)
            for k in range(n):
                q = (px + step * np.cos(v), py + step * np.sin(v))
                cv2.line(m, (int(px * 8), int(py * 8)), (int(q[0] * 8), int(q[1] * 8)), 1.0, max(1, int(big / 14 * (1 - k / n) + 0.5)), cv2.LINE_AA, 3)
                px, py, v = q[0], q[1], v + bend + r.normal(0, 0.08)
                twigs.append((px, py, v))
        dense = r.uniform(0.3, 2.5)
        for px, py, v in twigs:
            for _ in range(int(r.poisson(dense))):
                stamp = _leaves[kind if r.random() < 0.8 else int(r.integers(len(_leaves)))]
                s = big * np.exp(r.normal(0, 0.25))
                k = int(s * 1.5) + 3
                turn = np.degrees(v) + r.choice([-1, 1]) * r.uniform(20, 90)
                M = cv2.getRotationMatrix2D((88, 88), float(-turn), s / 160)
                M[0, :2] *= r.uniform(0.35, 1)  # schräg gesehen
                M[:, 2] = [k / 2 - M[0, 0] * 88 - M[0, 1] * 88, k / 2 - M[1, 0] * 88 - M[1, 1] * 88]
                small = cv2.GaussianBlur(stamp, (0, 0), max(0.1, 0.35 * 160 / s)) if s < 100 else stamp
                leaf = cv2.warpAffine(small, M, (k, k), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
                cx, cy = int(px + r.normal(0, 0.3 * s) - k / 2), int(py + r.normal(0, 0.3 * s) - k / 2)
                x0, y0, x1, y1 = max(cx, 0), max(cy, 0), min(cx + k, w), min(cy + k, h)
                if x1 > x0 and y1 > y0:
                    part = m[y0:y1, x0:x1]
                    np.maximum(part, leaf[y0 - cy:y1 - cy, x0 - cx:x1 - cx], out=part)


def power_lines(r, m, h, w):
    """Stromleitungen: Bündel durchhängender Drähte, auch dünner als ein Pixel, mit Masten."""
    big = np.zeros((h * 2, w * 2), np.float32)
    for _ in range(int(r.integers(1, 4))):
        xs = np.linspace(-20, 2 * w + 20, 160)
        slope, y0 = r.normal(0, 0.35), r.uniform(0.02, 0.8) * 2 * h
        sag, mid = r.uniform(0, 0.25) * h, r.uniform(-0.3, 1.3)
        n, gap, wide = int(r.integers(1, 9)), r.uniform(6, 60), int(r.integers(1, 5))
        for i in range(n):
            u = xs / (2 * w)
            ys = y0 + i * gap * (1 + r.normal(0, 0.15)) + slope * (xs - w) * (1 + 0.04 * i * r.normal()) + sag * 4 * (0.25 - (u - mid) ** 2)
            cv2.polylines(big, [np.int32(np.c_[xs, ys] * 8)], False, float(r.uniform(0.5, 1)), wide, cv2.LINE_AA, 3)
        if r.random() < 0.6:  # Mast mit Querträgern
            x = r.uniform(0, 2 * w)
            top = y0 + slope * (x - w) - r.uniform(5, 40)
            t = int(r.integers(4, 22))
            cv2.line(big, (int(x), int(top)), (int(x), 2 * h), 1.0, t, cv2.LINE_AA)
            for i in range(int(r.integers(1, 4))):
                a = r.uniform(20, 120)
                cv2.line(big, (int(x - a), int(top + 10 + i * 28)), (int(x + a), int(top + 10 + i * 28)), 1.0, max(2, t // 2), cv2.LINE_AA)
    np.maximum(m, cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA), out=m)


def optics(r, img, alpha, level):
    """Was Objektiv und Wetter in den Himmel malen: Reflexe, Lichthöfe, helle Sterne, Mond. Alles bleibt Himmel."""
    h, w = alpha.shape
    if r.random() < 0.4:  # Linsenreflexe: Scheiben, Vielecke, Ringe
        for _ in range(int(r.integers(1, 5))):
            layer = np.zeros((h, w), np.float32)
            c, a, n = r.uniform(0, 1, 2) * (w, h), r.uniform(0.01, 0.12) * w, int(r.choice([5, 6, 7, 8, 9, 40]))
            v = 2 * np.pi * np.arange(n) / n + r.uniform(0, 6)
            pts = np.int32(np.c_[c[0] + a * np.cos(v), c[1] + a * np.sin(v)])
            if r.random() < 0.75:
                cv2.fillPoly(layer, [pts], 1.0, cv2.LINE_AA)
                if r.random() < 0.4:
                    cv2.polylines(layer, [pts], True, float(r.uniform(1.2, 2)), 2, cv2.LINE_AA)
            else:
                cv2.polylines(layer, [pts], True, 1.0, int(r.integers(2, 14)), cv2.LINE_AA)
            layer = cv2.GaussianBlur(layer, (0, 0), r.uniform(0.6, 6))
            img = img + (level * np.exp(r.uniform(-2.2, 0.8)) * layer)[..., None] * colour(r, 0.4)
    if r.random() < 0.5:  # sehr helle Sterne, Planeten, Mond
        spots = np.zeros((h, w, 3), np.float32)
        free = np.argwhere(alpha < 0.02)
        for _ in range(int(r.integers(1, 9)) if len(free) else 0):
            y, x = free[r.integers(len(free))]
            a = int(r.integers(4, 22)) if r.random() < 0.12 else int(r.integers(1, 5))
            cv2.circle(spots, (int(x), int(y)), a, tuple(float(q) for q in level * r.uniform(8, 80) * colour(r, 0.25)), -1, cv2.LINE_AA)
        spots *= (1 - alpha)[..., None]
        img = img + cv2.GaussianBlur(spots, (0, 0), r.uniform(0.5, 1.5)) + r.uniform(0, 1.5) * cv2.GaussianBlur(spots, (0, 0), r.uniform(4, 30))
    return img.astype(np.float32)


def weather(r, sky, level):
    """Kräftige, auch dunkle oder farbige Wolken mit scharfen Rändern und Schlieren."""
    h, w = sky.shape[:2]
    for _ in range(int(r.integers(1, 4))):
        f = fractal(r, h, w, r.uniform(50, 300), 7, r.uniform(0.45, 0.7))
        if r.random() < 0.6:  # langgezogen
            q = r.uniform(2, 7)
            f = cv2.resize(f[:max(8, int(h / 1)), :max(8, int(w / q))], (w, h), interpolation=cv2.INTER_CUBIC)
        c = np.clip((f - r.uniform(0.2, 1.4)) * np.exp(r.uniform(-0.7, 1.8)), 0, 1)
        if r.random() < 0.5:
            c = c * np.clip((np.arange(h)[:, None] / h - r.uniform(-0.2, 0.5)) * 3, 0, 1)
        tone = level * np.exp(r.uniform(-2.0, 2.0)) * colour(r, 0.5) * (1 + 0.2 * fractal(r, h, w, 40))[..., None]
        sky = sky * (1 - c[..., None]) + np.clip(tone, 0, None) * c[..., None]
    return sky.astype(np.float32)


def scene(seed, hard=False, photo=False):
    """hard: mehr feine Strukturen, mehr Boden in Himmelshelligkeit, mehr Lampen.
    photo: dazu, was in echten Fotos stört: Linsenreflexe, helle Sterne, dunkle Wolken, helle Krümel im Boden.
    """
    hard = hard or photo
    r = np.random.default_rng(seed)
    s = 2  # doppelt so groß gerechnet: ergibt echte Halbtöne an den Kanten
    h, w = H * s, W * s
    sky = make_sky(r, H, W)
    level = float(np.median(sky))
    if photo and r.random() < 0.45:
        sky = weather(r, sky, level)
    img = cv2.resize(sky, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = np.zeros((h, w), np.float32)  # 1 = Vordergrund
    yy = np.arange(h, dtype=np.float32)[:, None]
    horizon = r.uniform(0.35, 1.02)
    layers = int(r.integers(1, 5))
    lum = level * np.exp(r.uniform(-1.3, 0.5) if hard and r.random() < 0.5 else r.uniform(-3.2, 0.9))
    for k in range(layers):
        lev = horizon + (0.0 if layers == 1 else 0.3 * k / layers)
        line = ridge(r, w, lev * h, r.uniform(0.35, 0.72), r.uniform(0.0, 0.32) * h)
        m = np.clip(yy - line[None, :], 0, 1).astype(np.float32)
        objects(r, m, line, h, w)
        if hard:
            delicate(r, m, line, h, w)
        if photo and k < 2:
            filigree(r, m, line, h, w)
            if r.random() < 0.45:
                foliage(r, m, h, w)
            if r.random() < 0.3:
                power_lines(r, m, h, w)
        tex = np.exp(r.uniform(0.1, 0.7) * fractal(r, H, W, r.uniform(8, 120), 6, r.uniform(0.5, 0.9)))
        tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_LINEAR)
        haze = 0.5 ** k * r.uniform(0, 0.9) if layers > 1 else 0
        c = (lum * tex)[..., None] * colour(r, 0.3) * (1 - haze) + haze * level * r.uniform(0.2, 0.9) * colour(r, 0.1)
        if r.random() < 0.2:  # angeleuchtet
            d = np.hypot(np.arange(w)[None, :] - r.uniform(0, w), yy - r.uniform(0.4, 1.1) * h) / w
            c = c * (1 + r.uniform(3, 40) * np.exp(-(d / r.uniform(0.05, 0.4)) ** 2))[..., None] * colour(r, 0.2)
        if photo and r.random() < 0.6:  # helles Laub, Kies, Fenster, Schrift: helle Krümel im Boden
            grain = np.clip(fractal(r, H, W, r.uniform(3, 12), 3, 0.7) - r.uniform(0.5, 1.8), 0, None) * r.uniform(1, 12)
            if r.random() < 0.3:
                for _ in range(int(r.integers(3, 60))):
                    y, x, a, b = int(r.integers(0, H)), int(r.integers(0, W)), int(r.integers(2, 14)), int(r.integers(2, 18))
                    grain[y:y + b, x:x + a] = r.uniform(1, 25)
            c = c + (level * r.uniform(0.1, 1.0) * cv2.resize(grain, (w, h), interpolation=cv2.INTER_LINEAR))[..., None] * colour(r, 0.3)
        if k == 0 and r.random() < 0.15:  # Wasser spiegelt den Himmel und ist trotzdem kein Himmel
            top = int(np.clip(line.max() + r.uniform(0, 0.1) * h, 1, h - 2))
            rows = np.clip(2 * top - np.arange(top, h), 0, h - 1)
            mirror = cv2.GaussianBlur(img[rows], (0, 0), 3) * r.uniform(0.3, 0.95)
            shift = np.clip(np.arange(w)[None, :] + 6 * cv2.resize(fractal(r, H, W, 10, 2), (w, h))[top:], 0, w - 1).astype(int)
            c[top:] = np.take_along_axis(mirror, shift[..., None].repeat(3, 2), 1)
        img = img * (1 - m[..., None]) + c * m[..., None]
        alpha = np.maximum(alpha, m)
        lum *= np.exp(r.uniform(-0.9, 0.5))
    img = cv2.resize(img.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_AREA)
    if r.random() < 0.35:  # Lichter der Stadt mit Lichthof; der Hof über dem Himmel bleibt Himmel
        ys, xs = np.nonzero(alpha > 0.9)
        if len(ys):
            lamps = np.zeros((H, W, 3), np.float32)
            for i in r.integers(0, len(ys), int(r.choice([1, 4, 30, 150]))):
                lamps[ys[i], xs[i]] += level * r.uniform(10, 300) * colour(r, 0.15 if hard else 0.4)
            img = img + cv2.GaussianBlur(lamps, (0, 0), 1) * 6 + cv2.GaussianBlur(lamps, (0, 0), r.uniform(4, 25)) * r.uniform(0, 30)
    if photo:
        img = optics(r, img, alpha, level)
    blur = r.uniform(0, 1.0)
    if blur > 0.3:
        img, alpha = (cv2.GaussianBlur(x, (0, 0), blur) for x in (img, alpha))
    noise = level * np.exp(r.uniform(-5, -0.7))
    grain = r.normal(size=img.shape).astype(np.float32)
    if r.random() < 0.5:
        grain = cv2.GaussianBlur(grain, (0, 0), 0.7) * 2.2
    img = img + grain * noise * np.sqrt(np.clip(img / level, 0.2, 20))
    if r.random() < 0.6:  # Randabfall
        d = ((np.arange(W) / W - 0.5) ** 2)[None, :] + ((np.arange(H) / H - 0.5) ** 2)[:, None]
        img = img * (1 - r.uniform(0, 1.2) * d)[..., None]
    if r.random() < 0.5:
        img, alpha = img[:, ::-1], alpha[:, ::-1]
    return np.clip(img, 0, 1).astype(np.float32), (1 - np.clip(alpha, 0, 1)).astype(np.float32)


if __name__ == "__main__":
    folder, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(folder, exist_ok=True)
    cv2.setNumThreads(1)
    for i in range(a, b):
        img, sky_mask = scene(i, len(sys.argv) > 4, "foto" in sys.argv[4:])
        np.savez(os.path.join(folder, f"{i:05d}.npz"), img=np.float16(img), sky=np.uint8(np.round(sky_mask * 255)))

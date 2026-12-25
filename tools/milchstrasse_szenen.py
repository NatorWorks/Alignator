"""Berechnet Nachthimmel mit bekanntem Milchstraßenanteil als Übungsmaterial für die Milchstraßen-KI.

python3 tools/milchstrasse_szenen.py ordner/ von bis [panoramen/ masken/]
Band, Staub, Nebel, Airglow und Sterne sind berechnet. Mit den beiden Ordnern kommen echte Wolken- und
Dämmerungshimmel (Poly Haven, ambientCG, CC0) und echte Horizonte aus masken_echt.py dazu.
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from alignator import galaxy  # noqa: E402
from masken_szenen import colour, fractal  # noqa: E402


def ridged(r, h, w, scale, octaves=6, fall=0.6):
    """Faserige Strukturen wie in Staubwolken."""
    out, weight = np.zeros((h, w), np.float32), 1.0
    for o in range(octaves):
        out += fall ** o * (1 - np.abs(fractal(r, h, w, max(3, scale / 2 ** o), 1)))
        weight += fall ** o
    return (out - out.mean()) / max(out.std(), 1e-6)


def milky_way(r, h, w):
    """(Licht h×w×3 mit Spitze um 1, Sterndichte h×w) einer Milchstraße beliebiger Lage, Breite und Krümmung."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = max(h, w)
    turn = r.uniform(0, np.pi)
    x0, y0 = r.uniform(0.1, 0.9) * w, r.uniform(0, 0.8) * h
    along = ((xx - x0) * np.cos(turn) + (yy - y0) * np.sin(turn)) / n
    across = (-(xx - x0) * np.sin(turn) + (yy - y0) * np.cos(turn)) / n
    across = across + r.normal(0, 0.35) * along ** 2  # Bogen im Weitwinkel
    wide = np.exp(r.uniform(np.log(0.03), np.log(0.4)))
    side = across / wide
    bulge = np.exp(-(along / (wide * r.uniform(1, 3))) ** 2) * (r.random() < 0.6)
    light = 0.55 * np.exp(-np.abs(side) ** r.uniform(1.2, 2) * 0.9) + 0.25 * np.exp(-np.abs(side) * 0.6)
    light = light * (0.35 + r.uniform(0.3, 1) * np.exp(-(along / r.uniform(0.3, 2)) ** 2)) \
        + bulge * r.uniform(0.3, 1.2) * np.exp(-(side / r.uniform(0.8, 1.6)) ** 2)
    scale = wide * n
    clouds = np.exp(r.uniform(0.1, 0.45) * fractal(r, h, w, scale * r.uniform(0.6, 2), 6, 0.6))
    # Staub: faserig, zur Bandmitte hin dichter, gern seitlich versetzt
    middle = np.exp(-((side - r.normal(0, 0.25)) / r.uniform(0.25, 0.9)) ** 2)
    dust = np.clip(0.6 * ridged(r, h, w, scale * r.uniform(0.5, 2)) + 0.8 * fractal(r, h, w, scale * r.uniform(0.7, 2.5), 6, 0.6)
                   + r.uniform(-0.5, 1.2), 0, None)
    depth = r.uniform(0.3, 2.2) * dust * (0.1 + middle)
    stars = light * clouds * np.exp(-depth)
    warm = np.float32([1.15, 1.0, r.uniform(0.6, 0.9)])
    cool = np.float32([r.uniform(0.8, 1), 1.0, r.uniform(1, 1.3)])
    mix = np.clip(bulge * 1.2 + 0.3 * r.random(), 0, 1)[..., None]
    rgb = stars[..., None] * (mix * warm + (1 - mix) * cool)
    rgb = rgb * np.exp(-depth[..., None] * np.float32([-0.12, 0, 0.15]))
    for _ in range(int(r.integers(0, 7))):  # rote und blaue Nebel
        a = r.uniform(0.005, 0.05) * n
        p, q = r.uniform(-0.5, 0.5), r.normal(0, 0.5) * wide
        cx, cy = x0 + n * (p * np.cos(turn) - q * np.sin(turn)), y0 + n * (p * np.sin(turn) + q * np.cos(turn))
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * a * a)) * np.exp(0.5 * fractal(r, h, w, a, 4))
        tint = np.float32([1, 0.25, 0.4]) if r.random() < 0.8 else np.float32([0.3, 0.6, 1])
        rgb = rgb + (r.uniform(0.1, 0.9) * spot)[..., None] * tint
    top = max(float(np.percentile(rgb.mean(axis=2), 99)), 1e-6)
    return (rgb / top).astype(np.float32), (stars / top).astype(np.float32)


def haze(r, h, w):
    """Himmel ohne Milchstraße, mittlere Helligkeit etwa 1: Verlauf, Lichtglocken, Airglow, Mondlicht, Polarlicht."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    base = colour(r, 0.2) * (1 + r.normal(0, 0.25) * (u - 0.5) + r.normal(0, 0.25) * (v - 0.5))[..., None]
    if r.random() < 0.7:  # Dunst zum Horizont
        base = base + (r.uniform(0, 2.5) * np.clip(v, 0, 1) ** r.uniform(1.5, 6))[..., None] * colour(r, 0.3)
    for _ in range(int(r.integers(0, 4))):  # Lichtglocken von Orten
        cx, cy = r.uniform(-0.2, 1.2), r.uniform(0.6, 1.2)
        a, b = r.uniform(0.08, 0.6), r.uniform(0.05, 0.5)
        tint = colour(r, 0.15) * np.float32([1.25, 1, 0.7]) ** r.uniform(-0.3, 2)
        base = base + (r.uniform(0.1, 2.5) * np.exp(-((u - cx) / a) ** 2 - np.abs((v - cy) / b) ** r.uniform(1, 2)))[..., None] * tint
    if r.random() < 0.45:  # Airglow: breite, wellige, grüne oder rote Bänder
        tilt = r.normal(0, 0.5)
        wave = v + tilt * u + 0.05 * fractal(r, h, w, r.uniform(0.2, 0.8) * w, 3)
        bands = 0.5 + 0.5 * np.sin(2 * np.pi * wave * r.uniform(0.7, 7) + r.uniform(0, 6))
        patch = np.clip(0.5 + 0.5 * fractal(r, h, w, r.uniform(0.3, 1) * w, 3), 0, None)
        tint = np.float32([0.5, 1.3, 0.5]) if r.random() < 0.6 else np.float32([1.5, 0.6, 0.5])
        base = base + (r.uniform(0.05, 0.6) * bands * patch)[..., None] * tint
    if r.random() < 0.2:  # Mond oder Zodiakallicht: glatter breiter Schein, auch als Kegel
        cx, cy, a = r.uniform(-0.2, 1.2), r.uniform(-0.2, 1.1), r.uniform(0.1, 0.7)
        lean = r.normal(0, 0.6)
        base = base + (r.uniform(0.2, 2) * np.exp(-((u - cx - lean * (v - cy)) / (a * r.uniform(0.2, 1))) ** 2 - ((v - cy) / a) ** 2))[..., None] * colour(r, 0.12)
    if r.random() < 0.06:  # Polarlicht
        c = r.uniform(0.2, 0.8) + 0.12 * fractal(r, 1, w, 0.4 * w, 4)
        curtain = np.exp(-np.clip(c - v, 0, None) / r.uniform(0.05, 0.4)) * np.exp(-np.clip(v - c, 0, None) / 0.03)
        base = base + (r.uniform(0.3, 3) * curtain * np.exp(0.4 * fractal(r, 1, w, 0.03 * w, 3)))[..., None] * np.float32([0.4, 1.4, 0.6])
    return base.astype(np.float32)


REAL = {"skies": [], "ground": [], "ways": []}


def real_sky(r, h, w):
    """Echter Himmel einer Tag- oder Dämmerungsaufnahme, eingefärbt wie nachts angestrahlte Wolken; Median 1."""
    import masken_echt
    pano = masken_echt.load(REAL["skies"][r.integers(len(REAL["skies"]))])
    sky = masken_echt.view(pano, r.uniform(0, 360), r.uniform(28, 65), r.uniform(50, 105), h, w)
    level = np.maximum(np.median(sky, axis=(0, 1)), 1e-6)
    sky = np.clip(sky / level, 0.02, 6)  # die Sonne darf nicht alles überstrahlen
    grey = sky.mean(axis=2, keepdims=True)
    sky = grey + (sky - grey) * r.uniform(0, 0.8)
    return (sky ** r.uniform(0.35, 1.3) * colour(r, 0.2)).astype(np.float32)


def drawn_way(r, h, w):
    """Milchstraßen-Vorlage (ambientCG, CC0) in beliebiger Lage: (Licht, Sterndichte) wie milky_way()."""
    import masken_echt
    pano = masken_echt.load(REAL["ways"][r.integers(len(REAL["ways"]))])
    for _ in range(3):
        pano = cv2.medianBlur(pano, 5)
    n = int(np.hypot(h, w)) + 4
    cut = masken_echt.view(pano, 180 + r.uniform(-60, 60), r.uniform(5, 50), r.uniform(45, 115), n, n)
    turn = cv2.getRotationMatrix2D((n / 2, n / 2), r.uniform(0, 360), 1)
    turn[:, 2] += (w - n) / 2, (h - n) / 2
    cut = cv2.warpAffine(cut, turn, (w, h), borderMode=cv2.BORDER_REFLECT)
    light = np.clip(cut - np.percentile(pano[:512:4, ::4], 12, axis=(0, 1)), 0, None)
    light = cv2.GaussianBlur(light, (0, 0), 1.2) ** r.uniform(0.8, 1.2) * colour(r, 0.08)
    light /= max(float(np.percentile(light.mean(axis=2), 99)), 1e-6)
    return light.astype(np.float32), light.mean(axis=2).astype(np.float32)


def scene(seed):
    r = np.random.default_rng(seed)
    long, other = galaxy.LONG * galaxy.FINE, int(r.choice([704, 704, 704, 800, 592]))
    h, w = (other, long) if r.random() < 0.72 else (long, other)
    # berechnet wird in halber Größe, Sterne und Rauschen in voller
    a, b = h // 2, w // 2
    way, dense = drawn_way(r, a, b) if REAL["ways"] and r.random() < 0.3 else milky_way(r, a, b)
    back = haze(r, a, b)
    if REAL["skies"] and r.random() < 0.6:  # echte Wolken, allein oder über berechnetem Dunst
        back = real_sky(r, a, b) * (back / np.median(back) if r.random() < 0.5 else 1)
    present = r.random() < 0.8
    way = way * (np.exp(r.uniform(np.log(0.04), np.log(1.6))) * float(np.median(back)) if present else 0)
    dense = dense * present
    if r.random() < 0.35:  # die Lichtverschmutzung wurde vorher teilweise abgezogen
        v, u = np.mgrid[0:a, 0:b].astype(np.float32)
        smooth = cv2.GaussianBlur(back, (0, 0), 0.12 * max(a, b))
        back = back - r.uniform(0.3, 0.9) * (smooth - 0.15 * np.median(smooth, axis=(0, 1)))
        back = np.maximum(back, 0.02)
    veil = 0
    if r.random() < 0.45:  # Wolken und Schleier: leuchten selbst und verdecken, was dahinter liegt
        f = fractal(r, a, b, r.uniform(0.08, 0.7) * b, 6, r.uniform(0.45, 0.65))
        if r.random() < 0.5:
            q = r.uniform(2, 6)
            f = cv2.resize(f[:, :max(8, int(b / q))], (b, a), interpolation=cv2.INTER_CUBIC)
        veil = np.clip((f - r.uniform(-1, 1.5)) * r.uniform(0.2, 1), 0, 1) * r.uniform(0.2, 1)
        tint = colour(r, 0.15) * np.float32([1.2, 1, 0.75]) ** r.uniform(-0.3, 1.5)
        glow = float(np.median(back)) * np.exp(r.uniform(-1.2, 1.3)) * tint
        near = 0.4 + 0.6 * np.linspace(0, 1, a, dtype=np.float32)[:, None] ** 2
        back = back * (1 - 0.7 * veil[..., None]) + (veil * near)[..., None] * glow
        way = way * (1 - veil[..., None])
    yy, xx = np.mgrid[0:a, 0:b].astype(np.float32)
    drop = 1 - r.uniform(0, 0.55) * (((xx / b - 0.5) ** 2 + (yy / a - 0.5) ** 2) * 2) ** r.uniform(1, 2)
    way, back = way * drop[..., None], back * drop[..., None]

    big = [cv2.resize(q.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) for q in (way, back, dense)]
    img = big[0] + big[1]
    level = float(np.median(img))
    # Sterne: überall einige, in der Milchstraße viel mehr
    seen = (1 - cv2.resize(np.float32(veil), (w, h)) if np.ndim(veil) else 1) * (0.15 + r.uniform(0.3, 3) * big[2])
    for count, bright in ((r.uniform(2e-3, 3e-2), 0.15), (r.uniform(2e-4, 3e-3), 1.0), (r.uniform(2e-5, 3e-4), 8.0)):
        hit = r.random((h, w), np.float32) < count * seen
        dots = np.zeros((h, w), np.float32)
        dots[hit] = level * bright * r.exponential(1, int(hit.sum())) * r.uniform(0.5, 2)
        img = img + cv2.GaussianBlur(dots, (0, 0), 0.8)[..., None] * 3
    img = img + r.normal(0, level * np.exp(r.uniform(np.log(0.003), np.log(0.08))), (h, w, 3)).astype(np.float32)

    mask = np.ones((h, w), np.float32)
    if r.random() < 0.75:
        line = h * (r.uniform(0.45, 1.0) + 0.05 * fractal(r, 1, w, r.uniform(60, 500), 6)[0])
        if r.random() < 0.4:  # Baumwipfel
            line = line - np.abs(fractal(r, 1, w, 25, 4)[0]) * r.uniform(5, 60)
        ground = np.arange(h)[:, None] > line[None]
        soil = level * np.exp(r.uniform(-3, 1)) * np.exp(0.5 * fractal(r, h, w, 60))[..., None] * colour(r, 0.2)
        clean_sky = img
        img = np.where(ground[..., None], soil, img)
        err = int(r.integers(-6, 7))
        if REAL["ground"] and r.random() < 0.7:  # echter Horizont mit Bäumen und Häusern
            with np.load(REAL["ground"][r.integers(len(REAL["ground"]))]) as f:
                share = f["sky"].astype(np.float32) / 255
                real = f["img"].astype(np.float32)
            turned = int(r.choice([-1, 1]))
            share, real = share[:, ::turned].copy(), real[:, ::turned].copy()
            share = cv2.resize(share, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
            soil = level * np.exp(r.uniform(-3, 0.5)) * cv2.resize(real, (w, h)) / max(float(np.median(real)), 1e-6)
            img, ground = clean_sky * share + soil * (1 - share), share[..., 0] < 0.5
        g = ground.astype(np.uint8)
        g = (cv2.dilate if err > 0 else cv2.erode)(g, np.ones((abs(err) + 1,) * 2, np.uint8))
        mask = 1 - g.astype(np.float32)
    got = galaxy.features(img.astype(np.float32), mask)
    if got is None:
        return scene(seed + 10 ** 7)
    x, small, level = got
    truth = cv2.resize(big[0], (x.shape[2], x.shape[1]), interpolation=cv2.INTER_AREA) / level
    return x, small / level, truth


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    cv2.setNumThreads(1)
    if len(sys.argv) > 5:
        import glob
        names = sorted(glob.glob(sys.argv[4] + "/*.jpg"))
        # Nächte bleiben draußen: Dort wäre die Milchstraße im Hintergrund, und sie dienen als Praxistest
        REAL["skies"] = [p for p in names if ("puresky" in p or "Sky" in os.path.basename(p)) and not any(
            k in p for k in ("night", "Night", "moon", "kloppenheim_0"))]
        REAL["ways"] = [p for p in names if any(k in p for k in ("NightSkyHDRI008", "NightSkyHDRI012"))]
        REAL["ground"] = sorted(glob.glob(sys.argv[5] + "/*.npz"))
    for i in range(int(sys.argv[2]), int(sys.argv[3])):
        x, small, truth = (q.astype(np.float16) for q in scene(i))
        np.savez_compressed(os.path.join(sys.argv[1], f"{i:07d}.npz"), x=x, small=small, truth=truth)

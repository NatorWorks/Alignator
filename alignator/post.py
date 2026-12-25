"""Nachbearbeitung auf dem linearen Ergebnis."""
import cv2
import numpy as np

from . import galaxy


# So weit dürfen Werte unter null liegen: Rauschen um Schwarz und Farben außerhalb von sRGB
LOW = -0.024


def _clip(img):
    return np.clip(img, LOW, 1).astype(np.float32)


def _small_sky(img, mask, longest=360):
    """Verkleinerter Himmel ohne Sterne: (Bild, brauchbare Pixel)."""
    h, w = img.shape[:2]
    f = max(1, int(np.ceil(max(h, w) / longest)))
    size = (max(8, w // f), max(8, h // f))
    k = 2 if f >= 4 else 1  # erst auf doppelte Größe, dann Sterne ausfiltern
    small = cv2.resize(img, (size[0] * k, size[1] * k), interpolation=cv2.INTER_AREA)
    for _ in range(2):
        small = cv2.medianBlur(small, 5)
    small = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
    # nur Flächen, die ganz im Himmel liegen; Rand weg, dort fehlen oft Aufnahmen
    ok = cv2.resize(mask, size, interpolation=cv2.INTER_AREA) > 0.98
    ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=1) > 0
    return small, ok


def _basis(u, v, telescope):
    """Formen, die Dunst, Mondlicht und Randabfall haben, ein Milchstraßenband aber nicht."""
    terms = [np.ones_like(u), u, v, u * u, u * v, v * v]
    if not telescope:  # Dunstglocke: wird zum Horizont hin immer steiler
        terms += [v ** 3, v ** 4, u * v * v]
    return terms


def sky_background(img, mask, telescope=False):
    """Glatter Himmelshintergrund ohne Sterne, Milchstraße und Nebel; None, wenn zu wenig Himmel.

    Angepasst wird die untere Hülle: was heller ist als seine Umgebung, gehört zum Motiv und zählt
    kaum. Alle Farben benutzen dieselben Gewichte, damit die Milchstraße ihre Farbe behält.
    """
    small, ok = _small_sky(img, mask)
    if ok.sum() < 200:
        return None
    h, w = ok.shape
    vv, uu = np.mgrid[0:h, 0:w]
    u, v = (uu + 0.5) / w * 2 - 1, (vv + 0.5) / h * 2 - 1
    A = np.stack(_basis(u[ok], v[ok], telescope), axis=1)
    y = small[ok].astype(np.float64)
    lum = y.mean(axis=1)
    ridge = 1e-6 * len(A) * np.eye(A.shape[1])
    weight = np.ones(len(A))

    def settle(change, rounds):
        nonlocal weight
        for _ in range(rounds):
            B = A * weight[:, None]
            new = change(lum - A @ np.linalg.solve(A.T @ B + ridge, B.T @ lum))
            done = np.abs(new - weight).mean() < 1e-5
            weight = 0.5 * (weight + new)
            if done:
                break

    # erst eine Aufgabe mit eindeutiger Lösung, dann von dort aus helle Gebiete ganz ausnehmen
    settle(lambda r: np.where(r > 0, 0.01, 1.0), 80)

    def without_bright(r):
        s = 1.4826 * np.median(-r[r < 0]) + 1e-9 if (r < 0).any() else 1e-9
        return np.where(r > 0, 0.04 / (1 + (r / (3 * s)) ** 2), 1.0)

    settle(without_bright, 40)
    B = A * weight[:, None]
    coef = np.linalg.solve(A.T @ B + ridge, B.T @ y)
    level = np.stack(_basis(u.astype(np.float32), v.astype(np.float32), telescope), axis=2) @ coef
    # außerhalb des gemessenen Himmels (Boden) nicht ins Uferlose laufen
    fit = A @ coef
    level = np.clip(level, np.maximum(fit.min(axis=0), 0), fit.max(axis=0)).astype(np.float32)
    return cv2.resize(level, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def _wide_blur(a, sigma):
    """Gauß-Filter; breite rechnen verkleinert und sind dadurch schnell."""
    k = max(1, int(sigma // 6))
    if k == 1:
        return cv2.GaussianBlur(a, (0, 0), sigma)
    small = cv2.resize(a, (max(4, a.shape[1] // k), max(4, a.shape[0] // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, a.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def sky_share(img, mask, bg):
    """Wie viel Himmel in jedem Pixel steckt, für Helligkeitsänderungen am Himmel.

    Im Inneren gilt die Maske. Beiderseits ihrer Kante entscheidet zusätzlich das Bild: ein Pixel, das
    so hell wie der Himmel daneben ist, wird wie Himmel behandelt, ein dunkler Ast wie Boden. Kleine
    Fehler der Maske werden so nicht als Saum sichtbar.
    """
    h, w = mask.shape
    reach = max(4, round(max(h, w) / 100))
    f = max(1, reach // 4)
    size = (max(8, w // f), max(8, h // f))
    small = cv2.resize(img.mean(axis=2), size, interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    k = 2 * max(1, reach // f) + 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    sure_sky, sure_soil = (cv2.erode(x, disc) > 0.95 for x in (m, 1 - m))

    def spread(sel, fallback):  # mittlere Helligkeit des sicheren Gebiets, bis über die Kante hinaus
        weight = cv2.GaussianBlur(sel.astype(np.float32), (0, 0), k)
        value = cv2.GaussianBlur(np.where(sel, small, 0).astype(np.float32), (0, 0), k)
        return np.where(weight > 1e-3, value / np.maximum(weight, 1e-3), fallback)

    level = cv2.resize(bg.mean(axis=2), size, interpolation=cv2.INTER_AREA)
    above, below = spread(sure_sky, level), spread(sure_soil, 0.2 * level)
    zone = (~sure_sky & ~sure_soil).astype(np.float32)
    # nur wo sich Himmel und Boden in der Helligkeit klar unterscheiden, zählt das Bild
    clear = _smoothstep((above - below) / np.maximum(above, 1e-6) / 0.5 - 0.4) * cv2.GaussianBlur(zone, (0, 0), 1)
    up = [cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) for x in (above, below, clear)]
    fine = cv2.GaussianBlur(img.mean(axis=2), (0, 0), 0.8)
    seen = np.clip((fine - up[1]) / np.maximum(up[0] - up[1], 1e-6), 0, 1)
    seen = _smoothstep(seen * 1.25 - 0.1)
    return (mask * (1 - up[2]) + seen * up[2]).astype(np.float32)


def reduce_light_pollution(img, mask, mode="uneven", strength=0.5, protect=False):
    bg = sky_background(img, mask, mode == "deepsky")
    if bg is None:
        return img
    # ein neutraler Sockel bleibt, damit der Himmel nicht abgeschnitten wird
    pedestal = 0.15 * float(np.median(bg[mask > 0.9]))
    sub = np.clip(bg - pedestal, 0, None) * strength
    if protect:  # dunkle Bereiche (Vordergrund) kaum verändern
        ref = np.maximum(bg.mean(axis=2), 1e-6)
        sub = sub * np.clip((img.mean(axis=2) / ref - 0.35) / 0.5, 0, 1)[:, :, None]
    return _clip(img - sub * sky_share(img, mask, bg)[:, :, None])


TRUST = 0.05, 0.6  # Verhältnis der KI-Schätzung zum Überschuss: ab hier, volle Wirkung nach dieser Spanne
GAIN, DETAIL = 3.1, 2.0  # Verstärkung von Milchstraße und ihren Strukturen bei voller Stärke


def _under_edges(value, m, sigmas):
    """Setzt ein nur im Himmel (m) bekanntes Feld glatt unter Äste und Horizont fort."""
    out, known = np.zeros_like(value), np.zeros(m.shape, np.float32)
    for sigma in sigmas:
        weight = _wide_blur(m, sigma)
        near = _wide_blur(value * m[:, :, None], sigma) / np.maximum(weight, 1e-4)[:, :, None]
        take = (1 - known) * _smoothstep(weight / 0.5)
        out += near * take[:, :, None]
        known += take
    return out


def _horizon_fade(m, least):
    """Auslauf zum Horizont: nur große Landmassen zählen, einzelne Bäume und Masten nicht."""
    longest = max(m.shape)
    k = max(3, round(longest / 25)) | 1
    land = cv2.morphologyEx((m < 0.5).astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), borderValue=1)
    if not land.any():
        return np.ones(m.shape, np.float32)
    far = cv2.distanceTransform(1 - land, cv2.DIST_L2, 5) / (0.16 * longest)
    return _wide_blur((least + (1 - least) * _smoothstep(far)).astype(np.float32), 0.02 * longest)


def enhance_milky_way(img, mask, strength=0.35, use_ai=True, log=lambda text: None):
    """Hebt das Licht von Milchstraße und Nebeln an und macht ihre Staubbänder deutlicher.

    Eine KI (galaxy.py) bestimmt, welcher Anteil des Himmelslichts Milchstraße ist; Wolken, Dunst, Airglow
    und Lichtglocken bleiben außen vor. Verstärkt wird nur gemessenes, geglättetes Licht. Sterne, Boden und
    Rauschen bleiben, wie sie sind; erfunden wird nichts. Ohne KI gilt als Milchstraße, was über dem glatten
    Himmelshintergrund liegt, und die Wirkung ist schwächer.
    """
    bg = sky_background(img, mask)
    if bg is None or strength <= 0:
        return img
    h, w = img.shape[:2]
    f = max(1, round(max(h, w) / 1200))
    size = (max(8, w // f), max(8, h // f))
    m = cv2.resize(mask, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    m = cv2.erode(m, np.ones((3, 3), np.uint8), borderValue=1)
    if not (m > 0.9).any():
        return img
    found = galaxy.share(img, mask) if use_ai else None
    small = cv2.resize(img if found else img - bg, size, interpolation=cv2.INTER_AREA)
    for _ in range(3):  # Sterne heraus
        small = cv2.medianBlur(small, 5)
    level = np.maximum(cv2.resize(bg, size, interpolation=cv2.INTER_AREA).mean(axis=2, keepdims=True), 1e-6)
    if found:
        part, _, middle = found
        level = np.maximum(level, 0.3 * middle)
        extra = np.clip(small, 0, None) * np.clip(cv2.resize(part, size, interpolation=cv2.INTER_CUBIC), 0, 1)
        # Wo die KI sicher ist, zählt zusätzlich alles, was über dem glatten Hintergrund liegt: Die KI schätzt
        # die Menge eher zu vorsichtig. Wo sie kaum Milchstraße sieht (Wolken, Airglow), gilt nur ihr Urteil
        above = np.clip(small - cv2.resize(bg, size, interpolation=cv2.INTER_AREA), 0, None)
        near = 0.017 * max(size)
        sure = _wide_blur(extra.mean(axis=2) * m, near) / (_wide_blur(above.mean(axis=2) * m, near) + 1e-7)
        sure = _smoothstep((sure - TRUST[0]) / TRUST[1])[:, :, None]
        mine, over = (q.mean(axis=2, keepdims=True) for q in (extra, above))
        # Farbe vom Überschuss der Umgebung, damit das Band nicht den Farbstich des Himmels annimmt
        around = _wide_blur(above * m[:, :, None], near)
        grey = around.mean(axis=2, keepdims=True)
        tint = np.where(grey > 0.01 * level, np.clip(around / np.maximum(grey, 1e-7), 0.4, 1.8), 1)
        extra = sure * np.maximum(over, mine) * tint + (1 - sure) * extra
        extra = _under_edges(extra, m, (2, 5, 12, 40, 120))
        # Rote oder grüne Scheine von Lampen sind keine Milchstraße
        wide = _wide_blur(extra, 2 * near)
        lum = np.maximum(wide.mean(axis=2, keepdims=True), 1e-7)
        colour = wide / lum
        plausible = _wide_blur((_smoothstep((colour.min(axis=2) - 0.3) / 0.3)
                                * _smoothstep((2.0 - colour.max(axis=2)) / 0.4)).astype(np.float32), near)[:, :, None]
        # Schwaches Licht hat keine verlässliche eigene Farbe: Es bekommt die mittlere der ganzen Milchstraße
        usual = (extra * m[:, :, None]).sum(axis=(0, 1))
        usual = np.clip(usual / max(float(usual.mean()), 1e-7), 0.6, 1.5)
        own = _smoothstep((lum / level - 0.05) / 0.2)
        extra = own * extra + (1 - own) * extra.mean(axis=2, keepdims=True) * usual
        lum = extra.mean(axis=2, keepdims=True)
        seen = float(np.percentile((lum / level)[:, :, 0][m > 0.9], 98))
        if seen < 0.02:
            log("Milchstraße hervorheben: In diesem Himmel ist keine Milchstraße zu erkennen.")
            return img
        log(f"Milchstraße hervorheben: Die KI hat sie erkannt, bis zu {100 * seen:.0f} % der Himmelshelligkeit.")
        extra *= _smoothstep(lum / level / 0.04)
        # Staubbänder und Sternwolken: Abweichung von der Umgebung zusätzlich betonen
        detail = extra - _wide_blur(extra, 0.025 * max(size))
        extra = (GAIN * extra + DETAIL * detail) / (1 + 0.5 * lum / level)
        extra *= _horizon_fade(m, 0.4)[:, :, None] * plausible
    else:
        # Nur Himmel mittelt mit. In mehreren Stufen, damit das Feld glatt unter Äste und Horizont weiterläuft
        extra = _under_edges(small, m, (4, 12, 40, 120))
        lum = extra.mean(axis=2, keepdims=True)
        below = lum[:, :, 0][(m > 0.9) & (lum[:, :, 0] < 0)]
        soft = 1.4826 * float(np.median(-below)) + 1e-7 if len(below) else 1e-7
        extra *= _smoothstep(lum / (4 * soft))  # Helligkeit entscheidet, die Farbe bleibt erhalten
        extra *= 1.6 / (1 + np.maximum(lum, 0) / level)  # helle Stellen nicht überziehen
        extra *= _horizon_fade(m, 0.25)[:, :, None]
    extra = cv2.resize(extra.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return _clip(img + np.float32(strength) * extra * sky_share(img, mask, bg)[:, :, None])


def neutralize_background(img, mask):
    """Entfernt Farbstiche des Himmelshintergrunds."""
    sel = mask[::4, ::4] > 0.9
    if not sel.any():
        return img
    med = np.median(img[::4, ::4][sel], axis=0)
    return _clip(img - (med - med.min()) * mask[:, :, None])


def enhance_stars(img, mask, strength=0.5):
    lum = img.mean(axis=2).astype(np.float32)
    local = cv2.morphologyEx(lum, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    star = np.clip(lum - cv2.GaussianBlur(local, (0, 0), 4), 0, None)
    s = 1.4826 * np.median(star[::5, ::5]) + 1e-6
    star = np.clip(star - 2 * s, 0, None)
    gain = 1 + 2.5 * strength * (star / np.maximum(lum, 1e-6)) * mask
    return _clip(img * gain[:, :, None])


def denoise_color(img):
    """Glättet nur das Farbrauschen, die Helligkeit bleibt scharf."""
    ycc = cv2.cvtColor(np.sqrt(np.clip(img, 0, 1)), cv2.COLOR_RGB2YCrCb)
    for c in (1, 2):
        ycc[:, :, c] = cv2.GaussianBlur(ycc[:, :, c], (0, 0), 2.0)
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1) ** 2


def auto_brightness(img, target=0.12, max_gain=8.0):
    """Hebt dunkle Ergebnisse linear an, ohne die Lichter abzuschneiden."""
    lum = img[::4, ::4].max(axis=2)
    high = float(np.percentile(lum, 99.7))
    med = float(np.median(lum))
    gain = min(target / max(med, 1e-5), 0.95 / max(high, 1e-5), max_gain)
    return _clip(img * max(gain, 1.0))


def hdr_stretch(img, strength=4.0):
    """Farbtreue asinh-Streckung: hebt Schatten, hält Sternfarben."""
    lum = np.maximum(img.max(axis=2), 1e-7)
    new = np.arcsinh(strength * lum) / np.arcsinh(strength)
    return np.clip(img * (new / lum)[:, :, None], 0, 1).astype(np.float32)


def bin2(img):
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    return cv2.resize(img[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA)

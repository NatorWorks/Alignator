"""Himmelsmasken: komplett, Grenzlinie, gemalt oder automatisch. 1 = Himmel, 0 = Boden."""
import sys

import cv2
import numpy as np

from . import ai, learning
from .imageio import imread


def boundary_mask(points, size, gradient=0.0):
    """points: [(x, y)] relativ (0..1), Himmel liegt oberhalb der Linie."""
    w, h = size
    pts = sorted(points)
    xs = np.array([p[0] for p in pts]) * (w - 1)
    ys = np.array([p[1] for p in pts]) * (h - 1)
    line = np.interp(np.arange(w), xs, ys).astype(np.float32)
    band = max(1.0, gradient * h)
    yy = np.arange(h, dtype=np.float32)[:, None]
    return np.clip((line[None, :] + band / 2 - yy) / band, 0, 1).astype(np.float32)


def load_mask(path, size):
    m = imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError("Maske nicht lesbar: " + path)
    return cv2.resize(m, size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0


def classic_mask(img, stars):
    """Schätzt den Himmel aus der Verteilung der Sterne und verfeinert mit GrabCut."""
    h, w = img.shape[:2]
    if len(stars) < 15:
        return np.ones((h, w), np.float32)
    s = min(1.0, 500 / max(h, w))
    sw, sh = int(w * s), int(h * s)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    view = (np.power(np.clip(small / max(np.percentile(small, 99.5), 1e-4), 0, 1), 0.45)
            * 255).astype(np.uint8)
    # tiefster Stern je Spaltenstreifen = vorläufiger Horizont
    bins = 16
    pts = stars[:, :2] * s
    low = np.full(bins, np.nan)
    for b in range(bins):
        sel = (pts[:, 0] >= b * sw / bins) & (pts[:, 0] < (b + 1) * sw / bins)
        if sel.sum() >= 2:
            low[b] = np.percentile(pts[sel, 1], 97)
    if np.all(np.isnan(low)):
        return np.ones((h, w), np.float32)
    good = ~np.isnan(low)
    low = np.interp(np.arange(bins), np.nonzero(good)[0], low[good])
    line = np.interp(np.arange(sw), (np.arange(bins) + 0.5) * sw / bins, low)
    if line.min() > 0.9 * sh:
        return np.ones((h, w), np.float32)
    yy = np.arange(sh)[:, None]
    m = np.where(yy < line, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    m[yy < line - 0.12 * sh] = cv2.GC_FGD
    m[yy > line + 0.15 * sh] = cv2.GC_BGD
    if (m == cv2.GC_BGD).any() and (m == cv2.GC_FGD).any():
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.setRNGSeed(1)
        cv2.grabCut(cv2.GaussianBlur(view, (0, 0), 1.5), m, None, bgd, fgd, 4,
                    cv2.GC_INIT_WITH_MASK)
    sky = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    sky = cv2.morphologyEx(sky, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    out = cv2.resize(sky.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return out


def guided_filter(guide, src, radius, eps):
    """Kantenerhaltendes Glätten: die Maske folgt den Kanten des Bildes (Bäume, Berge)."""
    def mean(a):
        return cv2.boxFilter(a, -1, (2 * radius + 1,) * 2)

    mg, ms = mean(guide), mean(src)
    a = (mean(guide * src) - mg * ms) / (mean(guide * guide) - mg * mg + eps)
    return mean(a) * guide + mean(ms - a * mg)


def motion_evidence(base, others):
    """+1: bewegt sich wie der Himmel, -1: steht fest (Boden), 0: keine Aussage.

    base: Graubild; others: [(unverschoben, nach Sternen ausgerichtet)].
    """
    static = np.zeros(base.shape, np.float32)
    moved = np.zeros(base.shape, np.float32)

    def edges(a):  # Differenz-of-Gaussians: unabhängig vom Helligkeitsverlauf
        return cv2.GaussianBlur(a, (0, 0), 1) - cv2.GaussianBlur(a, (0, 0), 4)

    ref = edges(base)
    for raw, aligned in others:
        static += np.abs(edges(raw) - ref)
        moved += np.abs(edges(aligned) - ref)
    sigma = max(3.0, 0.008 * max(base.shape))
    static = cv2.GaussianBlur(static, (0, 0), sigma)
    moved = cv2.GaussianBlur(moved, (0, 0), sigma)
    diff = static - moved
    noise = 1.4826 * np.median(np.abs(diff - np.median(diff))) + 1e-7
    certainty = np.clip((np.abs(diff) - 2 * noise) / (4 * noise), 0, 1)
    return (np.sign(diff) * certainty).astype(np.float32)


def _clean(binary):
    """Kleine Inseln entfernen: 'Himmel' muss groß sein, Löcher im Himmel werden gefüllt."""
    for value, limit in ((1, 0.01), (0, 0.002)):
        n, labels, stats, _ = cv2.connectedComponentsWithStats((binary == value).astype(np.uint8), 8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            touches = y == 0 if value == 1 else y + h == binary.shape[0]
            if area < limit * binary.size and not touches:
                binary[labels == i] = 1 - value
    return binary


def _only_thick(new, old, reach):
    """Übernimmt von 'new' nur Änderungen, die breiter sind als der Weg der Sterne.

    Beim Ausrichten wandert der Horizont mit. Entlang jeder festen Kante sieht der Himmel deshalb so
    weit wie die Sterne gewandert sind fälschlich nach Boden aus; solche Säume bleiben unverändert.
    """
    changed = (new != old).astype(np.uint8)
    if not changed.any():
        return new
    def distance(a, border):
        padded = cv2.copyMakeBorder(a, 1, 1, 1, 1, border, value=1)
        return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]

    limit = max(3.0, 0.75 * reach)
    core = distance(changed, cv2.BORDER_REPLICATE) > limit
    if not core.any():
        return old
    # dicke Gebiete wieder auf volle Größe bringen, dünne Ausläufer bleiben weg
    near = distance((~core).astype(np.uint8), cv2.BORDER_CONSTANT) <= 1.3 * limit
    return np.where((changed > 0) & near, new, old).astype(np.uint8)


def auto_mask(img, stars, use_ai=True, evidence=None, cache=None, reach=0.0):
    """Himmelsmaske aus KI, Sternverteilung und (optional) Bewegungsanalyse.

    reach: wie weit die Sterne zwischen den Aufnahmen gewandert sind, in Pixeln von img.
    """
    h, w = img.shape[:2]
    s = min(1.0, 1600 / max(h, w))
    sw, sh = int(w * s), int(h * s)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    scaled = stars.copy()
    if len(scaled):
        scaled[:, :2] *= s
    # KI und GrabCut sind teuer und hängen nur vom Bild ab: im zweiten Durchgang wiederverwenden
    cache = {} if cache is None else cache
    if "classic" not in cache:
        cache["ai"] = ai.sky_probability(small) if use_ai else None
        cache["classic"] = classic_mask(small, scaled)
    p, classic = cache["ai"], cache["classic"]
    if p is None:
        p = classic
    elif classic.min() < 0.5:  # Sterne liefern eine Horizontschätzung: beide kombinieren
        p = 0.7 * p + 0.3 * classic
    binary = _clean((p > 0.5).astype(np.uint8))
    if evidence is not None:
        moving = np.clip(p + 0.6 * cv2.resize(evidence, (sw, sh)), 0, 1)
        blur = 2 * max(3.0, 0.008 * max(sw, sh))  # Unschärfe der Bewegungsanalyse
        binary = _clean(_only_thick(_clean((moving > 0.5).astype(np.uint8)), binary, reach * s + blur))
    # Kanten am Bild ausrichten
    guide = ai.stretch(small).astype(np.float32).mean(axis=2) / 255
    guide = cv2.GaussianBlur(guide, (0, 0), 0.8)
    refined = guided_filter(guide, binary.astype(np.float32), max(4, sh // 100), 2e-3)
    band = cv2.dilate(binary, np.ones((15, 15), np.uint8)) != cv2.erode(binary, np.ones((15, 15), np.uint8))
    out = np.where(band, np.clip((refined - 0.5) * 2.5 + 0.5, 0, 1), binary).astype(np.float32)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------- Genaue Maske mit mehreren KIs ----------
def _whole(t, a, b):
    """Das ganze Bild auf einmal, auch gespiegelt: gemittelt ruhiger."""
    size = (ai.TILE, ai.TILE)
    x = [cv2.resize(v, size, interpolation=cv2.INTER_AREA if max(v.shape) > ai.TILE else cv2.INTER_LINEAR) for v in (t, a, b, _offset(t, np.minimum(a, b)))]
    p = ai.foreground_net(*x)
    q = ai.foreground_net(*(v[:, ::-1] for v in x))[:, ::-1]
    return cv2.resize((p + q) / 2, a.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _zone(p, reach):
    """Streifen um alle Kanten der Maske und alle unsicheren Stellen."""
    k = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    b = (p > 0.5).astype(np.uint8)
    unsure = ((p > 0.08) & (p < 0.92)).astype(np.uint8)
    return (cv2.dilate(b, k) != cv2.erode(b, k)) | (cv2.dilate(unsure, np.ones((9, 9), np.uint8)) > 0)


def _tiles(t, p, broad, zone, check):
    """Zieht die Kanten in Kacheln nach; gerechnet wird nur, wo es Kanten gibt.

    Das Lupen-Netz bessert die bisherige Maske aus; die breite KI sagt ihm, in was für einer Gegend es ist.
    """
    h, w = p.shape
    n, step = ai.TILE, ai.TILE - 128
    ramp = np.minimum(np.arange(n) + 1, np.arange(n)[::-1] + 1) / 64.0
    window = np.clip(np.minimum.outer(ramp, ramp), 0.02, 1).astype(np.float32)
    off = _offset(t, p)
    total, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for y in range(0, max(1, h - 128), step):
        for x in range(0, max(1, w - 128), step):
            y0, x0 = max(0, min(y, h - n)), max(0, min(x, w - n))
            part = (slice(y0, y0 + n), slice(x0, x0 + n))
            if not zone[part].any():
                continue
            check()
            cut = [v[part] for v in (t, p, broad, off)]
            th, tw = cut[1].shape
            if (th, tw) != (n, n):  # Bild kleiner als eine Kachel
                cut = [cv2.copyMakeBorder(v, 0, n - th, 0, n - tw, cv2.BORDER_REFLECT_101) for v in cut]
            out = ai.foreground_net(*cut, net=ai.LENS)[:th, :tw]
            total[part] += out * window[:th, :tw]
            weight[part] += window[:th, :tw]
    return np.where(zone & (weight > 0), total / np.maximum(weight, 1e-6), p)


def _follow_edges(img, p):
    """Letzter Schritt in voller Größe: die Maske folgt den Helligkeitskanten."""
    guide = np.sqrt(np.clip(img.mean(axis=2), 0, None))
    guide = (guide / max(float(np.percentile(guide[::4, ::4], 99)), 1e-5)).astype(np.float32)
    radius = max(2, round(max(p.shape) / 1500))
    if sys.maxsize < 2 ** 32:  # 32 Bit: in Streifen, sonst reicht der Adressraum bei großen Bildern nicht
        fine, edge, step = np.empty_like(p), 2 * radius + 2, 512
        for y in range(0, len(p), step):
            a, b = max(0, y - edge), min(len(p), y + step + edge)
            fine[y:y + step] = guided_filter(guide[a:b], p[a:b], radius, 4e-4)[y - a:y - a + step]
        np.clip(fine, 0, 1, out=fine)
    else:
        fine = np.clip(guided_filter(guide, p, radius, 4e-4), 0, 1)
    return np.where(_zone(p, 2 * radius), np.clip((fine - 0.5) * 1.25 + 0.5, 0, 1), p).astype(np.float32)


def _decide(p, strength=2.2):
    """Unentschlossene Grautöne in Flächen Richtung 0 oder 1 schieben; echte Halbtöne an Kanten bleiben schmal."""
    q = np.clip(p, 1e-4, 1 - 1e-4)
    return (1 / (1 + ((1 - q) / q) ** strength)).astype(np.float32)


def _without_islands(t, p, differs, brighter, trust):
    """Bodenflecken, die frei im Himmel stehen, sind meist keine: Wolken, Lichthöfe, Sterne, Linsenreflexe.

    Als Boden bleiben sie nur mit deutlichem Kontrast und scharfem Rand, wie ihn Blätter oder Masten haben.
    """
    h, w = p.shape
    ground = (p <= 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ground, connectivity=8)
    if n < 2:
        return p
    where = labels.ravel()
    area = np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    mean, light, belief = (np.bincount(where, v.ravel(), n) / area for v in (differs, brighter, trust))
    # Randschärfe: Helligkeitssprung je Pixel am Umriss, gemessen am Kontrast des ganzen Flecks
    tone = cv2.GaussianBlur(t.mean(axis=2), (0, 0), 1)
    slope = np.hypot(cv2.Sobel(tone, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(tone, cv2.CV_32F, 0, 1) / 8)
    rim = ((ground > 0) & (cv2.erode(ground, np.ones((3, 3), np.uint8)) == 0)).ravel()
    edge = np.bincount(where[rim], slope.ravel()[rim], n) / np.maximum(np.bincount(where[rim], minlength=n), 1)
    soft = edge * max(1.0, max(h, w) / 1536) < 0.15 * mean
    x, y = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
    free = (x > 0) & (y > 0) & (x + stats[:, cv2.CC_STAT_WIDTH] < w) & (y + stats[:, cv2.CC_STAT_HEIGHT] < h)
    small = area < 0.002 * p.size
    drop = small & (((belief > 0.75) & (mean < 0.12)) | ((belief > np.where(free, 0.35, 0.6)) & (light > 0.04)))
    drop |= free & (area < 0.02 * p.size) & (belief > 0.35) & soft
    # Worin das Netz sicher ist, das bleibt, außer runden Scheiben: So sehen Linsenreflexe, Mond und Sterne aus
    wide, tall = np.maximum(stats[:, cv2.CC_STAT_WIDTH], 1), np.maximum(stats[:, cv2.CC_STAT_HEIGHT], 1)
    disc = (area > 0.6 * wide * tall) & (np.maximum(wide, tall) < 1.6 * np.minimum(wide, tall))
    drop &= disc | (np.bincount(where, p.ravel(), n) / area > 0.3)
    drop[0] = False
    return np.where(cv2.dilate(drop[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, np.maximum(p, 0.98), p).astype(np.float32)


LIMIT = 0.30  # so weit darf ein kleiner Himmelsfleck von der Farbe des Himmels daneben abweichen


def _blur(x, sigma):
    """Weichzeichnen mit großem Radius: verkleinert gerechnet, das Ergebnis ist praktisch dasselbe."""
    k = max(1, int(sigma // 4))
    if k == 1:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    size = (max(2, round(x.shape[1] / k)), max(2, round(x.shape[0] / k)))
    small = cv2.GaussianBlur(cv2.resize(x, size, interpolation=cv2.INTER_AREA), (0, 0), sigma / k, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, x.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def sky_offset(t, p):
    """Abweichung jeder Stelle von der Farbe des Himmels daneben (h×w×3).

    Die Himmelsfarbe wird aus den großen Himmelsflächen über das ganze Bild fortgesetzt, nahe Stellen zuerst.
    Ohne große Himmelsfläche gibt es keinen Vergleich: None.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8), connectivity=8)
    large = np.nonzero(stats[:, cv2.CC_STAT_AREA] > 0.01 * p.size)[0]
    large = large[large > 0]
    if not len(large):
        return None
    f = max(1, round(max(p.shape) / 384))
    size = (max(8, p.shape[1] // f), max(8, p.shape[0] // f))
    main = np.isin(labels, large).astype(np.float32)
    weight = cv2.resize(main, size, interpolation=cv2.INTER_AREA)
    seen = np.dstack([cv2.resize(t[:, :, i] * main, size, interpolation=cv2.INTER_AREA) for i in range(3)])  # sparsam
    value, total = np.zeros_like(seen), np.zeros(seen.shape[:2], np.float32)
    for sigma in (4, 16, 64, 200):
        share = _blur(weight, sigma)
        near = _blur(seen, sigma) / np.maximum(share, 1e-5)[:, :, None]
        take = (1 - total) * np.clip(share / 0.05, 0, 1)
        value += near * take[:, :, None]
        total += take
    return t - cv2.resize(value / np.maximum(total, 1e-5)[:, :, None], p.shape[::-1], interpolation=cv2.INTER_LINEAR)


def _offset(t, p):
    """Eingabe für das eigene Netz: ohne Vergleich überall null."""
    off = sky_offset(t, p)
    return np.zeros_like(t) if off is None else off


def _difference(t, p):
    """Größte Abweichung von der Himmelsfarbe und 'heller als der Himmel', oder None."""
    off = sky_offset(t, p)
    return None if off is None else (np.abs(off).max(axis=2), off.mean(axis=2))


def _without_specks(t, p, trust):
    """Kleine Himmelsflecken im Vordergrund bleiben nur, wenn sie wie der Himmel daneben aussehen.

    So bleibt der Himmel zwischen Ästen erhalten, helle Fenster und angeleuchtete Steine nicht.
    trust: Urteil der ersten Runde.
    """
    found = _difference(t, p)
    if found is None:
        return p
    differs, brighter = found
    n, labels, stats, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8), connectivity=8)
    if n > 2:
        count = np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
        mean = np.bincount(labels.ravel(), differs.ravel(), n) / count
        belief = np.bincount(labels.ravel(), trust.ravel(), n) / count
        light = np.bincount(labels.ravel(), brighter.ravel(), n) / count
        blown = np.bincount(labels.ravel(), (t.mean(axis=2) > 0.97).ravel(), n) / count  # überstrahlt: Fenster, Lampen
        drop = (mean > LIMIT) | ((blown > 0.5) & (light > 0.05) & (belief < 0.2))
        drop &= stats[:, cv2.CC_STAT_AREA] <= 0.01 * p.size
        drop[0] = False
        speck = drop[labels]
        keep = (labels > 0) & ~speck
        area = cv2.dilate(speck.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        p = np.where(area & ~keep, np.minimum(p, 0.02), p).astype(np.float32)
    return _without_islands(t, p, differs, brighter, trust)


def _surely_ground(broad, sharp):
    """Obergrenze für 'Himmel': Wo die breite und die scharfe KI ringsum sicher Boden sehen, bleibt es Boden."""
    k = 2 * max(1, round(0.006 * max(broad.shape))) + 1
    most = cv2.dilate(np.maximum(broad, sharp), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return np.clip((most - 0.02) / 0.25, 0, 1).astype(np.float32)


def _settle_patches(p, broad, first):
    """Ganze Flecken, bei denen der Blick auf das ganze Bild (first) dem Blick durch die Lupe (p) widerspricht.

    Eine Fahrzeug- oder Hauswand in Himmelsfarbe ist aus der Nähe nicht zu erkennen, im Überblick schon. Umgekehrt
    ist ein dunkles Staubband der Milchstraße Himmel, wenn die Lupe unsicher ist und der Überblick Himmel sieht.
    """
    sky_, out = p > 0.5, p
    for patch, enough in ((sky_ & (broad < 0.5), 0.02), (~sky_, 0.98)):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(patch.astype(np.uint8))
        area = np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
        near, wide, whole = (np.bincount(labels.ravel(), v.ravel(), n) / area for v in (p, broad, first))
        if enough < 0.5:
            share = area / p.size  # kleine Flecken sind im Überblick nicht zu beurteilen: Lücken zwischen Blättern
            wrong = (share > 4e-4) & (wide < 0.15) & (whole < 0.52 + 0.4 * np.clip(share / 0.012, 0, 1) * (share < 0.03))
        else:
            wrong = (wide > 0.45) & (whole > 0.5) & (near > 0.25 - 0.03 * (area > 0.004 * p.size)) & (area < 0.15 * p.size)
            wrong[0] = False
            k = 2 * round(max(p.shape) / 600) + 3
            thick = cv2.morphologyEx(patch.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
            thin = np.bincount(labels.ravel(), thick.ravel(), n) <= 0.3 * area
            lines = wrong & thin
            if lines.sum() < 600 or area[lines].sum() < 0.005 * p.size:
                wrong &= ~lines  # Gitter, Drähte und Zweige bleiben
            else:  # Hunderte Krümel im Himmel sind Staub und Bildrauschen, auch die weniger eindeutigen
                wrong |= thin & (wide > 0.4) & (whole > 0.15) & (near > 0.25)
        wrong[0] = False
        zone = cv2.dilate(wrong[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        zone &= wrong[labels] | ~patch  # Nachbarflecken derselben Art bleiben unberührt
        out = np.where(zone & (patch | ((p > 0.1) & (p < 0.9))), enough, out)
    return out.astype(np.float32)


def _below_horizon(t, p, broad, limit):
    """Unter dem Horizont gibt es keine Himmelslücken: Lichter, Wasser, dunkle Hügel und Boote sehen nur so aus.

    Der Horizont ist die tiefste Stelle der großen Himmelsflächen. Darunter gilt limit überall, darüber nur, wo
    die Farbe gar nicht zum Himmel passt. So bleiben die Lücken zwischen Ästen offen.
    """
    found = _difference(t, p)
    if found is None:
        return np.minimum(p, limit)
    h, w = p.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8))
    large = stats[:, cv2.CC_STAT_AREA] > 0.02 * p.size
    large[0] = False
    rows = np.nonzero((large[labels] & (broad > 0.15)).sum(axis=1) > 0.02 * w)[0]
    horizon = rows[-1] / h if len(rows) else 0.0
    under = np.clip((np.arange(h)[:, None] / h - horizon - 0.01) / 0.02, 0, 1)
    fits = np.clip((0.3 - 0.4 * under - found[0]) / 0.06, 0, 1)
    return np.minimum(p, np.maximum(limit, fits)).astype(np.float32)


def _sharpen(img, t, p, check, reach=24, trust=None, broad=None, limit=None, finest=3072):
    """Verfeinert eine Maske über mehrere Größen bis zur vollen Auflösung. trust: Urteil der ersten Runde.

    Kleine Bilder werden dafür bis zu zweifach vergrößert: Zweige und Drähte von ein, zwei Pixeln Breite trifft
    das Netz unter der Lupe deutlich besser.
    """
    h, w = img.shape[:2]
    start, first, sizes = p, p if trust is None else trust, []
    for longest in (1536, finest):
        s = min(2.0, longest / max(h, w))
        if not sizes or w * s > 1.14 * sizes[-1][0]:
            sizes.append((max(1, round(w * s)), max(1, round(h * s))))
    last, done = sizes[-1], sizes[-1][0]
    for size in sizes:
        small = np.clip(cv2.resize(t, size, interpolation=cv2.INTER_AREA if size[0] < w else cv2.INTER_CUBIC), 0, 1)
        p = cv2.resize(p, size, interpolation=cv2.INTER_LINEAR)
        wide = p if broad is None else cv2.resize(broad, size, interpolation=cv2.INTER_LINEAR)
        fine = _tiles(small, p, wide, _zone(p, reach), check)
        p = fine if size == last else 0.25 * p + 0.75 * fine  # am Ende zählt nur noch die genaueste Größe
        p = _without_specks(small, p, cv2.resize(first, size, interpolation=cv2.INTER_LINEAR))
    if limit is not None:
        broad, limit, first = (cv2.resize(v, last, interpolation=cv2.INTER_LINEAR) for v in (broad, limit, start))
        p = _below_horizon(small, _settle_patches(p, broad, first), broad, limit)
    p = np.clip((_decide(p, 2.2) - 0.03) / 0.94, 0, 1)  # Flächen ohne Grauschleier
    p = cv2.resize(p.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA if done > w else cv2.INTER_LINEAR)
    return p if done >= w else _follow_edges(img, p)  # sonst ist jede Kante schon in voller Größe beurteilt


def judgements(img):
    """Erste Runde in kleiner Größe: (aufgehelltes Bild, breite KI, scharfe KI, gemeinsames Urteil)."""
    h, w = img.shape[:2]
    s = min(1.0, 1024 / max(h, w))
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    sharp, broad = np.clip(ai.sky_probability(small), 0, 1), ai.broad_probability(small)
    t = ai.tone(small)
    first = _whole(t, sharp, broad)
    if sys.maxsize < 2 ** 32:
        ai.free()  # 32 Bit: nur 2 GB Adressraum, die Netze der ersten Runde werden nicht mehr gebraucht
    return t, broad, sharp, first


def fine_mask(img, evidence=None, cache=None, reach=0.0, check=lambda: None, rough=False):
    """Himmelsmaske aus vier KIs, dem Gelernten und (optional) der Sternbewegung, in voller Auflösung.

    Die Urteile stehen in cache; img darf danach ein anderes, rauschärmeres Bild derselben Szene sein.
    rough: nur die erste Runde, für den Anfang des Stapelns.
    """
    cache = {} if cache is None else cache
    if "team" not in cache:
        cache["team"] = judgements(img)
    t, broad, sharp, p = cache["team"]
    p = learning.adjust(t, broad, sharp, p)
    check()
    changed = np.zeros(p.shape, bool)
    if evidence is not None:  # große Gebiete, die sich anders bewegen als gedacht, werden umgedreht
        sh, sw = p.shape
        binary = _clean((p > 0.5).astype(np.uint8))
        moving = np.clip(p + 0.6 * cv2.resize(evidence, (sw, sh)), 0, 1)
        blur = 2 * max(3.0, 0.008 * max(sw, sh))
        corrected = _only_thick(_clean((moving > 0.5).astype(np.uint8)), binary, reach * sw / img.shape[1] + blur)
        changed = corrected != binary
        p = np.where(changed, cv2.GaussianBlur(corrected.astype(np.float32), (0, 0), 1), p).astype(np.float32)
    if rough:
        return cv2.resize(p, img.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    given = dict(trust=np.maximum(broad, changed * p), broad=broad,
                 limit=np.where(changed, 1, _surely_ground(broad, sharp)).astype(np.float32))
    t = ai.tone(img)
    if max(t.shape) > 3072:  # feiner wird nicht gerechnet
        t = cv2.resize(t, None, fx=3072 / max(t.shape), fy=3072 / max(t.shape), interpolation=cv2.INTER_AREA)
    try:
        return _sharpen(img, t, p, check, **given)
    except (MemoryError, cv2.error) as problem:
        if isinstance(problem, cv2.error) and problem.code != cv2.Error.StsNoMem:
            raise
    ai.free()  # Speicher reicht nicht: eine Stufe gröber statt abzubrechen
    return _sharpen(img, t, p, check, finest=1536, **given)


def refine_painted(img, mask, check=lambda: None):
    """Eine gemalte Maske an die wahren Kanten legen; Änderungen nur nahe an der gemalten Kante."""
    return _sharpen(img, ai.tone(img), mask, check, reach=10)

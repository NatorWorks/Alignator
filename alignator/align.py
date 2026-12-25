"""Sternerkennung und Ausrichtung (Dreiecksmuster + verfeinerte Verzeichnungskorrektur)."""
import cv2
import numpy as np


def gray_of(img):
    return cv2.transform(img, np.full((1, 3), 1 / 3, np.float32))


def detect_stars(img, mask=None, max_stars=800, sigma=5.0):
    """Liefert Array [x, y, Fluss, Halbwertsbreite], hellste zuerst."""
    gray = gray_of(img)
    h, w = gray.shape
    small = cv2.resize(gray, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA)
    sub = gray - cv2.resize(cv2.medianBlur(small, 5), (w, h), interpolation=cv2.INTER_LINEAR)
    smooth = cv2.GaussianBlur(sub, (0, 0), 1.2)
    sample = smooth[::5, ::5]
    noise = 1.4826 * float(np.median(np.abs(sample - np.median(sample)))) + 1e-6
    binary = (smooth > sigma * noise).astype(np.uint8)
    if mask is not None:
        binary &= (mask > 0.5).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    bw, bh, area = (stats[:, i] for i in (cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA))
    # Einzelpixel, Flächen, Striche (Flugzeuge) und Kanten aussortieren
    ok = (area >= 4) & (area <= 600) & (np.maximum(bw, bh) <= 2.2 * np.minimum(bw, bh) + 1)
    ok[0] = False
    where = cv2.findNonZero(binary)
    if where is None:
        return np.zeros((0, 4))
    xs, ys = where.reshape(-1, 2).T  # Form unterscheidet sich zwischen OpenCV 4 und 5
    lab = labels[ys, xs]
    sel = ok[lab]
    ys, xs, lab = ys[sel], xs[sel], lab[sel]
    if not len(lab):
        return np.zeros((0, 4))
    v = smooth[ys, xs].astype(np.float64)
    size = len(stats)
    flux = np.bincount(lab, v, size)
    ids = np.nonzero(flux > 0)[0]
    ids = ids[np.argsort(-flux[ids], kind="stable")[:max_stars]]
    cx = np.bincount(lab, v * xs, size)[ids] / flux[ids]
    cy = np.bincount(lab, v * ys, size)[ids] / flux[ids]
    return _refine(sub, cx, cy, flux[ids])


def _refine(sub, cx, cy, flux, radius=7):
    """Sternmitte mit mitwanderndem Gauß-Fenster (wie XWIN in SExtractor): auf < 0,1 Pixel genau."""
    h, w = sub.shape
    keep = (cx > radius + 2) & (cy > radius + 2) & (cx < w - radius - 3) & (cy < h - radius - 3)
    cx, cy, flux = cx[keep], cy[keep], flux[keep]
    if not len(cx):
        return np.zeros((0, 4))
    ix, iy = np.round(cx).astype(int), np.round(cy).astype(int)
    d = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(d, d, indexing="ij")
    patch = sub[iy[:, None, None] + yy, ix[:, None, None] + xx].astype(np.float64)
    peak = np.maximum(patch[:, radius - 1:radius + 2, radius - 1:radius + 2].max(axis=(1, 2)), 1e-9)
    near = (yy ** 2 + xx ** 2) <= radius ** 2
    fwhm = 2 * np.sqrt(((patch > peak[:, None, None] / 2) & near).sum(axis=(1, 2)) / np.pi)
    s2 = np.clip(np.median(fwhm) / 2.355, 1.0, 3.0) ** 2
    dx, dy = cx - ix, cy - iy
    for _ in range(8):
        ex, ey = xx - dx[:, None, None], yy - dy[:, None, None]
        g = np.exp(-(ex ** 2 + ey ** 2) / (2 * s2)) * patch
        total = np.maximum(g.sum(axis=(1, 2)), 1e-12)
        dx = np.clip(dx + 2 * (g * ex).sum(axis=(1, 2)) / total, -3, 3)
        dy = np.clip(dy + 2 * (g * ey).sum(axis=(1, 2)) / total, -3, 3)
    good = np.hypot(ix + dx - cx, iy + dy - cy) < 2.0
    return np.c_[ix + dx, iy + dy, flux, fwhm][good]


def _nearest(points, targets, limit):
    """Nächster Nachbar je Punkt, nur gegenseitige Paare: (ok, Index, Abstand)."""
    d = np.hypot(points[:, None, 0] - targets[None, :, 0], points[:, None, 1] - targets[None, :, 1])
    j = d.argmin(axis=1)
    rows = np.arange(len(points))
    dist = d[rows, j]
    return (dist < limit) & (d.argmin(axis=0)[j] == rows), j, dist


def _triangles(pts, neighbours=7):
    """Ähnlichkeitsinvariante Merkmale aller Dreiecke aus jeweils nahen Sternen."""
    k = min(neighbours, len(pts))
    if k < 3:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    d = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1))
    near = np.argsort(d, axis=1, kind="stable")[:, :k]
    a, b, c = np.array([(i, j, m) for i in range(k) for j in range(i + 1, k)
                        for m in range(j + 1, k)]).T
    tri = np.unique(np.sort(np.stack([near[:, a], near[:, b], near[:, c]], -1).reshape(-1, 3), 1), axis=0)
    # Seite i liegt gegenüber von Ecke i
    sides = np.stack([d[tri[:, 1], tri[:, 2]], d[tri[:, 0], tri[:, 2]], d[tri[:, 0], tri[:, 1]]], 1)
    order = np.argsort(sides, axis=1)
    sides, tri = np.take_along_axis(sides, order, 1), np.take_along_axis(tri, order, 1)
    ok = (sides[:, 0] >= 5) & (sides[:, 2] <= 0.98 * (sides[:, 0] + sides[:, 1]))
    sides, tri = sides[ok], tri[ok]
    return np.c_[sides[:, 2] / sides[:, 1], sides[:, 1] / sides[:, 0]], tri


def _initial(ref, src, count):
    """Grobe Ähnlichkeitstransformation ref -> src."""
    r, s = ref[:count, :2], src[:count, :2]
    fr, ir = _triangles(r)
    fs, is_ = _triangles(s)
    if len(fr) == 0 or len(fs) == 0:
        return None
    votes = np.zeros((len(r), len(s)), np.int32)
    for start in range(0, len(fr), 512):
        f = fr[start:start + 512]
        i, j = np.nonzero(((f[:, None] - fs[None]) ** 2).sum(axis=2) < 0.02 ** 2)
        for corner in range(3):
            np.add.at(votes, (ir[start + i, corner], is_[j, corner]), 1)
    best = votes.argmax(axis=1)
    rows = np.arange(len(r))
    ok = (votes[rows, best] >= 2) & (votes.argmax(axis=0)[best] == rows)
    if ok.sum() < 3:
        return None
    cv2.setRNGSeed(1)
    m, inl = cv2.estimateAffinePartial2D(r[ok].astype(np.float32), s[best[ok]].astype(np.float32),
                                         method=cv2.RANSAC, ransacReprojThreshold=4, maxIters=5000)
    if m is None or inl.sum() < 3:
        return None
    return np.vstack([m, [0, 0, 1]])


class Transform:
    """Bildet Koordinaten des Basisbilds auf das Quellbild ab: Homographie + Restpolynom."""

    def __init__(self, H, size, coeff=None, order=0, rms=0.0, matches=0, flux_ratio=1.0):
        self.H, self.size, self.coeff, self.order = H, size, coeff, order
        self.rms, self.matches, self.flux_ratio = rms, matches, flux_ratio

    @staticmethod
    def identity(size):
        return Transform(np.eye(3), size)

    def _basis(self, pts):
        w, h = self.size
        u = (pts[:, 0] - w / 2) / (max(w, h) / 2)
        v = (pts[:, 1] - h / 2) / (max(w, h) / 2)
        return np.stack([u ** i * v ** (d - i) for d in range(self.order + 1)
                         for i in range(d + 1)], axis=1)

    def apply(self, pts):
        p = np.c_[pts, np.ones(len(pts))] @ self.H.T
        out = p[:, :2] / p[:, 2:]
        if self.coeff is not None:
            out = out + self._basis(pts) @ self.coeff
        return out

    def grid(self, scale=1.0, cell=16, lens=None):
        """Quellkoordinaten auf einem groben Gitter; dazwischen wird linear interpoliert."""
        w, h = self.size
        ow, oh = int(round(w * scale)), int(round(h * scale))
        k = int(round(cell * scale))
        nx, ny = int(np.ceil(ow / k)) + 3, int(np.ceil(oh / k)) + 3
        # (eine Zelle Rand auf jeder Seite, die maps() abschneidet)
        xs = (np.arange(nx) - 0.5) * k / scale - 0.5
        ys = (np.arange(ny) - 0.5) * k / scale - 0.5
        gx, gy = np.meshgrid(xs, ys)
        pts = np.c_[gx.ravel(), gy.ravel()]
        q = self.apply(pts if lens is None else lens.forward(pts))
        return q.astype(np.float32).reshape(ny, nx, 2), k

    def maps(self, scale=1.0, cell=16, lens=None):
        """Abbildungskarten für cv2.remap (optional hochskaliert).

        Die Transformation ist glatt: sie wird auf einem Gitter berechnet und
        dazwischen linear interpoliert (Fehler weit unter 0,01 Pixel).
        """
        w, h = self.size
        ow, oh = int(round(w * scale)), int(round(h * scale))
        return expand(*self.grid(scale, cell, lens), ow, oh)


def estimate(ref, src, size, distortion="complex", guess=None):
    """Schätzt die Transformation aus zwei Sternlisten. None, wenn es nicht gelingt."""
    if len(ref) < 4 or len(src) < 4:
        return None
    best = None
    # erst mit den hellsten Sternen, bei Misserfolg mit mehr, zuletzt mit dem Startwert
    for count in (60, 150, 0):
        start = _initial(ref, src, count) if count else guess
        t = _fit(ref, src, size, distortion, start) if start is not None else None
        if t is not None:
            if best is None or t.matches > best.matches:
                best = t
            if t.matches >= 0.25 * min(len(ref), len(src)):
                break
    return best


def _fit(ref, src, size, distortion, start):
    t = Transform(np.asarray(start, float), size)
    scale = np.sqrt(abs(np.linalg.det(t.H[:2, :2])))
    if not 0.7 < scale < 1.4:  # gleiche Brennweite vorausgesetzt
        return None
    stages = [(12.0, 0), (8.0, 0), (5.0, 0)]
    top = {"off": 0, "lens": 3, "complex": 5}[distortion]
    if top:
        stages += [(8.0, 2), (6.0, 3), (4.0, 3)]
    if top > 3:
        stages += [(4.0, 4), (3.0, 5), (2.5, 5)]
    flux = np.sqrt(ref[:, 2] / max(float(np.median(ref[:, 2])), 1e-12))
    for tol, order in stages:
        ok, j, _ = _nearest(t.apply(ref[:, :2]), src, tol)
        n = int(ok.sum())
        if n < 4:
            continue
        a, b = ref[ok, :2], src[j[ok], :2]
        need = (order + 1) * (order + 2) + 6
        if order and n >= need:
            new = Transform(t.H, size, order=order)
            A = new._basis(a)
            p = np.c_[a, np.ones(n)] @ t.H.T
            res = b - p[:, :2] / p[:, 2:]
            ridge = 1e-4 * np.eye(A.shape[1])
            # helle Sterne sind genauer vermessen und zählen mehr; Ausreißer robust (Tukey)
            base = np.clip(flux[ok], 0.3, 3.0)
            weight = base
            for _ in range(5):
                W = A * weight[:, None]
                new.coeff = np.linalg.solve(A.T @ W + ridge, W.T @ res)
                err = np.linalg.norm(res - A @ new.coeff, axis=1)
                c = 4.7 * max(float(np.median(err)) / 1.18, 0.03)
                weight = base * np.clip(1 - (err / c) ** 2, 0, None) ** 2
                if (weight > 0).sum() < need:
                    break
            else:
                t = new
        elif not order:
            cv2.setRNGSeed(1)
            # wenige Sterne: Ähnlichkeit statt Homographie, die sonst überschwingt
            if n < 8:
                m, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
                H = None if m is None else np.vstack([m, [0, 0, 1]])
            else:
                H, _ = cv2.findHomography(a, b, cv2.RANSAC, max(2.0, tol / 2))
            if H is not None and np.isfinite(H).all():
                t = Transform(H, size)
    ok, j, dist = _nearest(t.apply(ref[:, :2]), src, 3.0)
    if ok.sum() < max(4, min(10, 0.2 * min(len(ref), len(src)))):
        return None
    t.matches = int(ok.sum())
    t.rms = float(np.median(dist[ok]))
    t.flux_ratio = float(np.median(ref[ok, 2] / np.maximum(src[j[ok], 2], 1e-9)))
    return t


def expand(grid, k, w, h):
    """Grobes Gitter (Zellgröße k, eine Randzelle) auf volle Pixelkarten bringen."""
    out = []
    for c in range(2):
        big = cv2.resize(np.ascontiguousarray(grid[:, :, c]), (grid.shape[1] * k, grid.shape[0] * k),
                         interpolation=cv2.INTER_LINEAR)
        out.append(np.ascontiguousarray(big[k:k + h, k:k + w]))
    return out[0], out[1]


def warp(img, mx, my, interpolation=cv2.INTER_CUBIC):
    """remap, auch für sehr große Bilder (OpenCV-Grenze 32767 wird nicht erreicht)."""
    out = cv2.remap(img, mx, my, interpolation, borderMode=cv2.BORDER_REPLICATE)
    return out, inside(mx, my, img.shape[1], img.shape[0])


def inside(mx, my, w, h):
    """Welche Zielpixel stammen wirklich aus dem Bild?"""
    return cv2.bitwise_and(cv2.inRange(mx, 0, w - 1), cv2.inRange(my, 0, h - 1)) > 0

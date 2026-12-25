"""Trainiert das Netz, das Himmel und Vordergrund trennt und die Kanten fein nachzieht.

python3 tools/masken_training.py szenen/ gewichte.pt [Minuten] [vorhandene Gewichte] [Lernrate]
Eingabe: aufgehelltes Bild (3), die Einschätzung zweier anderer KIs (2) und die Abweichung jeder Stelle von der
Himmelsfarbe daneben (3, siehe sky.sky_offset). Ausgabe: Himmel 0..1. Stellen ohne sichere Beschriftung (Feld
sure der Szenen) zählen nicht.
Die Einschätzungen sind teils echt (Felder a, b der Szenen), teils künstlich verfälscht: so lernt das
Netz, deren Fehler am Bild zu erkennen. Danach: tools/masken_export.py
"""
import glob
import os
import sys
import time
import zipfile

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from alignator.sky import _offset  # noqa: E402

SIZE, BATCH = 256, 8
rng = np.random.default_rng(3)


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class Net(nn.Module):
    def __init__(self, c=(20, 32, 48, 64, 96, 128)):
        super().__init__()
        self.start = nn.Sequential(block(8, c[0]), block(c[0], c[0]))
        self.down = nn.ModuleList(nn.Sequential(block(a, b, 2), block(b, b)) for a, b in zip(c, c[1:]))
        self.up = nn.ModuleList(nn.Sequential(block(a + b, b), block(b, b)) for a, b in zip(c[:0:-1], c[-2::-1]))
        self.out = nn.Conv2d(c[0], 1, 3, 1, 1)

    def forward(self, x):
        skips = [self.start(x)]
        for d in self.down:
            skips.append(d(skips[-1]))
        y = skips.pop()
        for u in self.up:
            y = u(torch.cat([F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False), skips.pop()], 1))
        return self.out(y)


def widen(net, old):
    """Übernimmt die Gewichte eines schmaleren Netzes; die neuen Kanäle fangen fast bei null an."""
    new = net.state_dict()
    skip = {f"up.{i}.0.0.weight": new[f"up.{i}.1.0.weight"].shape[1] for i in range(len(net.up))}
    for k, v in old.items():
        n = new[k]
        if n.shape == v.shape:
            n.copy_(v)
            continue
        if v.dim() == 4:
            n *= 0.1  # neue Eingänge wirken zuerst kaum
            a = v.shape[1]
            if k in skip:  # Eingang besteht aus zwei Teilen: von unten und von der Seite
                side_old, side_new = v.shape[0], skip[k]
                low_old, low_new = a - side_old, n.shape[1] - side_new
                n[:v.shape[0], :low_old] = v[:, :low_old]
                n[:v.shape[0], low_new:low_new + side_old] = v[:, low_old:]
            else:
                n[:v.shape[0], :a] = v
            n[v.shape[0]:] *= 10
        else:
            n[:v.shape[0]] = v
    net.load_state_dict(new)


def spoil(t, wrong=0.45):
    """Verfälscht eine richtige Maske so, wie es fremde KIs tun. wrong: wie oft ganze Gebiete falsch sind."""
    p, (h, n) = t.copy(), t.shape
    if rng.random() < 0.5:  # feine Teile gehen verloren
        k = int(rng.integers(2, 14))
        p = (cv2.erode if rng.random() < 0.3 else cv2.dilate)(p, np.ones((k, k), np.uint8))
    if rng.random() < 0.4:
        p = np.roll(p, rng.integers(-6, 7, 2), (0, 1))
    if rng.random() < wrong:  # ganze Gebiete falsch
        k = int(rng.integers(3, 9))
        g = cv2.resize(rng.normal(size=(k, k)).astype(np.float32), (n, h), interpolation=cv2.INTER_CUBIC)
        w = np.clip((g - rng.uniform(0.6, 1.8)) * 6, 0, 1)
        p = p * (1 - w) + w * (1 - p if rng.random() < 0.5 else rng.uniform(0, 1))
    if rng.random() < 0.85:
        p = cv2.GaussianBlur(p, (0, 0), float(np.exp(rng.uniform(-0.7, 2.6))))
    lo, hi = (rng.uniform(0, 0.25), rng.uniform(0.7, 1)) if rng.random() < 0.5 else (0, 1)
    return np.clip(lo + (hi - lo) * p, 0, 1).astype(np.float32)


def midtones(img, target=0.4):
    a = np.clip(img / max(float(np.percentile(img[::3, ::3], 99.5)), 1e-5), 0, 1)
    m = float(np.clip(np.median(a[::3, ::3]), 1e-4, 0.999))
    return (a ** np.clip(np.log(target) / np.log(m), 0.15, 1.5)).astype(np.float32)


def undecidable(img, t, a, b):
    """Glatte Wiesen, Wände, Schnee, Nebel, dunkle Wolken: Das Bild allein sagt nichts, die breite KI entscheidet.

    Ein Stück Himmel wird zu Boden erklärt oder ein Stück Boden zu Himmel, mit scharfer Grenze oder ganzflächig.
    """
    n = t.shape[0]
    f = n * float(rng.uniform(-0.3, 1.0))
    slope = float(rng.normal(0, 0.25))
    line = f + slope * (np.arange(n) - n / 2) + rng.normal(0, 3) * np.sin(np.arange(n) / rng.uniform(5, 40))
    low = np.clip(np.arange(n)[:, None] - line[None, :], 0, 1).astype(np.float32)
    if rng.random() < 0.7:  # unten Boden, der wie Himmel aussieht (helle, glatte Fläche mit eigener Farbe)
        other = img[::-1, :] * np.exp(rng.normal(0, 0.35, 3)).astype(np.float32)
        img = img * (1 - low[..., None]) + np.clip(other, 0, 1) * low[..., None]
        t, truth = t * (1 - low), 0.0
    else:  # oben Himmel, der wie Boden aussieht
        low = 1 - low
        t, truth = np.maximum(t, low), 1.0
    said = np.clip(truth + (1 - 2 * truth) * rng.uniform(0, 0.25), 0, 1)
    soft = cv2.GaussianBlur(low, (0, 0), float(rng.uniform(1, 9)))
    b = b * (1 - soft) + said * soft
    a = b.copy() if rng.random() < 0.6 else a
    return img.astype(np.float32), t.astype(np.float32), a.astype(np.float32), b.astype(np.float32)


def building(img, t, a, b):
    """Angestrahlte, glatte Bauwerke und Felsen vor dem Himmel: hell wie er, von der scharfen KI oft übersehen."""
    n = t.shape[0]
    m = np.zeros((n, n), np.float32)
    x, half, top = rng.uniform(0, n), rng.uniform(0.04, 0.35) * n, rng.uniform(0.02, 0.7) * n
    kind = rng.random()
    if kind < 0.7:  # Turm oder Haus, mit Dach oder Kuppel
        cv2.rectangle(m, (int(x - half), int(top)), (int(x + half), n), 1.0, -1)
        if rng.random() < 0.4:
            cv2.fillPoly(m, [np.int32([(x - 1.1 * half, top), (x, top - half * rng.uniform(0.3, 2.5)), (x + 1.1 * half, top)])], 1.0, cv2.LINE_AA)
        elif rng.random() < 0.5:
            cv2.ellipse(m, (int(x), int(top)), (int(half), int(half * rng.uniform(0.4, 1.1))), 0, 180, 360, 1.0, -1, cv2.LINE_AA)
    else:  # Fels, Zelt, Dachfläche
        k = int(rng.integers(3, 9))
        pts = np.c_[np.sort(rng.uniform(x - 2 * half, x + 2 * half, k)), rng.uniform(top, top + 0.3 * n, k)]
        cv2.fillPoly(m, [np.int32(np.r_[pts, [[pts[-1, 0], n], [pts[0, 0], n]]])], 1.0, cv2.LINE_AA)
    here = img[m > 0.5]
    if not len(here):
        return img, t, a, b
    tone = np.median(here, axis=0) * np.exp(rng.normal(0, 0.3) + rng.normal(0, 0.12, 3)) + rng.uniform(0, 0.15)
    grid = rng.normal(size=(6, 6)).astype(np.float32)
    shade = np.exp(rng.uniform(0, 0.2) * cv2.resize(grid, (n, n), interpolation=cv2.INTER_CUBIC))[..., None]
    wall = np.clip(tone.astype(np.float32) * shade, 0, 1)
    if rng.random() < 0.6:  # Fenster, Fugen, Schießscharten
        gx, gy, q = rng.uniform(8, 40), rng.uniform(8, 50), rng.uniform(0.1, 0.45)
        yy, xx = np.mgrid[0:n, 0:n]
        wall = np.where((((xx - x) % gx < q * gx) & (yy % gy < q * gy))[..., None], wall * rng.uniform(0.2, 1.5), wall)
    wall = np.clip(wall + rng.normal(0, rng.uniform(0, 0.03), img.shape), 0, 1).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), float(rng.uniform(0.4, 1.2)))
    img = img * (1 - m[..., None]) + wall * m[..., None]
    t = np.minimum(t, 1 - m)
    soft = cv2.GaussianBlur(m, (0, 0), float(rng.uniform(2, 9)))
    b = b * (1 - soft) + float(rng.uniform(0, 0.4)) * soft
    u = rng.random()
    if u < 0.5:  # die scharfe KI hält es ganz oder teilweise für Himmel
        blot = np.clip(cv2.resize(rng.normal(size=(5, 5)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC) * 3 + 1, 0, 1)
        a = np.maximum(a, m * blot * float(rng.uniform(0.5, 1)))
    elif u < 0.8:
        a = b.copy()
    return img.astype(np.float32), t.astype(np.float32), np.float32(a), np.float32(b)


def sample(files, judged, crops=3):
    """Mehrere Ausschnitte einer Szene: (Eingabe, Himmel, sichere Stellen)."""
    group = judged if judged and rng.random() < 0.35 else files
    d = np.load(group[rng.integers(len(group))])
    img, t = midtones(d["img"].astype(np.float32)), d["sky"].astype(np.float32) / 255
    sure = d["sure"].astype(np.float32) if "sure" in d else np.ones_like(t)
    h, w = t.shape
    # Zuerst die Urteile über das ganze Bild, denn daraus folgt die Himmelsfarbe
    if "b" in d and (rng.random() < 0.8 or sure.mean() < 0.97):
        a, b = (d[k].astype(np.float32) / 255 for k in "ab")
    else:  # b irrt sich selten in der Fläche, ist aber unscharf; a ist schärfer, aber unzuverlässig
        a, b = spoil(t), spoil(t, 0.06)
        if rng.random() < 0.45:  # beim Nachziehen der Kanten gibt es nur noch ein gemeinsames Urteil
            a = b
    off = _offset(img, np.minimum(a, b))
    return [_crop(img, t, a, b, off, sure) for _ in range(crops)]


def _crop(img, t, a, b, off, sure):
    h, w = t.shape
    n = h if rng.random() < 0.2 else int(rng.integers(100, 360))  # bis 2,5-fach vergrößert, wie in der Lupenrunde
    y, x = rng.integers(0, h - n + 1), rng.integers(0, w - n + 1)
    for _ in range(3):  # lieber Ausschnitte, in denen Himmel und Boden aneinandergrenzen
        if 0.03 < t[y:y + n, x:x + n].mean() < 0.97:
            break
        y, x = rng.integers(0, h - n + 1), rng.integers(0, w - n + 1)
    img, t, a, b, off, sure = (cv2.resize(v[y:y + n, x:x + n], (SIZE, SIZE), interpolation=cv2.INTER_AREA if n > SIZE
                                          else cv2.INTER_LINEAR) for v in (img, t, a, b, off, sure))
    if rng.random() < 0.06:  # die erste KI weiß nichts
        a = np.full_like(a, 0.5)
    special, before = rng.random(), img
    if special < 0.11:
        img, t, a, b = undecidable(img, t, a, b)
    elif special < 0.22:
        img, t, a, b = building(img, t, a, b)
    off = off + (img - before)  # der Himmel daneben bleibt, wie er war
    if special < 0.22:
        sure = np.maximum(sure, np.abs(img - before).max(axis=2) > 0.02)
    if rng.random() < 0.08:  # kein großer Himmel zum Vergleichen
        off = np.zeros_like(off)
    img = np.clip(img * np.exp(rng.normal(0, 0.15)) + rng.normal(0, 0.02, 3).astype(np.float32), 0, 1)
    z = np.dstack([np.dstack([img, a, b]) * 2 - 1, np.clip(off, -1, 1) * 2]).astype(np.float32)
    if rng.random() < 0.5:
        z, t, sure = z[:, ::-1], t[:, ::-1], sure[:, ::-1]
    return z.transpose(2, 0, 1).copy(), t[None].copy(), (sure > 0.99)[None].astype(np.float32)


def narrow(t, k=9):
    """Schmale Himmelsstücke: was beim Schrumpfen und Wachsen verschwindet (Lücken zwischen Zweigen)."""
    small = -F.max_pool2d(-t, k, 1, k // 2)
    return (t - F.max_pool2d(small, k, 1, k // 2)).clamp(min=0)


def loss_of(y, t, sure):
    wide = F.max_pool2d(t, 9, 1, 4) + F.max_pool2d(-t, 9, 1, 4)  # Kantenzone
    # Lücken zwischen Zweigen und Blättern sowie Zweige und Drähte selbst wiegen am schwersten
    weight = 1 + 6 * wide + 9 * narrow(t) + 9 * narrow(1 - t)
    weight = weight * sure
    p = torch.sigmoid(y)
    bce = (F.binary_cross_entropy_with_logits(y, t, reduction="none") * weight).mean()
    grad = sum((torch.diff(p, dim=k) - torch.diff(t, dim=k)).abs().mul(sure.narrow(k, 1, sure.shape[k] - 1)).mean() for k in (2, 3))
    return bce + 0.5 * ((p - t).abs() * weight).mean() + 2 * grad, ((p - t).abs() * sure).mean()


if __name__ == "__main__":
    files, target = sorted(f for d in sys.argv[1].split(",") for f in glob.glob(d + "/*.npz")), sys.argv[2]
    limit = float(sys.argv[3] if len(sys.argv) > 3 else 40) * 60
    extra = [f for f in files if "/n/" in f]  # berechnete Szenen nur als Beimischung
    files = [f for f in files if f not in set(extra)] + extra[:len(files) // 5]
    own = [f for f in files if "/u/" in f or "/s/" in f]  # wenige echte Serien mit gemessener Lösung öfter zeigen
    files += own * 2
    judged = [f for f in files if "b.npy" in zipfile.ZipFile(f).namelist()]
    torch.manual_seed(1)
    cv2.setNumThreads(1)
    net = Net().to(memory_format=torch.channels_last)
    if len(sys.argv) > 4:
        with torch.no_grad():
            widen(net, torch.load(sys.argv[4]))
    top = float(sys.argv[5]) if len(sys.argv) > 5 else 2e-3 if len(sys.argv) > 4 else 3e-3
    opt = torch.optim.AdamW(net.parameters(), top, weight_decay=1e-4)
    print("Szenen", len(files), "beurteilt", len(judged), "Parameter", sum(p.numel() for p in net.parameters()), flush=True)
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    start, step, avg, used = time.process_time(), 0, None, 0.0
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1)
    store = []

    def make():  # Ausschnitte derselben Szene über mehrere Schritte verteilen
        while len(store) < 8 * BATCH:
            store.extend(sample(files, judged))
        return [np.stack(v) for v in zip(*[store.pop(rng.integers(len(store))) for _ in range(BATCH)])]

    coming, last = pool.submit(make), time.monotonic()
    while used < limit:
        x, t, sure = (torch.from_numpy(v) for v in coming.result())
        coming = pool.submit(make)
        frac = used / limit
        for g in opt.param_groups:
            g["lr"] = top * min(1, (step + 1) / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * frac)))
        loss, err = loss_of(net(x.contiguous(memory_format=torch.channels_last)), t, sure)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k] = ema[k] * 0.995 + v * 0.005 if v.dtype.is_floating_point and step > 200 else v.clone()
        step += 1
        now = time.monotonic()
        used += min(now - last, 5)  # Pausen des Rechners zählen nicht
        last = now
        avg = np.array([loss.item(), err.item()]) if avg is None else 0.98 * avg + 0.02 * np.array([loss.item(), err.item()])
        if step % 100 == 0:
            print(f"{step} {used / 60:.1f} min  Verlust {avg[0]:.4f}  Fehler {avg[1]:.4f}", flush=True)
            torch.save(ema, target)
    torch.save(ema, target)

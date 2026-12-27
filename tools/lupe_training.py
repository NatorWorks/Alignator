"""Trainiert das Lupen-Netz (lupe.onnx): bessert die Maske der ersten Runde an feinen Stellen aus.

python3 tools/lupe_training.py vorab szenen/[,…] ordner/ [teil von]     erste Runde des Programms über die Szenen
python3 tools/lupe_training.py lernen szenen/[,…] ordner/ gewichte.pt minuten startgewichte.pt [lernrate]
python3 tools/lupe_training.py ausgeben gewichte.pt alignator/models/lupe.onnx

Anders als in masken_training.py lernt das Netz an den echten Fehlern der ersten Runde, nicht an nachgeahmten.
Eingabe: aufgehelltes Bild (3), bisherige Maske, breite KI, Abweichung von der Himmelsfarbe (3).
"""
import glob
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
WIDTHS = (28, 40, 56, 72, 96, 128)


def scenes(folders):
    return sorted(f for d in folders.split(",") for f in glob.glob(d + "/*.npz"))


def key(path):
    return os.path.basename(os.path.dirname(path)) + "_" + os.path.basename(path)


def prepare(folders, out, part=0, parts=1):
    from alignator import ai, sky
    cv2.setNumThreads(1)
    os.makedirs(out, exist_ok=True)
    for f in scenes(folders)[part::parts]:
        target = os.path.join(out, key(f))
        if os.path.exists(target):
            continue
        d = np.load(f)
        if "b" not in d:
            continue
        a, b = (d[k].astype(np.float32) / 255 for k in "ab")
        p = sky._whole(ai.tone(d["img"].astype(np.float32)), a, b)
        np.savez_compressed(target + ".teil.npz", p=np.round(np.clip(p, 0, 1) * 255).astype(np.uint8))
        os.replace(target + ".teil.npz", target)


def learn(folders, first, target, minutes, start, top=1.5e-3):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from masken_training import BATCH, SIZE, Net, building, loss_of, midtones, spoil, undecidable, widen
    from alignator.sky import _offset
    rng = np.random.default_rng(int(time.time()))

    def fine(t):
        g = (t > 0.5).astype(np.uint8)
        return sum((x != cv2.morphologyEx(x, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))).mean() for x in (g, 1 - g))

    def sample(path):
        d = np.load(path)
        img, t = midtones(d["img"].astype(np.float32)), d["sky"].astype(np.float32) / 255
        sure, b = d["sure"].astype(np.float32) if "sure" in d else np.ones_like(t), d["b"].astype(np.float32) / 255
        p, (h, w) = np.load(os.path.join(first, key(path)))["p"].astype(np.float32) / 255, t.shape
        kind = rng.random()
        if kind < 0.3:  # zweite Lupenrunde: das meiste stimmt schon, einzelne Gebiete noch nicht
            g = cv2.resize(rng.random((5, 7)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            m = np.clip((g - rng.uniform(0.2, 0.7)) * 5, 0, 1)
            p = p * m + cv2.GaussianBlur(t, (0, 0), rng.uniform(0.5, 1.5)) * (1 - m)
        elif kind < 0.4 and sure.mean() > 0.9:
            p = spoil(t)
        off = _offset(img, p)
        return [crop(img, t, p, b, off, sure) for _ in range(4)]

    def crop(img, t, p, b, off, sure):
        h, w = t.shape
        best = None
        for _ in range(1 if rng.random() < 0.25 else 4):  # lieber Ausschnitte mit feinen Strukturen
            n = 128 if rng.random() < 0.5 else int(rng.integers(100, 380))
            y, x = rng.integers(0, h - n + 1), rng.integers(0, w - n + 1)
            part = (slice(y, y + n), slice(x, x + n))
            score = fine(t[part])
            if best is None or score > best[0]:
                best = score, n, part
        _, n, part = best
        up = cv2.INTER_AREA if n > SIZE else cv2.INTER_CUBIC
        img, off = (cv2.resize(v[part], (SIZE, SIZE), interpolation=up) for v in (img, off))
        t, p, b, sure = (np.clip(cv2.resize(v[part], (SIZE, SIZE), interpolation=cv2.INTER_AREA if n > SIZE
                                            else cv2.INTER_LINEAR), 0, 1) for v in (t, p, b, sure))
        img, special, before = np.clip(img, 0, 1), rng.random(), img
        if special < 0.05:
            img, t, p, b = undecidable(img, t, p, b)
        elif special < 0.14:
            img, t, p, b = building(img, t, p, b)
        off = off + (img - before)
        if special < 0.14:
            sure = np.maximum(sure, np.abs(img - before).max(axis=2) > 0.02)
        if rng.random() < 0.04:
            off = np.zeros_like(off)
        img = np.clip(img * np.exp(rng.normal(0, 0.12)) + rng.normal(0, 0.015, 3).astype(np.float32), 0, 1)
        z = np.dstack([np.dstack([img, p, b]) * 2 - 1, np.clip(off, -1, 1) * 2]).astype(np.float32)
        if rng.random() < 0.5:
            z, t, sure = z[:, ::-1], t[:, ::-1], sure[:, ::-1]
        return z.transpose(2, 0, 1).copy(), t[None].copy(), (sure > 0.99)[None].astype(np.float32)

    files = [f for f in scenes(folders) if os.path.exists(os.path.join(first, key(f)))]
    files += [f for f in files if "/u/" in f] * 4
    cv2.setNumThreads(1)
    torch.manual_seed(1)
    net = Net(WIDTHS).to(memory_format=torch.channels_last)
    old = torch.load(start)
    with torch.no_grad():
        net.load_state_dict(old["ema"]) if "ema" in old else widen(net, old)
    opt = torch.optim.AdamW(net.parameters(), top, weight_decay=1e-4)
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    step, used = 0, 0.0
    if "opt" in old and os.path.abspath(start) == os.path.abspath(target):  # nach einer Unterbrechung weitermachen
        opt.load_state_dict(old["opt"])
        net.load_state_dict(old["net"])
        ema, step, used = old["ema"], old["step"], old["used"]
    print("Szenen", len(files), "Parameter", sum(p.numel() for p in net.parameters()), "ab Schritt", step, flush=True)
    store, avg, limit = [], None, minutes * 60

    def make():
        while len(store) < 10 * BATCH:
            store.extend(sample(files[rng.integers(len(files))]))
        return [np.stack(v) for v in zip(*[store.pop(rng.integers(len(store))) for _ in range(BATCH)])]

    pool = ThreadPoolExecutor(1)
    coming, last = pool.submit(make), time.monotonic()
    while used < limit:
        x, t, sure = (torch.from_numpy(v) for v in coming.result())
        coming = pool.submit(make)
        for g in opt.param_groups:
            g["lr"] = float(top * min(1, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * used / limit))))
        loss, err = loss_of(net(x.contiguous(memory_format=torch.channels_last)), t, sure)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        keep = min(0.998, step / (step + 20))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k] = ema[k] * keep + v * (1 - keep) if v.dtype.is_floating_point else v.clone()
        step += 1
        now = time.monotonic()
        used += min(now - last, 8)  # Pausen des Rechners zählen nicht
        last = now
        value = np.array([loss.item(), err.item()])
        avg = value if avg is None else 0.99 * avg + 0.01 * value
        if step % 100 == 0 or used >= limit:
            print(f"{step} {used / 60:.1f} min  Verlust {avg[0]:.4f}  Fehler {avg[1]:.4f}", flush=True)
            torch.save({"net": net.state_dict(), "ema": ema, "opt": opt.state_dict(), "step": step, "used": used}, target + ".neu")
            os.replace(target + ".neu", target)


def export(weights, target):
    import torch
    from masken_training import Net

    class Ready(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return torch.sigmoid(self.net(x))

    net = Net(WIDTHS)
    old = torch.load(weights)
    net.load_state_dict(old.get("ema", old))
    net, x = Ready(net).eval(), torch.rand(1, 8, 512, 512) * 2 - 1
    torch.onnx.export(net, x, target, opset_version=11, dynamo=False, input_names=["bild"], output_names=["himmel"])
    check = cv2.dnn.readNetFromONNX(target)
    check.setInput(x.numpy())
    print("Abweichung", np.abs(check.forward() - net(x).detach().numpy()).max())


if __name__ == "__main__":
    job, args = sys.argv[1], sys.argv[2:]
    if job == "vorab":
        prepare(args[0], args[1], *map(int, args[2:]))
    elif job == "lernen":
        learn(args[0], args[1], args[2], float(args[3]), args[4], *map(float, args[5:]))
    else:
        export(*args)

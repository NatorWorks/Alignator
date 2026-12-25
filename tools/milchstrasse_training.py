"""Trainiert die Milchstraßen-KI mit den Szenen aus milchstrasse_szenen.py.

python3 tools/milchstrasse_training.py szenen/ gewichte.pt [Minuten] [vorhandene Gewichte] [Lernrate]
Eingabe: 6 Kanäle aus alignator.galaxy.features. Ausgabe je Farbe: Anteil der Milchstraße am Himmelslicht.
python3 tools/milchstrasse_training.py --export gewichte.pt alignator/models/milchstrasse.onnx
"""
import glob
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from masken_training import Net, block

SIZE, BATCH = 352, 8
rng = np.random.default_rng(5)
WIDTHS = (16, 24, 40, 56, 80, 112)


def network():
    net = Net(WIDTHS)
    net.start = block(6, WIDTHS[0])  # in voller Größe nur je eine Schicht, das spart die meiste Rechenzeit
    net.up[-1] = block(WIDTHS[1] + WIDTHS[0], WIDTHS[0])
    net.out = nn.Conv2d(WIDTHS[0], 3, 3, 1, 1)
    return net


def sample(files):
    d = np.load(files[rng.integers(len(files))])
    x, small, truth = (d[k].astype(np.float32) for k in ("x", "small", "truth"))
    small, truth = small.transpose(2, 0, 1), truth.transpose(2, 0, 1)
    if rng.random() < 0.5:
        x, small, truth = (q[..., ::-1] for q in (x, small, truth))
    out = [np.zeros((q.shape[0], SIZE, SIZE), np.float32) for q in (x, small, truth)]
    out[0][4] = -1  # Rand zählt wie Boden
    h, w = x.shape[1:]
    for o, q in zip(out, (x, small, truth)):
        o[:, :h, :w] = q
    if rng.random() < 0.15:  # Sterne geben manchmal keinen Hinweis (verschleiert, entrauscht, Mondnacht)
        out[0][3] = np.float32(np.log2(1.1) * 0.7) * (out[0][4] > 0.9)
    return out


def main():
    torch.manual_seed(2)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    files, target = sorted(glob.glob(sys.argv[1] + "/*.npz")), sys.argv[2]
    minutes = float(sys.argv[3]) if len(sys.argv) > 3 else 60
    net = network().to(memory_format=torch.channels_last)
    if len(sys.argv) > 4:
        net.load_state_dict(torch.load(sys.argv[4]))
    top = float(sys.argv[5]) if len(sys.argv) > 5 else 3e-3
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr=top, weight_decay=1e-3)
    start, step, seen, wrong = time.time(), 0, 0.0, 0.0
    print(len(files), "Szenen", sum(p.numel() for p in net.parameters()), "Gewichte", flush=True)
    while (part := (time.time() - start) / (60 * minutes)) < 1:
        for g in opt.param_groups:
            g["lr"] = top * min(1, step / 100) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * part)))
        x, small, truth = (torch.from_numpy(np.stack(q)) for q in zip(*[sample(files) for _ in range(BATCH)]))
        x = x.to(memory_format=torch.channels_last)
        sky = (x[:, 4:5] > 0.9).float()
        light = torch.sigmoid(net(x)) * small.clamp(min=0)
        size = small.mean(1, keepdim=True).clamp(min=0.2)
        area = sky.sum() * 3
        # Fehler relativ zur Helligkeit. Der quadratische Teil verhindert, dass das Netz im Zweifel immer zu
        # wenig meldet; dazu soll die Gesamtmenge je Bild stimmen
        diff = (light - truth) / size
        loss = 0.5 * (sky * diff.abs()).sum() / area + 3 * (sky * diff ** 2).sum() / area
        amount = (sky * diff).sum((1, 2, 3)) / (3 * sky.sum((1, 2, 3)))
        loss = loss + 0.5 * amount.abs().mean()
        for k in (1, 4):  # Strukturen: Staubbänder und Ränder müssen stimmen
            for axis in (2, 3):
                both = sky.narrow(axis, k, SIZE - k) * sky.narrow(axis, 0, SIZE - k)
                step_of = diff.narrow(axis, k, SIZE - k) - diff.narrow(axis, 0, SIZE - k)
                loss = loss + (both * step_of.abs()).sum() / area
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            keep = min(0.998, step / (step + 20))
            for k, v in net.state_dict().items():
                ema[k] = ema[k] * keep + v * (1 - keep) if v.dtype.is_floating_point else v.clone()
            wrong += float((sky * diff.abs()).sum() / area)
        seen += float(loss.detach())
        if step % 100 == 0:
            print(step, f"{(time.time() - start) / 60:.1f} min  Verlust {seen / 100:.4f}  Fehler {wrong / 100:.4f}", flush=True)
            seen = wrong = 0.0
            torch.save(ema, target)
    torch.save(ema, target)


class Ready(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def export(weights, target):
    net = network()
    net.load_state_dict(torch.load(weights))
    net = Ready(net).eval()
    x = torch.rand(1, 6, SIZE, SIZE) * 2 - 1
    torch.onnx.export(net, x, target, opset_version=11, dynamo=False, input_names=["himmel"], output_names=["anteil"])
    check = cv2.dnn.readNetFromONNX(target)
    check.setInput(x.numpy())
    print("Abweichung", np.abs(check.forward() - net(x).detach().numpy()).max())


if __name__ == "__main__":
    export(*sys.argv[2:4]) if sys.argv[1] == "--export" else main()

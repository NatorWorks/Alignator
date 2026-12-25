"""Übungsszenen aus echten Nacht- und Abendpanoramen: Städte, Straßen, Häfen, Lampen, erleuchtete Fenster.

python3 tools/masken_nacht.py panoramen/ ziel/ von bis
Bei Nacht ist der Himmel dunkler als vieles am Boden, das Verfahren aus masken_echt.py greift dort nicht. Sicher
ist aber: Unter dem Horizont ist alles Boden. Darüber gelten nur Stellen, bei denen sich die beiden fremden KIs
einig sind und die Farbe passt; der Rest zählt nicht.
"""
import glob
import os
import sys

import cv2
import numpy as np

import masken_echt as echt
from alignator import ai
from alignator.sky import sky_offset

WORDS = ("night", "evening", "lights", "lantern", "moon", "dusk", "NightEnvironment", "neon", "christmas", "street_lamp")
KEEP = ("rogland", "dikhololo", "qwantani_night", "lakeside_night", "satara_night", "moonless_golf")  # Praxistest


def main():
    town = set()  # Sammlungen mit Straßen, Städten und Industrie, siehe liste.tsv: Name, Sammlung, ...
    with open(sys.argv[1] + "/liste.tsv") as f:
        for line in f:
            name, group = line.split("\t")[:2]
            if any(k in group for k in ("streets", "industrial")):
                town.add(name)
    paths = [p for p in sorted(glob.glob(sys.argv[1] + "/*.jpg")) if not echt.held_out(p)
             and "SkyHDRI" not in p and "puresky" not in p and not any(k in p for k in KEEP)
             and (os.path.basename(p)[:-4] in town or any(w.lower() in os.path.basename(p).lower() for w in WORDS))]
    np.random.default_rng(1).shuffle(paths)
    os.makedirs(sys.argv[2], exist_ok=True)
    cv2.setNumThreads(1)
    made = 0
    for i in range(int(sys.argv[3]), int(sys.argv[4])):
        r = np.random.default_rng(70000 + i)
        img = echt.view(echt.load(paths[i % len(paths)]), r.uniform(0, 360), r.uniform(-8, 28), r.uniform(55, 110))
        height = echt.ELEVATION[0]
        img = np.minimum(img / max(float(np.percentile(img, 99.5)), 1e-6), 2) * echt.colour(r, 0.12)
        noise = np.exp(r.uniform(np.log(0.002), np.log(0.04)))
        img = np.clip(img + r.normal(0, noise, img.shape) * np.sqrt(np.clip(img, 0.01, 1)), 0, None).astype(np.float32)
        a, b = ai.sky_probability(img), ai.broad_probability(img)
        air = cv2.erode(((np.minimum(a, b) > 0.7) & (height > 3)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if air.mean() < 0.05:
            continue
        off = sky_offset(ai.tone(img), air.astype(np.float32))
        if off is None:
            continue
        ground = (height < -0.7) | ((np.maximum(a, b) < 0.1) & (np.abs(off).max(axis=2) > 0.2))
        said = {n: np.round(np.clip(v, 0, 1) * 255).astype(np.uint8) for n, v in (("a", a), ("b", b))}
        np.savez_compressed(os.path.join(sys.argv[2], f"{i:05d}.npz"), img=np.minimum(img, 60).astype(np.float16),
                            sky=np.uint8(air) * 255, sure=air | ground, **said)
        made += 1
    print(made, len(paths), "Panoramen")


if __name__ == "__main__":
    main()

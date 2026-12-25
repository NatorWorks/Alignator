"""Echte Bildinhalte für das Entrausch-Training, aus den CC0-Panoramen (Poly Haven, ambientCG).

python3 tools/ki_ausschnitte.py panoramaordner ziel.npz [test]
Je Panorama vier Ausschnitte, auf halbe Größe verkleinert: damit sind sie frei von Rauschen und JPEG-Spuren.
"""
import glob
import sys

import cv2
import numpy as np

import masken_echt

N = 128
if __name__ == "__main__":
    test, r, out = "test" in sys.argv[3:], np.random.default_rng(3), []
    for path in sorted(glob.glob(sys.argv[1] + "/*.jpg")):
        if masken_echt.held_out(path) != test:
            continue
        pano = masken_echt.load(path)
        for _ in range(4):
            y, x = int(r.integers(pano.shape[0] // 5, pano.shape[0] * 3 // 4 - 2 * N)), int(r.integers(pano.shape[1] - 2 * N))
            part = cv2.resize(pano[y:y + 2 * N, x:x + 2 * N], (N, N), interpolation=cv2.INTER_AREA)
            part = part / max(float(np.median(part)), 1e-6)
            if part.std() > 0.02:
                out.append(np.minimum(part, 60).astype(np.float16))
    np.savez(sys.argv[2], np.stack(out))
    print(len(out), "Ausschnitte")

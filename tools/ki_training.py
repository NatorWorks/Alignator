"""Trainiert das kleine Netz zur Rauschminderung mit berechneten Himmeln und echten Landschaften.

python3 tools/ki_training.py ausgabe.npz [Schritte] [ausschnitte.npz] [Startgewichte.npz]
ausschnitte.npz kommt aus ki_ausschnitte.py (CC0-Panoramen).
Das Netz sieht das Bild in Einheiten seines Rauschens und sagt den Rauschanteil je Pixel voraus,
begrenzt auf +-3 Sigma. Mehr kann es ein Bild nicht verändern.
"""
import sys
import time

import cv2
import jax
import jax.numpy as jnp
import numpy as np

CH, LAYERS, LIMIT = 32, 6, 3.0
rng = np.random.default_rng(7)


def fractal(n, octaves, fall):
    out = np.zeros((n, n), np.float32)
    for o in range(octaves):
        k = 2 ** (o + 1) + 1
        out += fall ** o * cv2.resize(rng.normal(size=(k, k)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    return out


def clean(n):
    """Sauberes Bild in Rauscheinheiten: Himmel, Nebel, Sterne, manchmal Vordergrund."""
    img = np.stack([fractal(n, 5, rng.uniform(0.3, 0.75)) for _ in range(3)], -1)
    shared = fractal(n, 6, rng.uniform(0.4, 0.85))[..., None]
    img = img * rng.uniform(0, 1.5) + shared * rng.uniform(0, 8) * rng.uniform(0.5, 1.2, 3)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    fwhm, beta = rng.uniform(1.8, 6.0), rng.uniform(2.2, 5.0)
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    for _ in range(rng.poisson(rng.choice([3, 15, 50]))):
        x, y = rng.uniform(0, n, 2)
        peak = min(2.0 / rng.power(1.3) ** 1.5, 4000)
        r = int(min(6 * fwhm + np.sqrt(peak), n))
        s = (slice(max(0, int(y) - r), int(y) + r), slice(max(0, int(x) - r), int(x) + r))
        d2 = (xx[s] - x) ** 2 + (yy[s] - y) ** 2
        img[s] += (peak * (1 + d2 / alpha ** 2) ** -beta)[..., None] * rng.uniform(0.6, 1.4, 3)
    if rng.random() < 0.3:  # Vordergrund mit harten Kanten und Struktur
        m = np.zeros((n, n), np.uint8)
        for _ in range(rng.integers(1, 6)):
            pts = rng.integers(-n // 4, n + n // 4, (rng.integers(3, 7), 2)).astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
        tex = fractal(n, 7, rng.uniform(0.6, 1.0))[..., None] * rng.uniform(0, 12) + rng.uniform(-15, 60, 3)
        img = np.where(cv2.GaussianBlur(m.astype(np.float32), (0, 0), rng.uniform(0.4, 1.2))[..., None] > 0.5, tex, img)
    return img.astype(np.float32)


def real(n, parts):
    """Echter Bildinhalt (Laub, Fels, Häuser, Wolken) in Rauscheinheiten, oft mit Sternen darüber."""
    a = parts[rng.integers(len(parts))].astype(np.float32)
    y, x = rng.integers(0, a.shape[0] - n + 1, 2)
    a = np.rot90(a, rng.integers(4))[y:y + n, x:x + n]
    a = a[:, ::-1] if rng.random() < 0.5 else a
    a = a * np.exp(rng.uniform(np.log(1.5), np.log(60)))  # wie weit der Inhalt über dem Rauschen liegt
    soft = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.4, 1.0)) if rng.random() < 0.5 else a
    out = soft - cv2.resize(cv2.GaussianBlur(cv2.resize(soft, (n // 8, n // 8), interpolation=cv2.INTER_AREA), (0, 0), 4), (n, n))
    if rng.random() < 0.3:
        out = out + np.maximum(clean(n), 0) * (rng.random() < 0.5)
    return np.minimum(out, 4000).astype(np.float32)


def noisy(img):
    """Rauschen wie in gestapelten Bildern: leicht verwaschen und je Farbkanal verschieden stark."""
    n = img.shape[0]
    noise = rng.normal(size=(n, n, 3)).astype(np.float32)
    noise = noise + rng.uniform(0, 0.8) * rng.normal(size=(n, n, 1)).astype(np.float32)
    s = rng.uniform(0.0, 1.0)
    if s > 0.25:
        noise = cv2.GaussianBlur(noise, (0, 0), s)
    if rng.random() < 0.4:
        noise = noise + rng.uniform(0, 1) * cv2.GaussianBlur(rng.normal(size=(n, n, 3)).astype(np.float32), (0, 0), 1.6) * 3
    noise /= noise.std((0, 1), keepdims=True)
    level = np.sqrt(1 + np.maximum(img, 0) * rng.uniform(0, 0.05))  # Photonenrauschen heller Stellen
    return img + noise * level * rng.uniform(0.85, 1.15)


def features(x):
    return jnp.arcsinh(x / 2.0)


def shuffle_down(x):
    b, h, w, c = x.shape
    return x.reshape(b, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 2, 4, 5).reshape(b, h // 2, w // 2, 4 * c)


def shuffle_up(x):
    b, h, w, c = x.shape
    return x.reshape(b, h, w, 2, 2, c // 4).transpose(0, 1, 3, 2, 4, 5).reshape(b, 2 * h, 2 * w, c // 4)


def init():
    p, sizes = [], [12] + [CH] * (LAYERS - 1) + [12]
    for i in range(LAYERS):
        g = 0.1 if i == LAYERS - 1 else 1.0
        w = rng.normal(size=(3, 3, sizes[i], sizes[i + 1])) * g * np.sqrt(2 / (9 * sizes[i]))
        p.append([jnp.array(w, jnp.float32), jnp.zeros(sizes[i + 1])])
    return p


def net(p, x):
    y = shuffle_down(features(x))
    for i, (w, b) in enumerate(p):
        y = jax.lax.conv_general_dilated(y, w, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + b
        if i < len(p) - 1:
            y = jnp.where(y > 0, y, 0.1 * y)
    return LIMIT * jnp.tanh(shuffle_up(y) / LIMIT)


def loss(p, x, t):
    c = 8
    d = (x - net(p, x) - t)[:, c:-c, c:-c]
    # Abweichungen an Sternen zählen stärker; dazu ein Term gegen Farb-/Helligkeitsversatz
    w = 1 + 1.5 * (jnp.abs(t[:, c:-c, c:-c]) > 6)
    return jnp.mean(w * jnp.sqrt(d * d + 1e-3)) + 0.3 * jnp.mean(jnp.abs(jnp.mean(d.reshape(d.shape[0], -1, 3), 1)))


@jax.jit
def step(p, m, v, k, x, t, lr):
    l, g = jax.value_and_grad(loss)(p, x, t)
    m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
    p = jax.tree.map(lambda a, b, c: a - lr * (b / (1 - 0.9 ** k)) / (jnp.sqrt(c / (1 - 0.999 ** k)) + 1e-8), p, m, v)
    return p, m, v, l


if __name__ == "__main__":
    steps, n, batch = int(sys.argv[2]) if len(sys.argv) > 2 else 9000, 80, 12
    p = init()
    parts = np.load(sys.argv[3])["arr_0"] if len(sys.argv) > 3 else None
    if len(sys.argv) > 4:
        with np.load(sys.argv[4]) as f:
            p = [[jnp.array(f[f"w{i}"]), jnp.array(f[f"b{i}"])] for i in range(LAYERS)]
    m, v = jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p)
    t0, avg = time.time(), 0
    for k in range(1, steps + 1):
        t = np.stack([clean(n) if parts is None or rng.random() < 0.55 else real(n, parts) for _ in range(batch)])
        x = np.stack([noisy(a) for a in t])
        lr = 1.2e-3 * min(1, k / 200) * 0.5 * (1 + np.cos(np.pi * k / steps)) + 2e-5
        p, m, v, l = step(p, m, v, float(k), x, t, lr)
        avg = float(l) if k == 1 else 0.99 * avg + 0.01 * float(l)
        if k % 250 == 0 or k == 20:
            print(k, f"{avg:.4f} (ohne Netz {float(loss(jax.tree.map(jnp.zeros_like, p), x, t)):.3f}) {time.time() - t0:.0f} s", flush=True)
            np.savez(sys.argv[1], **{f"w{i}": np.array(a[0]) for i, a in enumerate(p)}, **{f"b{i}": np.array(a[1]) for i, a in enumerate(p)})

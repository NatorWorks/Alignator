"""Anbindung des C-Rechenkerns, mit gleichwertigem numpy-Ersatz, falls er nicht lädt."""
import ctypes
import os
import sys

import numpy as np

# 16-Bit-Ablage mit Sockel: leicht negative Werte (Rauschen um Schwarz) bleiben erhalten
SCALE, PEDESTAL = 62000.0, 1500.0
METHOD = {"mean": 0, "median": 1, "sigma": 2}
MAX_FRAMES = 1024


def _load():
    if os.environ.get("ALIGNATOR_OHNE_KERN"):
        return None
    bits = 64 if sys.maxsize > 2 ** 32 else 32
    name = f"kern{bits}." + ("dll" if sys.platform == "win32" else "so")
    try:
        lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", name))
        if lib.st_version() != 2:
            return None
        p, i64, f, i = ctypes.c_void_p, ctypes.c_int64, ctypes.c_float, ctypes.c_int
        lib.st_stack.argtypes = [p, p, p, p, i, i64, i, f, f, p, p, f, p]
        lib.st_stack.restype = i64
        lib.st_encode.argtypes = [p, i64, f, f, p]
        lib.st_encode.restype = None
        lib.st_prepare.argtypes = [p, i64, p, p, i64, i64, i64, i64, p, p, i, f, f, f, p]
        lib.st_prepare.restype = i64
        lib.st_green.argtypes = [p, p, i64, i64, i64, i64, i, f]
        lib.st_colour.argtypes = [p, p, i64, i64, i64, i64, i, i, p, p]
        lib.st_encode_plane.argtypes = [p, i64, i64, i64, p, f, f, p]
        lib.st_encode_plane.restype = None
        return lib
    except (OSError, AttributeError):
        return None


LIB = _load()


def encode(img):
    """float32 -> uint16 mit Sockel."""
    img = np.ascontiguousarray(img, np.float32)
    if LIB is None:
        return np.clip(np.nan_to_num(img) * SCALE + PEDESTAL + 0.5, 0, 65534).astype(np.uint16)
    out = np.empty(img.shape, np.uint16)
    LIB.st_encode(img.ctypes.data, img.size, SCALE, PEDESTAL, out.ctypes.data)
    return out


def encode_plane(img, plane):
    """Wie encode, addiert dabei je Farbkanal eine Ebene a + b*x + c*y (plane: 3x3)."""
    from .hardware import parallel
    img = np.ascontiguousarray(img, np.float32)
    k = np.ascontiguousarray(plane, np.float32).reshape(3, 3)
    h, w = img.shape[:2]
    if LIB is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        return encode(img + k[:, 0] + xx[..., None] * k[:, 1] + yy[..., None] * k[:, 2])
    out = np.empty(img.shape, np.uint16)
    parallel(lambda a, b: LIB.st_encode_plane(img.ctypes.data, w, a, b, k.ctypes.data, SCALE,
                                              PEDESTAL, out.ctypes.data), h)
    return out


def decode(data):
    out = data.astype(np.float32)
    out -= np.float32(PEDESTAL)
    out *= np.float32(1 / SCALE)
    return out


def _pointers(arrays):
    return (ctypes.c_void_p * len(arrays))(*[a.ctypes.data for a in arrays])


def mad_scale(n, _cache={}):
    """Faktor MAD -> Sigma für genau n Werte (bei wenigen Bildern weicht er von 1,4826 ab)."""
    n = min(n, 64)
    if n < 3:
        return 1.4826
    if n not in _cache:
        x = np.random.default_rng(0).standard_normal((40000, n))
        mad = np.median(np.abs(x - np.median(x, axis=1, keepdims=True)), axis=1)
        _cache[n] = float(1 / np.median(mad))
    return _cache[n]


def stack(frames, valid, offsets, weights, method, kappa, model, strong=None, strong_kappa=4.0,
          want_result=True):
    """Stapelt n Streifen (h, w, 3) uint16. Ergebnis: (float32-Bild oder None, Zahl Verworfener).

    valid: n Masken (h, w) uint8; offsets: (n, 3) in 16-Bit-Einheiten; model: (3, 2) mit
    Varianz = a + b * Wert; strong: optional n Masken, in denen starke Ausreißer markiert werden.
    """
    n, shape = len(frames), frames[0].shape
    offsets = np.ascontiguousarray(np.round(offsets), np.int32)
    weights = np.ascontiguousarray(weights, np.float32)
    model = np.ascontiguousarray(model, np.float32)
    if LIB is None:
        return _stack_numpy(frames, valid, offsets, weights, method, kappa, model, strong,
                            strong_kappa, want_result)
    out = np.empty(shape, np.float32) if want_result else None
    r = LIB.st_stack(_pointers(frames), _pointers(valid), offsets.ctypes.data, weights.ctypes.data,
                     n, shape[0] * shape[1], METHOD[method], kappa, mad_scale(n),
                     model.ctypes.data, _pointers(strong) if strong is not None else None,
                     strong_kappa, out.ctypes.data if want_result else None)
    if r < 0:
        raise MemoryError("Zu wenig Speicher beim Stapeln." if r == -2 else "Zu viele Bilder.")
    if want_result:
        out = (out - np.float32(PEDESTAL)) * np.float32(1 / SCALE)
    return out, int(r)


def _median(data, count):
    """Median entlang Achse 0; ungültige Werte sind +inf und zählen nicht."""
    ordered = np.sort(data, axis=0)
    lo = np.take_along_axis(ordered, np.maximum(count - 1, 0)[None] // 2, axis=0)[0]
    hi = np.take_along_axis(ordered, np.minimum(count // 2, len(data) - 1)[None], axis=0)[0]
    return (lo + hi) * 0.5


def _stack_numpy(frames, valid, offsets, weights, method, kappa, model, strong, strong_kappa, want):
    data = np.stack(frames).astype(np.float32) + offsets[:, None, None, :].astype(np.float32)
    np.clip(data, 0, 65534, out=data)
    keep = np.repeat(np.stack(valid).astype(bool)[..., None], 3, axis=3)
    data[~keep] = np.inf
    count = keep.sum(axis=0)
    first = int(count.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        if method == "median":
            m = np.where(count > 0, _median(data, count), np.nan)
            return ((m - PEDESTAL) / SCALE).astype(np.float32), 0
        if method == "sigma":
            scale = mad_scale(len(data))
            for it in range(4):
                med = _median(data, count)
                dev = np.abs(data - med)
                dev[~keep] = np.inf
                sigma = np.maximum(scale * _median(dev, count),
                                   np.sqrt(np.maximum(model[:, 0] + model[:, 1] * med, 1)))
                enough = count >= 3
                if it == 0 and strong is not None:
                    for s, d, k in zip(strong, data, keep):
                        s |= (k & enough & (d > med + strong_kappa * sigma)).any(axis=2)
                bad = keep & enough & (dev > kappa * sigma)
                if not bad.any():
                    break
                keep &= ~bad
                data[bad] = np.inf
                count = keep.sum(axis=0)
        if not want:
            return None, first - int(count.sum())
        w = keep * weights[:, None, None, None]
        m = (np.where(keep, data, 0) * w).sum(axis=0) / w.sum(axis=0)
    return ((m - PEDESTAL) / SCALE).astype(np.float32), first - int(count.sum())

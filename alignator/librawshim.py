"""LibRaw über eine kleine C-Schnittstelle; bietet die hier benutzten Teile von rawpy.

So ist auf allen Systemen derselbe, neueste LibRaw-Stand enthalten.
"""
import ctypes as C
import os
import sys
from types import SimpleNamespace

import numpy as np

_name = f"libraw{64 if sys.maxsize > 2 ** 32 else 32}." + ("dll" if sys.platform == "win32" else "so")
_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", _name)
_lib = None


class _Info(C.Structure):
    _fields_ = [(n, C.c_int32) for n in ("raw_w", "raw_h", "top", "left", "w", "h", "flip", "colors",
                                         "bayer", "white")] + [
        ("pattern", C.c_int32 * 4), ("mosaic", C.c_int32), ("black", C.c_float * 4), ("wb", C.c_float * 4),
        ("cam_xyz", C.c_float * 12), ("focal", C.c_float), ("aperture", C.c_float),
        ("shutter", C.c_float), ("iso", C.c_float), ("range", C.c_float * 4),
        ("cdesc", C.c_char * 8), ("lens", C.c_char * 128), ("make", C.c_char * 64),
        ("model", C.c_char * 64), ("time", C.c_int32 * 6)]


def available():
    global _lib
    if _lib is None and os.path.exists(_path):
        try:
            lib = C.CDLL(_path)
        except OSError:
            return False
        P, I = C.c_void_p, C.c_int
        lib.lr_open.argtypes, lib.lr_open.restype = [C.c_char_p, C.POINTER(I)], P
        lib.lr_close.argtypes = [P]
        lib.lr_error.argtypes, lib.lr_error.restype = [I], C.c_char_p
        lib.lr_info.argtypes = [P, C.POINTER(_Info)]
        lib.lr_raw.argtypes, lib.lr_raw.restype = [P], P
        lib.lr_process.argtypes = [P, I, I, P, C.POINTER(I), C.POINTER(I), C.POINTER(P), C.POINTER(I)]
        lib.lr_process.restype = P
        lib.lr_free.argtypes = [P]
        lib.lr_version.restype = C.c_char_p
        _lib = lib
    return _lib is not None


def version():
    return _lib.lr_version().decode() if available() else ""


class ColorSpace:
    sRGB = 1


class RawPy:
    def __init__(self, path):
        err = C.c_int()
        self._h = _lib.lr_open(os.fspath(path).encode("utf-8"), C.byref(err))
        if not self._h:
            raise ValueError(_lib.lr_error(err.value).decode("ascii", "replace"))
        i = self._info = _Info()
        _lib.lr_info(self._h, C.byref(i))
        self.black_level_per_channel = [float(v) for v in i.black]
        self.camera_whitebalance = [float(v) for v in i.wb]
        self.white_level = i.white
        self.rgb_xyz_matrix = np.array(i.cam_xyz, np.float32).reshape(4, 3)
        self.color_desc = bytes(i.cdesc)[:4]
        self.sizes = SimpleNamespace(flip=i.flip)
        self.other = SimpleNamespace(focal_length=i.focal, aperture=i.aperture, shutter_speed=i.shutter,
                                     iso_speed=i.iso,
                                     time=list(i.time) if i.time[0] else None)
        self.lens = SimpleNamespace(model=i.lens.decode("utf-8", "replace").strip(),
                                    range=[float(v) for v in i.range])
        self.make = i.make.decode("utf-8", "replace").strip()
        self.model = i.model.decode("utf-8", "replace").strip()
        self.raw_pattern = np.array(i.pattern).reshape(2, 2) if i.bayer else None

    @property
    def raw_image_visible(self):
        i = self._info
        ptr = _lib.lr_raw(self._h)
        if not ptr or not i.mosaic:  # sRAW, Foveon, Super-CCD: kein einfaches Mosaik
            return np.zeros((i.h, i.w, 3), np.uint16)
        full = np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_uint16)), (i.raw_h, i.raw_w))
        return full[i.top:i.top + i.h, i.left:i.left + i.w]

    @property
    def raw_colors_visible(self):
        i = self._info
        p = np.array(i.pattern, np.uint8).reshape(2, 2)
        return np.tile(p, (i.h // 2 + 1, i.w // 2 + 1))[:i.h, :i.w]

    def postprocess(self, half_size=False, user_flip=-1, user_wb=None, **_):
        w, h, err, data = C.c_int(), C.c_int(), C.c_int(), C.c_void_p()
        wb = None if user_wb is None else (C.c_float * 4)(*user_wb)
        m = _lib.lr_process(self._h, int(half_size), user_flip, wb, C.byref(w), C.byref(h), C.byref(data),
                            C.byref(err))
        if not m:
            raise ValueError(_lib.lr_error(err.value).decode("ascii", "replace"))
        try:
            src = C.cast(data, C.POINTER(C.c_uint16))
            return np.ctypeslib.as_array(src, (h.value, w.value, 3)).copy()
        finally:
            _lib.lr_free(m)

    def close(self):
        if self._h:
            _lib.lr_close(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def imread(path):
    return RawPy(path)

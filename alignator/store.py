"""Speicher für Bildstapel: im RAM, wenn genug frei ist, sonst in temporären Dateien."""
import ctypes
import os
import shutil
import sys
import tempfile

import numpy as np



def available_ram():
    """Freier Arbeitsspeicher in Byte; bei 32 Bit begrenzt durch den Adressraum."""
    free = memory_info()[1]
    return min(free, 640 << 20) if sys.maxsize < 2 ** 32 else free


def memory_info():
    """(Arbeitsspeicher gesamt, frei) in Byte, vorsichtig geschätzt."""
    try:
        if sys.platform == "win32":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "ptotal", "pavail",
                                                      "vtotal", "vavail", "ext")]
            s = Status(length=ctypes.sizeof(Status))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return int(s.total), int(min(s.avail, s.pavail)) or 2 << 30
        with open("/proc/meminfo") as f:
            info = dict(line.split(":") for line in f)
        return tuple(int(info[k].split()[0]) * 1024 for k in ("MemTotal", "MemAvailable"))
    except (OSError, KeyError, ValueError, AttributeError):
        return 4 << 30, 2 << 30


class Cube:
    """n Bilder (h, w, 3) als uint16 plus Gültigkeitsmaske, streifenweise lesbar."""

    def __init__(self, n, h, w, in_ram, folder):
        self.n, self.h, self.w = n, h, w
        self.valid = [None] * n
        self.frames = [None] * n if in_ram else None
        self.dir = None
        if not in_ram:
            os.makedirs(folder, exist_ok=True)
            need = n * h * w * 6
            if shutil.disk_usage(folder).free < need * 1.05:
                raise ValueError(f"Zu wenig freier Speicherplatz für Zwischendateien "
                                 f"({need / 1e9:.1f} GB nötig). Unter „Leistung und Hardware“ "
                                 "lässt sich ein anderer Ordner wählen.")
            self.dir = tempfile.mkdtemp(prefix="alignator-", dir=folder)

    def _path(self, i):
        return os.path.join(self.dir, f"{i}.bin")

    def put(self, i, data, valid):
        """data: uint16 aus kernel.encode / encode_plane."""
        if self.frames is not None:
            self.frames[i] = data
        else:
            data.tofile(self._path(i))
        self.valid[i] = np.packbits(valid, axis=1)

    def set_valid(self, i, valid):
        self.valid[i] = np.packbits(valid, axis=1)

    def rows(self, i, y, r):
        if self.frames is not None:
            return self.frames[i][y:y + r]
        return np.fromfile(self._path(i), np.uint16, r * self.w * 3,
                           offset=y * self.w * 6).reshape(r, self.w, 3)

    def valid_rows(self, i, y, r):
        return np.unpackbits(self.valid[i][y:y + r], axis=1, count=self.w)

    def drop(self, i):
        self.valid[i] = None
        if self.frames is not None:
            self.frames[i] = None
        elif os.path.exists(self._path(i)):
            os.remove(self._path(i))

    def close(self):
        self.frames, self.valid = None, []
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

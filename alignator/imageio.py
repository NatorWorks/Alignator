"""Bilder lesen und schreiben. Intern: float32, linear, sRGB-Primärfarben, 0..1, HxWx3."""
import os
import re
import struct

import cv2
import numpy as np
import tifffile
from PIL import Image

from . import librawshim as rawpy
from .hardware import parallel

if not rawpy.available():
    try:  # Ersatz, falls die mitgelieferte Bibliothek nicht lädt
        import rawpy
    except ImportError:  # TIFF/JPEG/PNG/FITS funktionieren weiterhin
        rawpy = None

# Canon, Nikon, Sony, Fujifilm, Olympus/OM System, Panasonic, Pentax, Samsung, Sigma, Leica, Hasselblad,
# Phase One, Mamiya, Epson, Minolta, Kodak, Casio, Ricoh, GoPro; DNG von allen
RAW_EXT = {".cr2", ".cr3", ".crw", ".crn", ".nef", ".nefx", ".nrw", ".arw", ".arq", ".sr2", ".srf",
           ".raf", ".orf", ".ori", ".rw2", ".raw", ".pef", ".ptx", ".srw", ".x3f", ".rwl", ".dng",
           ".3fr", ".fff", ".iiq", ".mos", ".mef", ".erf", ".mrw", ".kdc", ".dcr", ".bay", ".gpr"}
IMG_EXT = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".fit", ".fits", ".fts"}
ALL_EXT = RAW_EXT | IMG_EXT
SAVE_EXT = {".tif", ".tiff", ".fits", ".fit", ".jpg", ".jpeg", ".png", ".dng"}


def ext(path):
    return os.path.splitext(path)[1].lower()


def imread(path, flags):
    """cv2.imread, das unter Windows auch Umlaute im Pfad verträgt."""
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, flags) if len(data) else None


def is_raw(path):
    return ext(path) in RAW_EXT


def by_rows(func, img, rows=256):
    """Wendet func streifenweise auf allen Prozessorkernen an (gleiche Form bleibt erhalten)."""
    out = np.empty(img.shape, np.float32)

    def work(a, b):
        out[a:b] = func(img[a:b])

    parallel(work, len(img), rows)
    return out


def srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055).astype(np.float32)


def open_raw(path):
    if rawpy is None:
        raise RuntimeError("Für RAW-Dateien fehlt die Bibliothek LibRaw.")
    try:
        return rawpy.imread(path)
    except Exception as e:
        raise ValueError(f"RAW-Datei nicht lesbar: {os.path.basename(path)} ({e})") from e


def develop_raw(raw, flip=None, half=False, white_balance=None):
    """Demosaicing linear mit dem Weißabgleich der Kamera oder dem angegebenen."""
    kw = dict(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True,
              output_color=rawpy.ColorSpace.sRGB, half_size=half)
    if flip is not None:
        kw["user_flip"] = flip
    if white_balance is not None:
        kw.update(use_camera_wb=False, user_wb=list(white_balance))
    # Feste Sättigungsgrenze, damit alle Aufnahmen gleich skaliert werden
    kw["adjust_maximum_thr"] = 0.0
    return raw.postprocess(**kw).astype(np.float32) / 65535.0


def _read_fits(path):
    with open(path, "rb") as f:
        header = {}
        done = False
        while not done:
            block = f.read(2880)
            if len(block) < 2880:
                raise ValueError("Ungültige FITS-Datei: " + path)
            for i in range(0, 2880, 80):
                card = block[i:i + 80].decode("ascii", "replace")
                key = card[:8].strip()
                if key == "END":
                    done = True
                    break
                if card[8:10] == "= ":
                    header[key] = card[10:].split("/")[0].strip().strip("'").strip()
        bitpix, naxis = int(header["BITPIX"]), int(header["NAXIS"])
        shape = [int(header[f"NAXIS{i}"]) for i in range(naxis, 0, -1)]
        dtype = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}[bitpix]
        data = np.frombuffer(f.read(int(np.prod(shape)) * abs(bitpix) // 8), dtype).reshape(shape)
    data = data.astype(np.float32) * float(header.get("BSCALE", 1)) + float(header.get("BZERO", 0))
    if bitpix > 0:
        data /= float(2 ** bitpix - 1)
    elif data.max() > 1.5:
        data /= 65535.0
    if data.ndim == 3:
        data = np.moveaxis(data, 0, -1)
    return data[::-1].copy()


def read_image(path, flip=None, half=False):
    """Liest eine beliebige unterstützte Datei als lineares RGB-float32."""
    e = ext(path)
    if e in RAW_EXT:
        with open_raw(path) as raw:
            return develop_raw(raw, flip, half)
    if e in (".fit", ".fits", ".fts"):
        img = _read_fits(path)
    else:
        if e in (".tif", ".tiff"):
            try:
                a = tifffile.imread(path)
            except ValueError:  # z. B. LZW-Kompression, die tifffile allein nicht kann
                a = imread(path, cv2.IMREAD_UNCHANGED)
                if a is None:
                    raise
                if a.ndim == 3:
                    a = a[:, :, 2::-1]
            if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[2] > 4:
                a = np.moveaxis(a, 0, -1)
        else:
            a = imread(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
            if a is None:
                raise ValueError("Datei nicht lesbar: " + path)
            if a.ndim == 3:
                a = a[:, :, 2::-1]
        if a.dtype in (np.uint8, np.uint16):  # Tabelle: schnell und speichersparend
            top = np.iinfo(a.dtype).max
            img = srgb_to_linear(np.arange(top + 1, dtype=np.float32) / top)[a]
        else:
            img = srgb_to_linear(a.astype(np.float32))
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    img = np.ascontiguousarray(img[:, :, :3], np.float32)
    if half:
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return img


def shot_info(path):
    """Kamera, Objektiv, Brennweite und Blende aus den Bilddaten (EXIF und Herstellerangaben)."""
    info = {"make": "", "model": "", "lens": "", "focal": None, "aperture": None, "range": None}

    def number(v):
        try:
            v = float(v)
            return v if 0 < v < 5000 else None
        except (TypeError, ValueError, ZeroDivisionError, IndexError):
            return None

    if not is_raw(path):
        return info
    try:
        with open_raw(path) as raw:
            info["focal"], info["aperture"] = number(raw.other.focal_length), number(raw.other.aperture)
            info["make"], info["model"] = getattr(raw, "make", ""), getattr(raw, "model", "")
            info["lens"] = raw.lens.model if re.search(r"\d", raw.lens.model) else ""
            span = getattr(raw.lens, "range", None)
            if span and span[0] > 0:
                info["range"] = [span[0], max(span[1], span[0]), span[2], span[3]]
    except (ValueError, RuntimeError):
        pass
    return info


def camera_data(raw):
    """Alles, was ein RAW-Konverter über eine geöffnete Aufnahme wissen will."""
    o = raw.other
    info = {"make": getattr(raw, "make", ""), "model": getattr(raw, "model", ""),
            "lens": getattr(raw.lens, "model", ""), "focal": o.focal_length, "aperture": o.aperture,
            "shutter": o.shutter_speed, "iso": o.iso_speed, "time": getattr(o, "time", None)}
    wb, matrix = np.array(raw.camera_whitebalance, float), np.array(raw.rgb_xyz_matrix, float)
    # nur Kameras mit den drei Farben Rot, Grün, Blau
    if (wb[:3] > 0).all() and np.isfinite(matrix).all() and bytes(raw.color_desc)[:3] == b"RGB" \
            and abs(np.linalg.det(matrix[:3])) > 1e-4 and not np.any(matrix[3:]):
        info["matrix"], info["wb"] = matrix[:3], wb[:3]
    return info


def colour_temperature(matrix, wb):
    """Farbtemperatur in Kelvin, auf die der Weißabgleich eingestellt ist; None, wenn nicht bestimmbar."""
    try:
        x, y, z = np.linalg.solve(np.asarray(matrix, float), 1 / np.asarray(wb, float)[:3])
    except (np.linalg.LinAlgError, ValueError):
        return None
    total = x + y + z
    if not total > 0:
        return None
    n = (x / total - 0.3320) / (0.1858 - y / total)  # Näherung nach McCamy
    k = 449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33
    return float(k) if 1500 < k < 25000 else None


def white_balance_mode(path):
    """'auto' oder 'manual' laut EXIF einer RAW-Datei mit TIFF-Aufbau, sonst ''."""
    try:
        with open(path, "rb") as f:
            head = f.read(8)
            order = {b"II": "<", b"MM": ">"}.get(head[:2])
            if not order:
                return ""

            def entries(start):
                f.seek(start)
                count = struct.unpack(order + "H", f.read(2))[0]
                if count > 500:
                    return {}
                raw = f.read(12 * count)
                return {struct.unpack_from(order + "H", raw, 12 * i)[0]: raw[12 * i + 8:12 * i + 12]
                        for i in range(len(raw) // 12)}

            first = entries(struct.unpack(order + "I", head[4:])[0])
            if 0x8769 not in first:
                return ""
            exif = entries(struct.unpack(order + "I", first[0x8769])[0])
            if 0xA403 in exif:
                return {0: "auto", 1: "manual"}.get(struct.unpack(order + "H", exif[0xA403][:2])[0], "")
    except (OSError, struct.error):
        pass
    return ""


def photo_data(path):
    """Aufnahmedaten jeder lesbaren Datei; Unbekanntes fehlt oder ist leer. 'size' ist (Breite, Höhe)."""
    if is_raw(path):
        try:
            with open_raw(path) as raw:
                info = camera_data(raw)
                h, w = raw.raw_image_visible.shape[:2]
                info["size"] = (h, w) if raw.sizes.flip in (5, 6) else (w, h)
        except (ValueError, RuntimeError):
            return {}
        info["wb_mode"] = white_balance_mode(path)
        return info
    try:
        with Image.open(path) as im:
            ex, info = im.getexif(), {"size": im.size}
            sub = ex.get_ifd(0x8769)

            def number(tag):
                v = sub.get(tag, ex.get(tag))
                v = v[0] if isinstance(v, (tuple, list)) and v else v
                try:
                    return float(v)
                except (TypeError, ValueError, ZeroDivisionError):
                    return None

            for name, tag in (("shutter", 0x829A), ("aperture", 0x829D), ("iso", 0x8827), ("focal", 0x920A)):
                info[name] = number(tag)
            clean = lambda v: str(v).replace("\0", "").strip() if v else ""
            info.update(make=clean(ex.get(0x010F)), model=clean(ex.get(0x0110)), lens=clean(sub.get(0xA434)))
            info["wb_mode"] = {0: "auto", 1: "manual"}.get(sub.get(0xA403), "")
            stamp = re.findall(r"\d+", clean(sub.get(0x9003) or ex.get(0x0132)))
            info["time"] = [int(x) for x in stamp[:6]] if len(stamp) >= 6 else None
            return info
    except Exception:  # FITS und Unbekanntes: keine Aufnahmedaten
        return {}


def seconds_text(t):
    """0.004 -> '1/250 s', 2.5 -> '2,5 s', 200 -> '3 min 20 s'."""
    if not t or t <= 0:
        return ""
    if t < 0.3:
        return f"1/{round(1 / t)} s"
    if t < 60:
        return f"{t:.{2 if t < 1 else 1}f}".rstrip("0").rstrip(".") + " s"
    whole = round(t)
    parts = [(whole // 3600, "h"), (whole // 60 % 60, "min"), (whole % 60, "s")]
    return " ".join(f"{n} {unit}" for n, unit in parts if n)


def stack_summary(info):
    """Kurze Beschreibung des Stapels für die Bilddatei."""
    if not info.get("frames"):
        return ""
    text = f"Alignator: {info['frames']} frames"
    if info.get("total"):
        text += f", total exposure {info['total']:g} s"
    return text


def camera_info(path):
    """camera_data() einer Datei; {} bei fertigen Bildern."""
    if not is_raw(path):
        return {}
    try:
        with open_raw(path) as raw:
            return camera_data(raw)
    except (ValueError, RuntimeError):
        return {}


def exposure_info(path):
    """(Belichtungszeit, ISO) aus den Bilddaten, soweit lesbar, sonst (None, None)."""
    if is_raw(path):
        try:
            with open_raw(path) as raw:
                return raw.other.shutter_speed or None, raw.other.iso_speed or None
        except (ValueError, RuntimeError):
            return None, None
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
            t = sub.get(0x829A, ex.get(0x829A))
            iso = sub.get(0x8827, ex.get(0x8827))
            if isinstance(iso, (tuple, list)):
                iso = iso[0]
            return (float(t) if t else None, float(iso) if iso else None)
    except Exception:
        return (None, None)


# ---------- Ausgabe ----------
# Lineares sRGB -> lineares Adobe RGB (beide D65)
SRGB_TO_ADOBE = np.array([[0.71516, 0.28484, 0.0],
                          [0.0, 1.0, 0.0],
                          [0.0, 0.04117, 0.95883]], np.float32)

_PRIMARIES_D50 = {
    "srgb": ((0.43607, 0.22249, 0.01392), (0.38515, 0.71687, 0.09710), (0.14307, 0.06061, 0.71410)),
    "adobe": ((0.60974, 0.31111, 0.01947), (0.20528, 0.62567, 0.06087), (0.14919, 0.06322, 0.74457)),
}


def icc_profile(space):
    """Kleines ICC-v2-Matrixprofil für 'srgb', 'adobe' oder 'linear'."""
    prim = _PRIMARIES_D50["adobe" if space == "adobe" else "srgb"]

    def s15(v):
        return struct.pack(">i", int(round(v * 65536)))

    def xyz(v):
        return b"XYZ \0\0\0\0" + b"".join(s15(c) for c in v)

    if space == "srgb":
        x = np.linspace(0, 1, 1024)
        vals = np.round(srgb_to_linear(x) * 65535).astype(">u2")
        curve = b"curv\0\0\0\0" + struct.pack(">I", 1024) + vals.tobytes()
    else:
        gamma = 2.19921875 if space == "adobe" else 1.0
        curve = b"curv\0\0\0\0" + struct.pack(">IH", 1, int(round(gamma * 256)))
    name = {"srgb": "sRGB", "adobe": "Adobe RGB compatible", "linear": "Linear sRGB"}[space].encode()
    desc = b"desc\0\0\0\0" + struct.pack(">I", len(name) + 1) + name + b"\0" + b"\0" * 78
    tags = [(b"desc", desc), (b"cprt", b"text\0\0\0\0CC0\0"), (b"wtpt", xyz((0.9642, 1.0, 0.8249))),
            (b"rXYZ", xyz(prim[0])), (b"gXYZ", xyz(prim[1])), (b"bXYZ", xyz(prim[2])),
            (b"rTRC", curve), (b"gTRC", curve), (b"bTRC", curve)]
    offset = 128 + 4 + 12 * len(tags)
    table, body = struct.pack(">I", len(tags)), b""
    for sig, data in tags:
        table += sig + struct.pack(">II", offset + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    header = bytearray(128)
    header[0:4] = struct.pack(">I", 128 + len(table) + len(body))
    header[8:12] = b"\x02\x10\0\0"
    header[12:24] = b"mntrRGB XYZ "
    header[36:40] = b"acsp"
    header[68:80] = s15(0.9642) + s15(1.0) + s15(0.8249)
    return bytes(header) + table + body


def encode(img, space):
    """Lineares internes Bild -> Zielfarbraum mit Tonkurve."""
    if space == "adobe":
        return by_rows(lambda a: np.power(np.clip(cv2.transform(a, SRGB_TO_ADOBE), 0, 1),
                                          np.float32(1 / 2.19921875)), img)
    if space == "linear":
        return np.clip(img, 0, 1)
    return by_rows(linear_to_srgb, img)


def write_image(path, img, space="srgb", info=None):
    """info: Aufnahmedaten aus camera_info(), sie kommen nur ins DNG."""
    e = ext(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if e in (".fit", ".fits"):
        _write_fits(path, img)
        return
    if e == ".dng":
        _write_dng(path, img, info or {})
        return
    enc = encode(img, space)
    if e in (".tif", ".tiff"):
        icc = icc_profile(space)
        tifffile.imwrite(path, np.round(enc * 65535).astype(np.uint16), photometric="rgb",
                         description=stack_summary(info or {}) or None, metadata=None,
                         extratags=[(34675, "B", len(icc), icc, False)])
    elif e in (".jpg", ".jpeg"):
        Image.fromarray(np.round(enc * 255).astype(np.uint8)).save(
            path, quality=95, subsampling=0, icc_profile=icc_profile(space))
    elif e == ".png":
        ok, data = cv2.imencode(".png", np.round(enc[:, :, ::-1] * 65535).astype(np.uint16))
        if not ok:
            raise IOError("Konnte nicht schreiben: " + path)
        data.tofile(path)
    else:
        raise ValueError("Unbekanntes Ausgabeformat: " + e)


XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                        [-0.9692660, 1.8760108, 0.0415560],
                        [0.0556434, -0.2040259, 1.0572252]])
SRGB_TO_XYZ = np.array([[0.412453, 0.357580, 0.180423],
                        [0.212671, 0.715160, 0.072169],
                        [0.019334, 0.119193, 0.950227]])


def baseline_exposure(img):
    """Um wie viele Blenden ein RAW-Konverter das Bild beim Öffnen heller zeigen soll (0..3)."""
    med = float(np.median(img[::8, ::8].max(axis=2)))
    return float(np.clip(np.log2(0.045 / max(med, 1e-5)), 0, 3))


def _write_dng(path, img, info):
    """Lineares 16-Bit-DNG für RAW-Konverter.

    Mit Aufnahmedaten liegt das Bild im Farbraum der Kamera und ohne Weißabgleich vor, wie bei einer
    echten RAW-Datei: Weißabgleich und Kameraprofil lassen sich im Konverter noch frei wählen, und
    Farben außerhalb von sRGB bleiben erhalten. Sonst gelten die sRGB-Primärfarben.
    """
    if "matrix" in info:
        matrix = info["matrix"]
        to_rgb = matrix @ SRGB_TO_XYZ
        to_rgb = to_rgb / to_rgb.sum(axis=1, keepdims=True)
        neutral = info["wb"].min() / info["wb"]
        to_camera = (neutral[:, None] * to_rgb).astype(np.float32)
    else:
        matrix, neutral, to_camera = XYZ_TO_SRGB, np.ones(3), np.eye(3, dtype=np.float32)
    h, w = img.shape[:2]
    data = np.empty((h, w, 3), "<u2")

    def work(a, b):
        data[a:b] = np.clip(cv2.transform(img[a:b], to_camera) * 65535 + 0.5, 0, 65535)

    parallel(work, h, 256)
    make, model = info.get("make", ""), info.get("model", "")
    camera = model if model.lower().startswith(make.lower()) else f"{make} {model}".strip()
    stamp = "{:04d}:{:02d}:{:02d} {:02d}:{:02d}:{:02d}".format(*info["time"]) if info.get("time") else ""
    exif = [(33434, "R", info.get("shutter")), (33437, "R", info.get("aperture")),
            (34855, "H", int(min(info.get("iso") or 0, 65535))), (36864, "U", b"0230"),
            (36867, "s", stamp), (37386, "R", info.get("focal")), (42036, "s", info.get("lens"))]
    main = [(254, "I", 0), (256, "I", w), (257, "I", h), (258, "H", (16, 16, 16)), (259, "H", 1),
            (262, "H", 34892), (270, "s", stack_summary(info)), (271, "s", make or "Alignator"), (272, "s", camera or "Alignator"),
            (273, "I", 0), (274, "H", 1), (277, "H", 3), (278, "I", h), (279, "I", data.nbytes),
            (284, "H", 1), (305, "s", "Alignator"), (306, "s", stamp), (34665, "I", 0),
            (50706, "B", (1, 4, 0, 0)), (50707, "B", (1, 1, 0, 0)), (50708, "s", camera or "Alignator"),
            (50714, "H", (0, 0, 0)), (50717, "H", (65535,) * 3), (50721, "r", matrix.ravel()),
            (50728, "R", neutral), (50730, "r", baseline_exposure(img)), (50778, "H", 21)]
    main = [t for t in main if not (t[1] == "s" and not t[2])]
    exif = [t for t in exif if t[2]]

    def ifd(entries, start):
        """Verzeichnis samt ausgelagerter Werte, das an der Stelle 'start' in der Datei steht."""
        table, extra = struct.pack("<H", len(entries)), b""
        behind = start + 2 + 12 * len(entries) + 4
        for tag, kind, value in entries:
            if kind == "s":
                raw = value.encode("ascii", "replace") + b"\0"
                code, count = 2, len(raw)
            elif kind == "U":
                raw, code, count = value, 7, len(value)
            else:
                values = np.atleast_1d(value)
                count = len(values)
                if kind in "Rr":
                    top = float(np.abs(values).max())
                    k = 1000000 if top < 2000 else 100
                    pairs = [v for x in values for v in (int(round(float(x) * k)), k)]
                    raw = struct.pack("<%d%s" % (2 * count, "I" if kind == "R" else "i"), *pairs)
                    code = 5 if kind == "R" else 10
                else:
                    raw = struct.pack("<%d%s" % (count, kind), *(int(x) for x in values))
                    code = {"B": 1, "H": 3, "I": 4}[kind]
            if len(raw) > 4:
                place = struct.pack("<I", behind + len(extra))
                extra += raw + b"\0" * (len(raw) % 2)
            else:
                place = raw.ljust(4, b"\0")
            table += struct.pack("<HHI", tag, code, count) + place
        return table + b"\0\0\0\0" + extra

    first = len(ifd(main, 8))
    second = len(ifd(exif, 8 + first))
    pixels = (8 + first + second + 15) // 16 * 16
    if pixels + data.nbytes >= 2 ** 32:
        raise ValueError("Das Bild ist für DNG zu groß. Bitte als FITS speichern.")
    places = {273: pixels, 34665: 8 + first}
    main = [(t, k, places.get(t, v)) for t, k, v in main]
    with open(path, "wb") as f:
        f.write((b"II*\0" + struct.pack("<I", 8) + ifd(main, 8) + ifd(exif, 8 + first)).ljust(pixels, b"\0"))
        f.write(memoryview(data).cast("B"))


def _write_fits(path, img):
    h, w = img.shape[:2]

    def card(k, v):
        return f"{k:<8}= {v:>20}".ljust(80)

    hdr = "".join([card("SIMPLE", "T"), card("BITPIX", -32), card("NAXIS", 3), card("NAXIS1", w),
                   card("NAXIS2", h), card("NAXIS3", 3), "END".ljust(80)])
    data = np.moveaxis(img[::-1], -1, 0).astype(">f4").tobytes()
    with open(path, "wb") as f:
        f.write(hdr.ljust(2880).encode("ascii"))
        f.write(data + b"\0" * (-len(data) % 2880))

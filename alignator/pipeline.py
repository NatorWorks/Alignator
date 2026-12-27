"""Gesamter Ablauf vom Einlesen bis zur fertigen Datei."""
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from threading import Lock

import cv2
import numpy as np

from . import ai, align, denoise, gpu, hardware, kernel, lens, post, sky
from . import imageio as io
from .calibrate import Calibrator
from .store import Cube, available_ram

MODES = {
    "align": "Sterne ausrichten und stapeln",
    "freeze": "Boden einfrieren",
    "accumulate": "Akkumulieren (Licht addieren)",
    "trails": "Startrails",
    "align_only": "Nur ausrichten",
}
METHODS = {"sigma": "Sigma-Clipping (beste Pixel)", "mean": "Mittelwert", "median": "Median"}


@dataclass
class Settings:
    lights: list = field(default_factory=list)
    base: str = ""
    darks: list = field(default_factory=list)
    flats: list = field(default_factory=list)
    output: str = "ergebnis.tif"  # leer: nur im Speicher halten (Pipeline.result)
    mode: str = "align"
    method: str = "sigma"
    kappa: float = 2.5
    sky: str = "full"             # full | auto | boundary | mask
    boundary: list = field(default_factory=list)
    gradient: float = 0.02
    mask_file: str = ""
    distortion: str = "complex"   # off | lens | complex
    hot_pixels: bool = True
    homogenize_flats: bool = False
    unify_exposure: bool = False
    weighting: bool = True
    min_quality: float = 0.0      # 0 = alle Bilder behalten
    auto_brightness: bool = False
    hdr: bool = False
    light_pollution: str = "off"  # off | deepsky | uneven | iaa
    lp_strength: float = 0.5
    neutralize: bool = False
    milky_way: float = 0.0        # Milchstraße hervorheben 0..1
    star_enhance: float = 0.0
    denoise: bool = False
    ai_denoise: float = 0.0       # KI-Entrauschen 0..1
    merge_pixels: bool = False
    upscale2: bool = False
    color_space: str = "srgb"     # srgb | adobe | linear
    trail_fade: float = 0.0       # Kometen-Effekt 0..1
    trail_fill: bool = True       # Lücken zwischen Aufnahmen schließen
    timelapse: int = 0            # Anzahl Bilder pro Zeitraffer-Einzelbild
    timelapse_step: int = 1
    video: bool = False
    fps: int = 25
    ram_mb: int = 0               # 0 = automatisch
    use_ai: bool = True
    ai_team: bool = True          # Himmelsmaske mit mehreren KIs in voller Auflösung verfeinern
    local_norm: bool = True       # Helligkeitsverläufe (Mond, Dunst) je Bild angleichen
    temp_dir: str = ""
    cores: int = 0                # Prozessorkerne, 0 = ausgewogene Voreinstellung
    gpu: bool = False             # Grafikkarte zum Ausrichten und Stapeln benutzen
    gpu_name: str = ""            # leer = schnellste gefundene
    gpu_use: dict = field(default_factory=dict)  # {"stack": 0.8, …}; Tempo je Aufgabe, 0 = nie; leer = für alles
    lens_correction: bool = False # Lensfun, nur bei RAW
    lens_name: str = ""           # leer = aus den Bilddaten
    lens_vignetting: bool = True

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        known = {x.name for x in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def validate(self):
        if len(self.lights) < 2:
            raise ValueError("Mindestens zwei Sternaufnahmen auswählen.")
        if self.mode not in MODES or self.method not in METHODS:
            raise ValueError("Unbekannter Modus oder unbekanntes Verfahren.")
        if self.output or self.timelapse > 1 or self.mode == "align_only":
            if io.ext(self.output) not in io.SAVE_EXT:
                raise ValueError("Ausgabe muss TIFF, FITS, JPEG, PNG oder DNG sein.")
        inputs = {os.path.abspath(p) for p in self.lights + self.darks + self.flats}
        if self.output and os.path.abspath(self.output) in inputs:
            raise ValueError("Die Ausgabedatei darf keine Eingabedatei überschreiben.")
        if self.sky == "boundary" and len(self.boundary) < 2:
            raise ValueError("Für die Grenzlinie mindestens zwei Punkte setzen.")
        if self.sky == "mask" and not self.mask_file:
            raise ValueError("Keine Maskendatei angegeben bzw. nichts gemalt.")


class Cancelled(Exception):
    pass


@dataclass
class Frame:
    """Messwerte einer Aufnahme."""
    path: str
    base: bool
    t: align.Transform = None
    stars: int = 0
    fwhm: float = 0.0
    noise: float = 1e-5
    guess_failed: bool = False
    weight: float = 1.0
    quality: float = 1.0


class Pipeline:
    def __init__(self, settings, log=print, progress=lambda f: None, cancel=lambda: False):
        self.s, self.log, self.progress, self._cancel = settings, log, progress, cancel
        self._recent, self._recent_lock, self._recent_bytes = OrderedDict(), Lock(), 0
        self.result = None  # fertiges lineares Bild
        self.info = {}      # Aufnahmedaten des Basisbilds für RAW-Konverter
        self.gpu = self.lens = self._mask_cache = None
        self._gpu_free = Lock()  # die Karte richtet immer nur ein Bild aus
        self._gpu_done = {"rows": 0, "all": 0, "warps": 0, "frames": 0, "tiles": 0}

    def check(self):
        if self._cancel():
            raise Cancelled("Abgebrochen.")

    # ---------- Vorbereitung ----------
    def run(self):
        s = self.s
        s.validate()
        hardware.set_cores(s.cores)
        cv2.setNumThreads(hardware.cores())
        if s.gpu:
            self._start_gpu()
        name = self.gpu.name if self.gpu else ""
        try:
            result = self._run()
            if name:
                self._report_gpu(name)
            return result
        finally:
            if self.gpu:
                self.gpu.close()
                self.gpu = None

    def _start_gpu(self):
        try:
            self.gpu = gpu.Gpu(self.s.gpu_name)
            self.log("Grafikkarte: " + self.gpu.name)
        except Exception as e:
            self.log(f"Grafikkarte nicht nutzbar ({e}) – der Prozessor rechnet.")

    def _on_gpu(self, job):
        """Soll die Grafikkarte diese Aufgabe übernehmen? (laut Messung, ohne Messung: ja)"""
        return bool(self.gpu) and self._gpu_speed(job) > 0

    def _gpu_speed(self, job):
        """Gemessenes Tempo der Karte im Vergleich zum ganzen Prozessor; 0 = nicht benutzen."""
        return float(self.s.gpu_use.get(job, 1.0))

    def _gpu_failed(self, error):
        """Fehler der Grafikkarte dürfen den Durchlauf nie abbrechen."""
        with self._recent_lock:
            if self.gpu:
                self.log(f"Grafikkarte ausgefallen ({type(error).__name__}) – weiter mit dem Prozessor.")
                self.gpu = None

    def _run(self):
        s = self.s
        if s.timelapse > 1 and s.mode == "align_only":
            raise ValueError("Zeitraffer geht nicht mit 'Nur ausrichten'.")
        lights = sorted(s.lights, key=lambda p: os.path.basename(p).lower())
        base = s.base if s.base in lights else lights[len(lights) // 2]
        flip = wb = None
        self.info = io.photo_data(base)
        self.used = list(lights)  # Aufnahmen, die wirklich im Ergebnis stecken
        if io.is_raw(base):
            with io.open_raw(base) as raw:
                flip = raw.sizes.flip
                wb = np.array(raw.camera_whitebalance, float)
                wb[3] = wb[3] if wb[3] > 0 else wb[1]
                wb = wb if (wb > 0).all() else None
        self.cal = Calibrator(s.darks, s.flats, s.homogenize_flats, s.hot_pixels, flip, self.check, wb,
                              self.info.get("model", ""))
        self.log(f"Basisbild: {os.path.basename(base)}")
        ref = self.cal.load(base)
        self.size = (ref.shape[1], ref.shape[0])
        self.budget = s.ram_mb * 1e6 if s.ram_mb else available_ram() * 0.75
        mask = self._mask(ref)
        if s.lens_correction:
            ref, mask = self._prepare_lens(base, ref, mask)
        if s.timelapse > 1:
            return self._timelapse(lights, mask)
        if s.mode == "align_only":
            return self._align_only(lights, base, ref, mask)
        result, mask = self._compose(lights, base, ref, mask)
        self.check()
        self.log("Nachbearbeitung …")
        self.result = self._finish(result, mask)
        self._sum_exposures(base)
        if s.output:
            io.write_image(s.output, self.result, s.color_space, self.info)
            self.log("Gespeichert: " + s.output)
        self.progress(1.0)
        return s.output

    def _sum_exposures(self, base):
        """Ergänzt die Aufnahmedaten um das, was den ganzen Stapel betrifft."""
        seen = [self.cal.exposures.get(p) or io.exposure_info(p) for p in self.used]
        times, isos = [t for t, _ in seen if t], sorted({round(i) for _, i in seen if i})
        known = {p: t for p, (t, _) in zip(self.used, seen)}
        # jede geladene Aufnahme: (Datei, Belichtungszeit oder None, steckt im Ergebnis)
        self.info["images"] = [(p, known[p] if p in known else (self.cal.exposures.get(p) or io.exposure_info(p))[0],
                                p in known) for p in sorted(self.s.lights, key=lambda p: os.path.basename(p).lower())]
        self.info.update(base=base, frames=len(self.used), isos=isos, shutters=sorted(set(times)),
                         total=sum(times) if len(times) == len(self.used) else None,
                         result_size=(self.result.shape[1], self.result.shape[0]))

    def _prepare_lens(self, base, ref, mask):
        """Objektivkorrektur vorbereiten. Beim Ausrichten wird sie mit der Sternausrichtung zu
        einer einzigen Verzerrung verbunden, damit das Bild nur einmal umgerechnet wird."""
        if not io.is_raw(base):
            self.log("Objektivkorrektur: nur für RAW-Dateien, wird übersprungen.")
            return ref, mask
        try:
            self.lens = lens.for_image(base, self.size, self.s.lens_name,
                                       self.s.lens_vignetting and not self.s.flats)
        except ValueError as e:
            self.log(f"Objektivkorrektur nicht möglich: {e}")
            return ref, mask
        self.log("Objektivkorrektur: " + self.lens.name)
        ref = self.lens.brighten(ref)
        if self.s.mode in ("trails", "accumulate"):  # hier gibt es keine Ausrichtung
            maps = align.Transform.identity(self.size).maps(lens=self.lens)
            self._lens_maps = maps
            return align.warp(ref, *maps)[0], align.warp(mask, *maps, cv2.INTER_LINEAR)[0]
        return ref, mask

    def _compose(self, paths, base, ref, mask):
        """Ein fertiges lineares Bild aus einer Gruppe von Aufnahmen: (Bild, Himmelsmaske)."""
        if self.s.mode == "trails":
            return self._trails(paths, ref, mask), mask
        if self.s.mode == "accumulate":
            return self._accumulate(paths, ref), mask
        return self._stack(paths, base, ref, mask)

    def _team(self):
        return self.s.use_ai and self.s.ai_team and ai.team_available()

    def _mask(self, ref):
        s = self.s
        if s.sky == "boundary":
            return sky.boundary_mask(s.boundary, self.size, s.gradient)
        if s.sky == "mask":
            return sky.load_mask(s.mask_file, self.size)
        if s.sky == "auto" or s.mode == "freeze":
            self.log("Himmel wird erkannt …")
            self._mask_cache = {}
            if self._team():
                # beim Stapeln mit festem Boden folgt die genaue Maske erst am rauscharmen Bild
                return sky.fine_mask(ref, None, self._mask_cache, 0, self.check, s.mode == "freeze")
            return sky.auto_mask(ref, align.detect_stars(ref), s.use_ai, None, self._mask_cache)
        return np.ones(self.size[::-1], np.float32)

    def _read(self, path):
        img = self.cal.load(path)
        if img.shape[:2] != self.size[::-1]:
            raise ValueError("Abweichende Bildgröße: " + os.path.basename(path))
        if self.lens:
            img = self.lens.brighten(img)
            if self.s.mode in ("trails", "accumulate"):
                img = align.warp(img, *self._lens_maps)[0]
        return img

    def _load(self, path):
        """Kalibriertes Bild; im Zeitraffer bleiben die letzten Bilder im Speicher."""
        if self.s.timelapse < 2:
            img = self._read(path)
        else:
            with self._recent_lock:
                data = self._recent.get(path)
                if data is not None:
                    self._recent.move_to_end(path)
            if data is not None:
                return kernel.decode(data)
            img = self._read(path)
            data = kernel.encode(img)
            with self._recent_lock:
                if path not in self._recent:
                    self._recent[path] = data
                    self._recent_bytes += data.nbytes
                while self._recent_bytes > self.budget * 0.3 and self._recent:
                    self._recent_bytes -= self._recent.popitem(last=False)[1].nbytes
        return img

    def _workers(self, reserved=0):
        """So viele Bilder gleichzeitig, wie Kerne und Speicher hergeben."""
        per_image = self.size[0] * self.size[1] * (150 if self.s.upscale2 else 60)
        fit = int((self.budget - reserved) / per_image)
        extra = 1 if self._on_gpu("warp") else 0  # ein Bild wartet nur auf die Karte
        return max(1, min(hardware.cores() + extra, fit, 12))

    # ---------- Einzelbild ----------
    def _measure(self, path, img, ref_stars, mask, is_base, guess=None):
        """Sterne finden und Lage zum Basisbild bestimmen."""
        stars = ref_stars if is_base else align.detect_stars(img, mask)
        f = Frame(path, is_base, stars=len(stars))
        f.fwhm = float(np.median(stars[:, 3])) if len(stars) else 0.0
        f.noise = self._noise(img, mask)
        f.t = align.Transform.identity(self.size) if is_base else \
            align.estimate(ref_stars, stars, self.size, self.s.distortion, guess)
        return f

    @staticmethod
    def _noise(img, mask):
        g = img[:, :, 1]
        a, b = g[1::4, ::4], g[:-1:4, ::4]
        sel = mask[1::4, ::4] > 0.5
        d = np.abs(a - b[:len(a)])
        return float(1.4826 * np.median(d[sel] if sel.any() else d) + 1e-5)

    def _normalise(self, f, img, ref_bg, sky_sel):
        """Belichtung (optional) und Himmelshelligkeit an das Basisbild angleichen."""
        if f.base:
            return img, 1.0
        gain = 1.0
        if self.s.unify_exposure:
            exp, base_exp = io.exposure_info(f.path), self.base_exp
            if all(exp) and all(base_exp):
                gain = (base_exp[0] * base_exp[1]) / (exp[0] * exp[1])
            else:
                gain = f.t.flux_ratio
        bg = np.median(img[::8, ::8][sky_sel], axis=0) * gain
        img *= np.float32(gain)  # an Ort und Stelle, spart eine Kopie des ganzen Bilds
        img += (ref_bg - bg).astype(np.float32)
        return img, float(gain)

    def _place(self, f, img, target, scale=1.0):
        """Bild in die Lage des (korrigierten) Basisbilds bringen: (uint16-Bild, Gültigkeit)."""
        if f.base and scale == 1.0 and not self.lens:
            return kernel.encode(img), np.ones(img.shape[:2], bool)
        w, h = self.size
        plane = np.zeros((3, 3))
        if self.s.local_norm and not f.base:
            plane = self._gradient(f, img, target, scale)
        self._gpu_done["frames"] += 1
        # ist die Karte gerade beschäftigt, richtet der Prozessor dieses Bild aus
        if self._on_gpu("warp") and self._gpu_free.acquire(blocking=False):
            try:
                grid, cell = f.t.grid(scale, lens=self.lens)
                out = self.gpu.warp(img, grid, cell, (int(round(w * scale)), int(round(h * scale))), plane)
                mx, my = f.t.maps(scale / 4, cell=64, lens=self.lens)
                valid = align.inside(mx, my, w, h).astype(np.uint8)
                valid = cv2.resize(valid, out.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                self._gpu_done["warps"] += 1
                return out, cv2.erode(valid, np.ones((9, 9), np.uint8), borderValue=1) > 0
            except Exception as e:
                self._gpu_failed(e)
            finally:
                self._gpu_free.release()
        out, valid = align.warp(img, *f.t.maps(scale, lens=self.lens))
        return kernel.encode_plane(out, plane), valid

    def _target(self, ref, mask):
        """Verkleinertes Basisbild für den Abgleich von Helligkeitsverläufen."""
        size = (max(8, self.size[0] // 48), max(8, self.size[1] // 48))
        return (cv2.resize(ref, size, interpolation=cv2.INTER_AREA),
                cv2.resize((mask > 0.9).astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.99)

    def _gradient(self, f, img, target, scale):
        """Helligkeitsverlauf (Mond, Dunst) als Ebene je Farbkanal, in Pixeln des Ergebnisses."""
        small_ref, sel = target
        (sh, sw), (w, h) = small_ref.shape[:2], self.size
        yy, xx = np.mgrid[0:sh, 0:sw]
        u, v = (xx.ravel() + 0.5) / sw, (yy.ravel() + 0.5) / sh
        pts = np.c_[u * w - 0.5, v * h - 0.5]
        q = f.t.apply(pts if not self.lens else self.lens.forward(pts))
        ok = sel.ravel() & (q[:, 0] > 24) & (q[:, 1] > 24) & (q[:, 0] < w - 25) & (q[:, 1] < h - 25)
        if ok.sum() < 30:
            return np.zeros((3, 3))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        m = np.c_[(q[:, 0] + 0.5) * sw / w - 0.5, (q[:, 1] + 0.5) * sh / h - 0.5].astype(np.float32)
        moved = cv2.remap(small, m[:, :1], m[:, 1:], cv2.INTER_LINEAR)[:, 0]
        diff = small_ref.reshape(-1, 3)[ok] - moved[ok]
        A = np.c_[np.ones(ok.sum()), u[ok] - 0.5, v[ok] - 0.5]
        out = np.zeros((3, 3))
        for c in range(3):
            keep = np.ones(len(A), bool)
            for _ in range(3):
                k = np.linalg.lstsq(A[keep], diff[keep, c], rcond=None)[0]
                d = diff[:, c] - A @ k
                d -= np.median(d)
                keep = np.abs(d) <= 3 * 1.4826 * np.median(np.abs(d)) + 1e-7
            a, b = k[1] / (w * scale), k[2] / (h * scale)
            out[c] = k[0] - k[1] / 2 - k[2] / 2 + (a + b) / 2, a, b
        return out

    # ---------- Stapeln ----------
    def _stack(self, paths, base, ref, mask):
        s = self.s
        freeze = s.mode == "freeze"
        scale = 2.0 if s.upscale2 else 1.0
        w, h = self.size
        W, H = int(round(w * scale)), int(round(h * scale))
        n = len(paths)
        if n > kernel.MAX_FRAMES:
            raise ValueError(f"Höchstens {kernel.MAX_FRAMES} Aufnahmen auf einmal.")
        ref_stars = align.detect_stars(ref, mask)
        self.log(f"{len(ref_stars)} Sterne im Basisbild.")
        if len(ref_stars) < 8:
            raise ValueError("Zu wenige Sterne im Basisbild. Himmelsmaske oder Aufnahmen prüfen.")
        self.base_exp = io.exposure_info(base) if s.unify_exposure else (None, None)
        sky_sel = mask[::8, ::8] > 0.5
        if not sky_sel.any():
            sky_sel[:] = True
        ref_bg = np.median(ref[::8, ::8][sky_sel], axis=0)

        need_sky, need_ground = n * H * W * 6, n * h * w * 6 if freeze else 0
        minimum = w * h * (150 if s.upscale2 else 60)
        sky_ram = need_sky + minimum < self.budget
        ground_ram = freeze and need_sky + need_ground + minimum < self.budget
        used = need_sky * sky_ram + need_ground * ground_ram
        folder = s.temp_dir or (os.path.dirname(os.path.abspath(s.output)) if s.output else
                                os.path.join(os.path.expanduser("~"), ".cache", "alignator"))
        workers = self._workers(used)
        # ab hier zählt die Geometrie des Ergebnisses, bei Objektivkorrektur die entzerrte
        source_mask, still = mask, align.Transform.identity(self.size)
        if self.lens:
            maps = still.maps(lens=self.lens)
            ref_out = align.warp(ref, *maps)[0]
            mask = align.warp(mask, *maps, cv2.INTER_LINEAR)[0]
        else:
            ref_out = ref
        target = self._target(ref_out, mask)
        with Cube(n, H, W, sky_ram, folder) as heaven, \
                Cube(n if freeze else 0, h, w, ground_ram or not freeze, folder) as ground:

            def process(i, guess=None):
                self.check()
                is_base = paths[i] == base
                img = ref if is_base else self._load(paths[i])
                f = self._measure(paths[i], img, ref_stars, source_mask, is_base, guess)
                if f.t is None:
                    return f
                img, gain = self._normalise(f, img, ref_bg, sky_sel)
                f.noise *= gain
                if freeze:
                    fixed = align.warp(img, *maps)[0] if self.lens else img
                    ground.put(i, kernel.encode(fixed), np.ones((h, w), bool))
                    del fixed
                self.check()
                heaven.put(i, *self._place(f, img, target, scale))
                return f

            frames = []
            with ThreadPoolExecutor(workers) as pool:
                for i, f in enumerate(self._ordered(pool, process, range(n), workers)):
                    frames.append(f)
                    if f.t is not None:
                        self._report(f)
                    self.progress(0.05 + 0.6 * (i + 1) / n)
            # zweiter Versuch mit der Lage des nächsten gelungenen Nachbarn
            good = [i for i, f in enumerate(frames) if f.t is not None]
            for i in range(n):
                if frames[i].t is None:
                    near = min(good, key=lambda k: abs(k - i))
                    frames[i] = process(i, frames[near].t.H)
                    if frames[i].t is not None:
                        self._report(frames[i])
                    else:
                        self.log("  ÜBERSPRUNGEN (nicht ausrichtbar): "
                                 + os.path.basename(paths[i]))
            if self.lens:
                self._mask_cache = None  # entzerrtes Bild: Himmel neu bestimmen
            ref = ref_out
            use = self._select(frames, heaven, ground)
            self.used = [paths[i] for i in use]
            weights = np.array([frames[i].weight for i in use], np.float32)

            offsets = None
            if freeze:
                self.log(f"{len(use)} Bilder werden gestapelt …")
                offsets = self._ground_offsets(ground, use, ref, mask)
                soil = self._combine(ground, use, weights, offsets, (0.65, 0.76))
                gaps = np.isnan(soil)
                soil[gaps] = ref[gaps]
                if s.sky in ("auto", "full"):
                    mask = self._refine_mask(ref, mask, ref_stars, frames, use, heaven, ground, soil)
                elif s.sky == "mask" and self._team():
                    self.log("Mehrere KIs verfeinern die Maske …")
                    mask = sky.refine_painted(soil, mask, self.check)
                self._protect_horizon(heaven, frames, use, mask, scale, workers)
            else:
                self.log(f"{len(use)} Bilder werden gestapelt …")
            if sys.maxsize < 2 ** 32:  # 32 Bit: Platz im engen Adressraum schaffen
                with self._recent_lock:
                    self._recent.clear()
                    self._recent_bytes = 0
                self._mask_cache = None
                gc.collect()
            result = self._combine(heaven, use, weights, None, (0.80 if freeze else 0.68, 0.93))
            if freeze:
                m = mask
                if scale != 1.0:
                    soil = cv2.resize(soil, (W, H), interpolation=cv2.INTER_CUBIC)
                    m = cv2.resize(mask, (W, H))
                missing = np.isnan(result)
                result[missing] = soil[missing]
                m = m[:, :, None]
                result *= m  # an Ort und Stelle: jede Kopie kostet bei 20 Megapixeln 240 MB
                soil *= 1 - m
                result += soil
                del soil
        missing = np.isnan(result)
        if missing.any():
            fill = ref if scale == 1.0 else cv2.resize(ref, (W, H), interpolation=cv2.INTER_CUBIC)
            result[missing] = fill[missing]
        return np.clip(result, post.LOW, 1, out=result), mask

    def _ordered(self, pool, func, items, ahead):
        """Wie pool.map, aber ohne nach einem Fehler oder Abbruch weiterzurechnen."""
        items, waiting = list(items), []
        try:
            while items or waiting:
                while items and len(waiting) < ahead + 1:
                    waiting.append(pool.submit(func, items.pop(0)))
                yield waiting.pop(0).result()
        finally:
            for w in waiting:
                w.cancel()

    def _report(self, f):
        self.log(f"  {os.path.basename(f.path)}: {f.stars} Sterne, Breite {f.fwhm:.1f} px"
                 + ("" if f.base else f", Abweichung {f.t.rms:.2f} px"))

    def _select(self, frames, *cubes):
        """Qualität bewerten, schlechte Bilder aussortieren, Gewichte festlegen."""
        ok = [i for i, f in enumerate(frames) if f.t is not None]
        score = {i: frames[i].stars / (max(frames[i].fwhm, 1) * frames[i].noise) for i in ok}
        best = max(max(score.values()), 1e-9)
        sharp = min(max(frames[i].fwhm, 1e-3) for i in ok)
        quiet = min(frames[i].noise for i in ok)
        use = []
        for i in ok:
            f = frames[i]
            f.quality = score[i] / best
            if self.s.weighting:  # inverse Varianz, mit Abschlag für unscharfe Bilder
                f.weight = float(np.clip((quiet / f.noise * sharp / max(f.fwhm, 1e-3)) ** 2, 0.1, 1))
            if f.quality < self.s.min_quality and not f.base:
                self.log(f"  Verworfen (Qualität {f.quality:.0%}): " + os.path.basename(f.path))
                for c in cubes:
                    if c.n:
                        c.drop(i)
            else:
                use.append(i)
        if len(use) < 2:
            raise ValueError("Weniger als zwei verwendbare Bilder.")
        return use

    def _refine_mask(self, ref, mask, ref_stars, frames, use, heaven, ground, soil=None):
        """Zweiter Durchgang: was sich mit den Sternen bewegt, ist Himmel.

        soil: gestapelter Boden. Darin sind die Kanten so scharf wie im Basisbild, aber fast ohne Rauschen.
        """
        others = [i for i in use if not frames[i].base]
        self.log("Himmelsmaske wird mit der Sternbewegung verfeinert …")
        scale = min(1.0, 1600 / max(self.size))
        dim = (int(self.size[0] * scale), int(self.size[1] * scale))

        def gray(a):
            return cv2.resize(np.sqrt(np.clip(align.gray_of(a), 0, 1)), dim,
                              interpolation=cv2.INTER_AREA)

        w, h = self.size
        grid = np.stack(np.meshgrid(np.linspace(0, w, 9), np.linspace(0, h, 7)), axis=-1).reshape(-1, 2)
        reach = 0.0  # größter Weg der Sterne zwischen den verglichenen Aufnahmen
        pairs = []
        for k in sorted({0, len(others) // 3, 2 * len(others) // 3, len(others) - 1}):
            self.check()
            i = others[k]
            reach = max(reach, float(np.percentile(np.hypot(*(frames[i].t.apply(grid) - grid).T), 90)))
            pairs.append((gray(kernel.decode(ground.rows(i, 0, ground.h))),
                          gray(kernel.decode(heaven.rows(i, 0, heaven.h)))))
        evidence = sky.motion_evidence(gray(ref), pairs)
        if self._team():
            cache = {} if self._mask_cache is None else self._mask_cache
            if "team" not in cache:
                cache["team"] = sky.judgements(ref)
            self.log("Mehrere KIs verfeinern die Maske …")
            return sky.fine_mask(ref if soil is None else soil, evidence, cache, reach, self.check)
        return sky.auto_mask(ref, ref_stars, self.s.use_ai, evidence, self._mask_cache, reach)

    def _ground_offsets(self, ground, use, ref, mask):
        """Der Boden bekommt einen eigenen Helligkeitsabgleich, unabhängig vom Himmel."""
        offsets = np.zeros((len(use), 3))
        step = 8
        sel = mask[::step, ::step] < 0.1
        if sel.sum() > 50:
            target = ref[::step, ::step][sel]
            for k, i in enumerate(use):
                data = kernel.decode(ground.rows(i, 0, ground.h)[::step, ::step])[sel]
                offsets[k] = np.median(target - data, axis=0)
        return offsets * kernel.SCALE

    def _protect_horizon(self, heaven, frames, use, mask, scale, workers):
        """Bodenpixel dürfen beim Ausrichten nicht in den Himmel wandern."""
        solid = (mask > 0.5).astype(np.uint8)
        w, h = self.size

        def work(i):
            self.check()
            f = frames[i]
            if f.base and scale == 1.0:
                sky_here = solid
            else:
                q, k = f.t.grid(scale, lens=self.lens)
                if self.lens:  # Maske liegt in entzerrter Geometrie, q zeigt in die Aufnahme
                    q = self.lens.inverse(q.reshape(-1, 2).astype(float)).astype(np.float32).reshape(q.shape)
                mx, my = align.expand(q, k, heaven.w, heaven.h)
                sky_here = cv2.remap(solid, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            heaven.set_valid(i, (sky_here > 0) & (heaven.valid_rows(i, 0, heaven.h) > 0))

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work, use))

    def _combine(self, cube, use, weights, offsets, span):
        """Streifenweise und parallel stapeln; Pixel ohne gültige Werte werden NaN."""
        s = self.s
        n, h, w = len(use), cube.h, cube.w
        offsets = np.zeros((n, 3)) if offsets is None else offsets
        method = "mean" if s.method == "sigma" and n < 3 else s.method
        cores = hardware.cores()
        strip = int(np.clip(self.budget * 0.15 / (cores * n * w * 8), 8, 64)) // 2 * 2
        model = noise_model(cube, use, offsets) if method == "sigma" else np.zeros((3, 2))
        out = np.empty((h, w, 3), np.float32)
        half = [np.zeros((h // 2 + 1, w // 2 + 1), np.uint8) for _ in use] if method == "sigma" else None

        def read(y, r):
            return [cube.rows(i, y, r) for i in use], [cube.valid_rows(i, y, r) for i in use]

        def mark(k, y, strong):
            ys, xs = np.nonzero(strong)
            half[k][(ys + y) // 2, xs // 2] = 1

        def without_trails(valid, y, r):
            for k in range(n):
                if trails[k] is not None:
                    big = np.repeat(np.repeat(trails[k][y // 2:(y + r + 1) // 2], 2, 0), 2, 1)
                    valid[k] = valid[k] & (1 - big[:r, :w])

        def dirty(y, r):
            """Muss dieser Streifen ohne die gefundenen Spuren neu gestapelt werden?"""
            return any(t is not None and t[y // 2:(y + r + 1) // 2].any() for t in trails)

        def find(y, r, job):
            """Stapelt schon fertig und merkt sich nebenbei auffällig helle Ausreißer."""
            data, valid = job
            strong = [np.zeros((r, w), np.uint8) for _ in use]
            out[y:y + r], _ = kernel.stack(data, valid, offsets, weights, method, s.kappa, model, strong, 4.0)
            for k in range(n):
                mark(k, y, strong[k])

        def final(y, r, job):
            data, valid = job
            without_trails(valid, y, r)
            out[y:y + r], _ = kernel.stack(data, valid, offsets, weights, method, s.kappa, model)

        def gpu_find(y, r, job):
            data, valid = job
            out[y:y + r], bits = self.gpu.stack(data, valid, offsets, weights, method, s.kappa, model, 4.0)
            for k in range(n):
                mark(k, y, bits[:, :, k // 32] & (1 << (k % 32)))

        def gpu_final(y, r, job):
            data, valid = job
            without_trails(valid, y, r)
            out[y:y + r] = self.gpu.stack(data, valid, offsets, weights, method, s.kappa, model)

        def together(on_cpu, on_gpu, begin, end, skip=lambda y, r: False):
            """Prozessor (von oben) und Grafikkarte (von unten) arbeiten sich entgegen, bis alles fertig ist."""
            use_gpu = self._on_gpu("stack") and n <= gpu.MAX_FRAMES
            left, lock, finished = [0, h], Lock(), [0]
            speed = {"cpu": 0.0, "gpu": 0.0}  # Zeilen je Sekunde
            started = time.perf_counter()

            def done(rows):
                with lock:
                    finished[0] += rows
                    self.progress(begin + (end - begin) * finished[0] / h)

            def cpu_work():
                while True:
                    self.check()
                    with lock:
                        y, r = left[0], min(strip, left[1] - left[0])
                        left[0] += r
                    if r <= 0:
                        return
                    if not skip(y, r):
                        on_cpu(y, r, read(y, r))
                    with lock:
                        cpu_rows[0] += r
                        speed["cpu"] = cpu_rows[0] / (time.perf_counter() - started)
                    done(r)

            def take():
                """Nächster Block für die Karte: so groß, dass sie gleichzeitig mit dem Prozessor fertig wird."""
                with lock:
                    free = left[1] - left[0]
                    ratio = speed["gpu"] / speed["cpu"] if speed["gpu"] and speed["cpu"] else self._gpu_speed("stack")
                    part = free * ratio / (1 + ratio)
                    if not speed["gpu"]:  # noch nicht in dieser Aufgabe gemessen: vorsichtig anfangen
                        part = min(max(part / 8, 64), free)
                    r = int(min(self.gpu.block_rows(n, w), part)) // 2 * 2
                    if r < 32:
                        return None
                    left[1] -= r
                    return left[1], r

            def gpu_work():
                open_blocks = []
                try:
                    with ThreadPoolExecutor(1) as reader:
                        def fetch():
                            block = take()
                            if block:
                                open_blocks.append(block)
                                return block, reader.submit(read, *block)
                            return None

                        coming = fetch()
                        while coming:
                            self.check()
                            (y, r), job = coming
                            job = job.result()
                            coming = fetch()  # während die Karte rechnet, wird schon weitergelesen
                            t = time.perf_counter()
                            if not skip(y, r):
                                on_gpu(y, r, job)
                                self._gpu_done["rows"] += r
                            with lock:
                                speed["gpu"] = r / max(time.perf_counter() - t, 1e-6)
                            open_blocks.remove((y, r))
                            done(r)
                except Cancelled:
                    raise
                except Exception as e:  # angefangene Blöcke übernimmt der Prozessor
                    self._gpu_failed(e)
                    for y, r in open_blocks:
                        for a in range(y, y + r, strip):
                            part = min(strip, y + r - a)
                            on_cpu(a, part, read(a, part))
                        done(r)

            cpu_rows = [0]
            with ThreadPoolExecutor(cores + 1) as pool:
                jobs = [pool.submit(gpu_work)] if use_gpu else []
                jobs += [pool.submit(cpu_work) for _ in range(cores)]
                try:
                    for job in jobs:
                        job.result()
                finally:
                    with lock:
                        left[0] = left[1]  # nach Fehler oder Abbruch nichts Neues anfangen
            self._gpu_done["all"] += h

        mid = span[0] + (span[1] - span[0]) * (0.8 if half else 0)
        trails = [None] * n
        if half:
            # 1. Durchgang: Spuren von Flugzeugen und Satelliten als Ganzes finden
            together(find, gpu_find, span[0], mid)
            with ThreadPoolExecutor(cores) as pool:
                trails = list(pool.map(trail_mask, half))
            found = sum(t is not None for t in trails)
            if found and offsets.any() == 0:
                self.log(f"  Streifen (z. B. Flugzeuge, Satelliten) in {found} Bild(ern) "
                         "ausgeblendet.")
            # 2. Durchgang: nur Streifen mit Spuren
            if found:
                together(final, gpu_final, mid, span[1], lambda y, r: not dirty(y, r))
        else:
            together(final, gpu_final, mid, span[1])
        self.progress(span[1])
        return out

    # ---------- Akkumulieren und Strichspuren ----------
    def _prefetch(self, paths, func):
        workers = min(self._workers(), 4)
        with ThreadPoolExecutor(workers) as pool:
            yield from self._ordered(pool, func, paths, workers)

    def _accumulate(self, paths, ref):
        total = np.zeros(ref.shape, np.float32)

        def load(p):
            self.check()
            return self._load(p)

        for i, img in enumerate(self._prefetch(paths, load)):
            total += img
            self.progress(0.05 + 0.85 * (i + 1) / len(paths))
        # Himmelsuntergrund nur einmal zählen, damit er nicht ausbrennt
        bg = np.median(ref[::8, ::8].reshape(-1, 3), axis=0)
        total -= ((len(paths) - 1) * 0.9 * bg).astype(np.float32)
        return np.clip(total, 0, 1, out=total)

    def _trails(self, paths, ref, mask):
        s = self.s
        n = len(paths)
        result, prev, prev_stars = None, None, None
        yy, xx = np.mgrid[0:ref.shape[0], 0:ref.shape[1]].astype(np.float32)

        def load(p):
            self.check()
            img = self._load(p)
            return img, align.detect_stars(img, mask) if s.trail_fill else None

        for i, (img, stars) in enumerate(self._prefetch(paths, load)):
            self.check()
            weight = np.float32(1.0 - s.trail_fade * (1 - (i + 1) / n))
            layer = img * weight
            result = layer if result is None else cv2.max(result, layer)
            if s.trail_fill and prev is not None:
                t = align.estimate(stars, prev_stars, self.size, "off")
                if t is not None:
                    mx, my = t.maps()
                    mx, my = mx - xx, my - yy
                    move = float(np.percentile(np.hypot(mx[::16, ::16], my[::16, ::16]), 95))
                    steps = int(min(12, move // 2))
                    fade = weight * mask
                    for k in range(1, steps):
                        a = np.float32(k / steps)
                        part, _ = align.warp(prev, xx + mx * a, yy + my * a, cv2.INTER_LINEAR)
                        result = cv2.max(result, part * fade[:, :, None])
            prev, prev_stars = img, stars
            self.progress(0.05 + 0.85 * (i + 1) / n)
        return np.clip(result, 0, 1)

    # ---------- Ausgaben ----------
    def _ai_denoise(self, img):
        """Vor allen Helligkeitsänderungen, denn das Netz kennt nur lineares Rauschen."""
        use = self._on_gpu("ai")
        self.log(f"KI-Entrauschen ({'Prozessor und ' + self.gpu.name if use else 'Prozessor'}) …")

        def step(f):
            self.check()
            self.progress(0.93 + 0.05 * f)

        out, self._gpu_done["tiles"] = denoise.apply(img, self.s.ai_denoise, self.gpu if use else None, step,
                                                     failed=self._gpu_failed, speed=self._gpu_speed("ai"))
        return out

    def _report_gpu(self, name):
        """Sagt nach dem Stapeln, was die Karte wirklich übernommen hat."""
        d, parts = self._gpu_done, []
        if d["rows"]:
            parts.append(f"{d['rows'] / d['all']:.0%} des Stapelns")
        if d["warps"]:
            parts.append(f"{d['warps']} von {d['frames']} Bildern ausgerichtet")
        if d["tiles"]:
            parts.append(f"{d['tiles']:.0%} des KI-Entrauschens")
        self.log(f"Grafikkarte {name}: " + (", ".join(parts) or "bei dieser Aufnahmeart nicht gebraucht"))

    def _finish(self, img, mask):
        s = self.s
        if s.ai_denoise > 0 and denoise.available():
            img = self._ai_denoise(img)
        if (img.shape[1], img.shape[0]) != self.size:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
        if s.light_pollution != "off":
            mode = "deepsky" if s.light_pollution == "deepsky" else "uneven"
            img = post.reduce_light_pollution(img, mask, mode, s.lp_strength,
                                              s.light_pollution == "iaa")
        if s.milky_way > 0 and s.mode in ("align", "freeze"):
            img = post.enhance_milky_way(img, mask, s.milky_way, log=self.log)
        if s.neutralize:
            img = post.neutralize_background(img, mask)
        if s.star_enhance > 0:
            img = post.enhance_stars(img, mask, s.star_enhance)
        if s.denoise:
            img = post.denoise_color(img)
        if s.merge_pixels:
            img = post.bin2(img)
        if s.auto_brightness:
            img = post.auto_brightness(img)
        if s.hdr:
            img = post.hdr_stretch(img)
        return img

    def _align_only(self, paths, base, ref, mask):
        s = self.s
        folder = os.path.splitext(s.output)[0] + "_ausgerichtet"
        os.makedirs(folder, exist_ok=True)
        ref_stars = align.detect_stars(ref, mask)
        if len(ref_stars) < 8:
            raise ValueError("Zu wenige Sterne im Basisbild. Himmelsmaske oder Aufnahmen prüfen.")
        numbers = {p: i for i, p in enumerate(paths)}

        def work(path):
            self.check()
            img = ref if path == base else self._load(path)
            f = self._measure(path, img, ref_stars, mask, path == base)
            if f.t is not None:
                out, _ = align.warp(img, *f.t.maps(2.0 if s.upscale2 else 1.0, lens=self.lens)) \
                    if s.upscale2 or not f.base or self.lens else (img, None)
                name = f"{numbers[path]:04d}_{os.path.splitext(os.path.basename(path))[0]}.tif"
                io.write_image(os.path.join(folder, name), out, "linear")
            return f

        done = 0
        for i, f in enumerate(self._prefetch(paths, work)):
            if f.t is None:
                self.log("  ÜBERSPRUNGEN (nicht ausrichtbar): " + os.path.basename(f.path))
            else:
                done += 1
                self._report(f)
            self.progress(0.05 + 0.95 * (i + 1) / len(paths))
        if done < 2:
            raise ValueError("Weniger als zwei Bilder ließen sich ausrichten.")
        self.log("Ausgerichtete Bilder in: " + folder)
        return folder

    def _timelapse(self, paths, mask):
        """Gleitendes Fenster: jedes Einzelbild ist ein Stapel aus N Aufnahmen."""
        s = self.s
        stem, extension = os.path.splitext(s.output)
        folder = stem + "_zeitraffer"
        starts = range(0, len(paths) - s.timelapse + 1, max(1, s.timelapse_step))
        if not starts:
            raise ValueError("Zeitraffer: Fenster ist größer als die Bildanzahl.")
        os.makedirs(folder, exist_ok=True)
        progress, log = self.progress, self.log
        self.progress = self.log = lambda _: None
        try:
            for k, a in enumerate(starts):
                self.check()
                group = paths[a:a + s.timelapse]
                base = group[len(group) // 2]  # jedes Fenster auf seine eigene Mitte
                res, m = self._compose(group, base, self._load(base), mask)
                io.write_image(os.path.join(folder, f"bild_{k:05d}{extension}"),
                               self._finish(res, m), s.color_space, self.info)
                log(f"Zeitrafferbild {k + 1}/{len(starts)}")
                progress(0.05 + 0.9 * (k + 1) / len(starts))
        finally:
            self.progress, self.log = progress, log
        if s.video:
            write_video(folder, extension, len(starts), stem + ".mp4", s.fps, self.log)
        self.log("Zeitraffer in: " + folder)
        return folder


def write_video(folder, extension, count, target, fps, log):
    if extension.lower() in (".fit", ".fits"):
        log("Aus FITS wird kein Video erzeugt.")
        return
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", f"bild_%05d{extension}", "-frames:v", str(count),
               "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", *video_codec(),
               "-pix_fmt", "yuv420p", os.path.abspath(target)]
        done = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
        if done.returncode == 0:
            log("Video: " + target)
            return
        log("ffmpeg meldet einen Fehler, eingebauter Ersatz wird benutzt.")
    writer = None
    for k in range(count):
        img = io.linear_to_srgb(io.read_image(os.path.join(folder, f"bild_{k:05d}{extension}")))
        frame = (img[:, :, ::-1] * 255 + 0.5).astype(np.uint8)
        frame = np.ascontiguousarray(frame[:frame.shape[0] // 2 * 2, :frame.shape[1] // 2 * 2])
        if writer is None:
            writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     frame.shape[1::-1])
            if not writer.isOpened():
                log("Video konnte nicht erzeugt werden – nur Einzelbilder gespeichert.")
                return
        writer.write(frame)
    writer.release()
    log("Video: " + target)


def video_codec():
    """Fedoras ffmpeg-free enthält kein libx264, dann wird ein Ersatz genommen."""
    have = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True,
                          text=True).stdout
    if "libx264" in have:
        return ["-c:v", "libx264", "-crf", "18"]
    if "libopenh264" in have:
        return ["-c:v", "libopenh264", "-b:v", "20M"]
    return ["-c:v", "mpeg4", "-q:v", "3"]


def noise_model(cube, use, offsets):
    """Rauschen je Farbkanal als Varianz = a + b * Helligkeit, gemessen am Stapel selbst.

    Verhindert Fehlentscheidungen, wenn wenige Bilder an einem Pixel zufällig eng beieinander
    liegen: die Streuung eines einzelnen Pixels ist dann keine verlässliche Schätzung.
    """
    n = len(use)
    levels, sigmas = [], []
    for y in np.unique(np.linspace(0, cube.h - 1, 60).astype(int)):
        data = np.stack([cube.rows(i, y, 1)[0, ::3] for i in use]).astype(np.float32)
        valid = np.stack([cube.valid_rows(i, y, 1)[0, ::3] for i in use]).all(axis=0)
        data = data[:, valid] + offsets[:, None, :].astype(np.float32)
        if data.shape[1]:
            med = np.median(data, axis=0)
            levels.append(med)
            sigmas.append(np.median(np.abs(data - med), axis=0) * kernel.mad_scale(n))
    model = np.zeros((3, 2))
    if not levels:
        return model
    levels, sigmas = np.concatenate(levels), np.concatenate(sigmas)
    for c in range(3):
        x, v = levels[:, c], sigmas[:, c]
        edges = np.unique(np.percentile(x, np.linspace(0, 100, 17)))
        bins = np.clip(np.searchsorted(edges, x, "right") - 1, 0, max(len(edges) - 2, 0))
        pts = [(np.median(x[bins == b]), np.median(v[bins == b]) ** 2, (bins == b).sum())
               for b in range(len(edges)) if (bins == b).sum() >= 30]
        if not pts:
            continue
        px, pv, pw = np.array(pts).T
        # Sterne und Kanten streuen stärker als reines Rauschen: Gewicht auf ruhige Bereiche
        weight = np.sqrt(pw) / np.maximum(pv, 1)
        A = np.c_[np.ones_like(px), px] * weight[:, None]
        a, b = np.linalg.lstsq(A, pv * weight, rcond=None)[0] if len(px) > 1 else (pv[0], 0)
        low = float(pv.min())
        if b < 0 or a + b * px.min() <= 0:
            a, b = float(np.median(pv)), 0.0
        # nie unter die Hälfte der kleinsten gemessenen Varianz fallen
        model[c] = max(a, 0.5 * low - b * px.min()), b
    return model


def trail_mask(half):
    """Langgestreckte Ausreißergebiete (halbe Auflösung) = Flugzeug/Satellit, etwas erweitert."""
    if not half.any():
        return None
    joined = cv2.morphologyEx(half, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    out = None
    size = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    for i in np.nonzero(size >= 20)[0]:
        if i == 0:
            continue
        x, y, w, h = stats[i, :4]
        part = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
        (_, _), (a, b), _ = cv2.minAreaRect(cv2.findNonZero(part))
        if max(a, b) >= 20 and max(a, b) >= 4 * max(min(a, b), 1):
            out = np.zeros_like(half) if out is None else out
            out[y:y + h, x:x + w] |= part
    return None if out is None else cv2.dilate(out, np.ones((5, 5), np.uint8))

"""Ausrichten, Stapeln und KI-Entrauschen auf der Grafikkarte.

Schnittstellen: Vulkan, unter Windows auch DirectX 12, ersatzweise OpenGL für ältere Karten. Rechnet
dieselben Schritte wie der CPU-Kern. Fällt die Karte aus, übernimmt der Prozessor.
"""
import ctypes
import glob
import os
import sys
import threading

import numpy as np

from . import kernel

MAX_FRAMES = 128
GL = " (OpenGL)"
_adapters = None
_error = ""


def adapters(opengl=False):
    """Echte Grafikkarten als Liste (Name, Adapter); leer, wenn keine nutzbar ist.

    Die Schnittstelle steht nach dem ersten Aufruf im Prozess fest. OpenGL wird nur einzeln
    angesprochen: manche Treiber stürzen ab, wenn alles auf einmal abgefragt wird.
    """
    global _adapters, _error
    if _adapters is None:
        found = []
        try:
            from wgpu.backends.wgpu_native.extras import set_instance_extras
            set_instance_extras(backends=["GL"] if opengl else ["Vulkan", "DX12"]
                                if sys.platform == "win32" else ["Vulkan"])
            import wgpu
            for a in wgpu.gpu.enumerate_adapters_sync():
                info = a.info
                name = info["device"] or info["description"] or "GPU"
                rank = {"DiscreteGPU": 0, "IntegratedGPU": 1, "VirtualGPU": 2}.get(info["adapter_type"], 3)
                soft = info["adapter_type"] == "CPU" or any(
                    x in name.lower() for x in ("llvmpipe", "softpipe", "swrast", "basic render"))
                found.append((rank, name + (GL if opengl else ""), a, soft))
        except Exception as e:  # fehlender Treiber oder fehlendes Paket: dann eben ohne GPU
            _error = f"{type(e).__name__}: {e}"
            found = []
        seen, out = set(), []
        for rank, name, a, soft in sorted(found, key=lambda x: x[0]):
            if name not in seen and (not soft or os.environ.get("ALIGNATOR_TEST_GPU")):  # je Schnittstelle einmal
                seen.add(name)
                out.append((name, a))
        _adapters = out
    return _adapters


VENDORS = {"0x8086": "Intel", "0x1002": "AMD", "0x10de": "NVIDIA"}


def diagnosis():
    """Warum keine Karte nutzbar ist, in einem Satz mit Abhilfe; nur sinnvoll, wenn keine gefunden wurde."""
    if sys.platform == "win32":
        return "Bitte den aktuellen Grafiktreiber von Intel, AMD oder NVIDIA installieren."
    cards = []
    for path in sorted(glob.glob("/sys/class/drm/card[0-9]*/device/vendor")):
        try:
            with open(path) as f:
                vendor = VENDORS.get(f.read().strip())
            driver = os.path.basename(os.path.realpath(os.path.join(os.path.dirname(path), "driver")))
            if vendor:
                cards.append((vendor, driver))
        except OSError:
            pass
    render = glob.glob("/dev/dri/renderD*")
    if not cards and not render:
        return "Linux meldet keine Grafikkarte von Intel, AMD oder NVIDIA."
    text = ", ".join(dict.fromkeys(f"{v} (Treiber {d})" for v, d in cards)) or "Grafikkarte"
    if render and not any(os.access(r, os.R_OK | os.W_OK) for r in render):
        return f"{text} ist da, aber dein Benutzer darf nicht darauf zugreifen. Abhilfe: sudo usermod -aG render,video $USER, danach neu anmelden."
    if os.environ.get("FLATPAK_ID"):
        return f"{text} ist da, aber ohne Vulkan-Treiber in der Flatpak-Umgebung. Abhilfe: flatpak update"
    if any(v == "NVIDIA" and d == "nvidia" for v, d in cards):
        return f"{text} ist da, aber Vulkan antwortet nicht. Bitte den NVIDIA-Treiber samt Vulkan-Teil neu installieren."
    dnf = os.path.exists("/usr/bin/dnf")
    command = "sudo dnf install vulkan-loader mesa-vulkan-drivers" if dnf else \
        "sudo apt install libvulkan1 mesa-vulkan-drivers"
    try:
        ctypes.CDLL("libvulkan.so.1")
    except OSError:
        return f"{text} ist da, aber Vulkan ist nicht installiert. Abhilfe: {command}"
    return f"{text} ist da, aber ohne passenden Vulkan-Treiber. Abhilfe: {command}"


STACK = """
struct Params { count: u32, n: u32, valid_words: u32, words: u32,
    kappa: f32, mad_scale: f32, strong_kappa: f32, mode: u32,
    model: array<vec4<f32>, 3> };
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> valid: array<u32>;
@group(0) @binding(2) var<storage, read> frame: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;
@group(0) @binding(4) var<uniform> P: Params;
const N: u32 = NNNu;
var<private> v: array<u32, NNN>;

fn value(i: u32, p: u32, c: u32) -> u32 {
    let k = (i * P.count + p) * 3u + c;
    return (data[k >> 1u] >> ((k & 1u) * 16u)) & 0xffffu;
}
fn at(i: i32) -> f32 { return f32(v[u32(i)] >> 16u); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.x + id.y * 65535u * 64u;
    if (p >= P.count) { return; }
    var strong: array<u32, 4>;
    for (var c = 0u; c < 3u; c++) {
        var m = 0;
        for (var i = 0u; i < N; i++) {
            let bit = i * P.valid_words * 32u + p;
            if (((valid[bit >> 5u] >> (bit & 31u)) & 1u) == 0u) { v[i] = 0xffffffffu; continue; }
            let x = clamp(i32(value(i, p, c)) + i32(frame[i][c]), 0, 65534);
            v[i] = (u32(x) << 16u) | i;
            m++;
        }
        /* Batcher-Sortiernetz wie im CPU-Kern */
        var t = 1u; while (t < N) { t *= 2u; }
        for (var q0 = t / 2u; q0 > 0u; q0 /= 2u) {
            var q = t / 2u; var r = 0u; var d = q0;
            loop {
                for (var i = 0u; i + d < N; i++) {
                    if ((i & q0) == r && v[i] > v[i + d]) { let a = v[i]; v[i] = v[i + d]; v[i + d] = a; }
                }
                if (q == q0) { break; }
                d = q - q0; q /= 2u; r = q0;
            }
        }
        var lo = 0; var hi = m;
        if (P.mode >= 2u && m > 2) {
            for (var it = 0; it < 4; it++) {
                let k = hi - lo;
                if (k < 3) { break; }
                let med = 0.5 * (at(lo + (k - 1) / 2) + at(lo + k / 2));
                let noise = sqrt(max(P.model[c].x + P.model[c].y * med, 1.0));
                if (at(hi - 1) - med <= P.kappa * noise && med - at(lo) <= P.kappa * noise) { break; }
                var a = lo + (k - 1) / 2; var b = a + 1;
                var d = 0.0; var prev = 0.0;
                for (var s = 0; s < k / 2 + 1; s++) {
                    var da = 1e9; var db = 1e9;
                    if (a >= lo) { da = med - at(a); }
                    if (b < hi) { db = at(b) - med; }
                    prev = d;
                    if (da <= db) { d = da; a--; } else { d = db; b++; }
                }
                var mad = 0.5 * (d + prev);
                if ((k & 1) == 1) { mad = d; }
                let sig = max(mad * P.mad_scale, noise);
                if (it == 0 && P.mode == 3u) {
                    let lim = med + P.strong_kappa * sig;
                    for (var s = hi - 1; s >= lo; s--) {
                        if (at(s) <= lim) { break; }
                        let f = v[u32(s)] & 0xffffu;
                        strong[f >> 5u] |= 1u << (f & 31u);
                    }
                }
                let low = med - P.kappa * sig; let high = med + P.kappa * sig;
                var nl = lo; var nh = hi;
                while (nl < nh && at(nl) < low) { nl++; }
                while (nh > nl && at(nh - 1) > high) { nh--; }
                if (nl == lo && nh == hi) { break; }
                lo = nl; hi = nh;
            }
        }
        var value_out = -1e9;
        if (m > 0) {
            if (P.mode == 1u) { value_out = 0.5 * (at((m - 1) / 2) + at(m / 2)); }
            else {
                /* relativ zum kleinsten Wert summieren: hält die 32-Bit-Rechnung genau */
                let base = at(lo); var s = 0.0; var w = 0.0;
                for (var i = lo; i < hi; i++) {
                    let q = frame[v[u32(i)] & 0xffffu].w;
                    s += q * (at(i) - base); w += q;
                }
                value_out = base + s / w;
            }
        }
        result[p * 3u + c] = bitcast<u32>(value_out);
    }
    if (P.mode == 3u) {
        for (var i = 0u; i < P.words; i++) { result[P.count * 3u + p * P.words + i] = strong[i]; }
    }
}
"""

WARP = """
struct Params { w: u32, count: u32, src_w: u32, src_h: u32,
    cell: f32, grid_w: u32, y0: u32, src_y0: u32, src_full_h: u32, a: u32, b: u32, c: u32,
    plane: array<vec4<f32>, 3> };
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> grid: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;

fn load(x: i32, y: i32) -> vec3<f32> {
    let xx = u32(clamp(x, 0, i32(P.src_w) - 1));
    let yy = u32(clamp(clamp(y, 0, i32(P.src_full_h) - 1) - i32(P.src_y0), 0, i32(P.src_h) - 1));
    let k = (yy * P.src_w + xx) * 3u;
    let a = src[k >> 1u]; let b = src[(k >> 1u) + 1u];
    if ((k & 1u) == 0u) { return vec3<f32>(f32(a & 0xffffu), f32(a >> 16u), f32(b & 0xffffu)); }
    return vec3<f32>(f32(a >> 16u), f32(b & 0xffffu), f32(b >> 16u));
}
fn weights(t: f32) -> vec4<f32> {
    let A = -0.75; let u = 1.0 - t;
    let w0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let w2 = ((A + 2.0) * u - (A + 3.0)) * u * u + 1.0;
    return vec4<f32>(w0, w1, w2, 1.0 - w0 - w1 - w2);
}
fn pixel(i: u32) -> vec3<u32> {
    let x = i % P.w; let y = i / P.w;
    let g = vec2<f32>((f32(x) + 0.5) / P.cell + 0.5, (f32(y + P.y0) + 0.5) / P.cell + 0.5);
    let g0 = vec2<u32>(floor(g)); let f = g - floor(g);
    let gi = (g0.y - P.a) * P.grid_w + g0.x;
    let q = mix(mix(grid[gi], grid[gi + 1u], f.x), mix(grid[gi + P.grid_w], grid[gi + P.grid_w + 1u], f.x), f.y);
    let base = floor(q); let wx = weights(q.x - base.x); let wy = weights(q.y - base.y);
    let bx = i32(base.x); let by = i32(base.y);
    var s = vec3<f32>(0.0);
    for (var j = 0; j < 4; j++) {
        let r = load(bx - 1, by - 1 + j) * wx.x + load(bx, by - 1 + j) * wx.y
              + load(bx + 1, by - 1 + j) * wx.z + load(bx + 2, by - 1 + j) * wx.w;
        s += r * wy[j];
    }
    let xy = vec3<f32>(1.0, f32(x), f32(y + P.y0));
    s += vec3<f32>(dot(P.plane[0].xyz, xy), dot(P.plane[1].xyz, xy), dot(P.plane[2].xyz, xy));
    return vec3<u32>(clamp(s + 0.5, vec3<f32>(0.0), vec3<f32>(65534.0)));
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = (id.x + id.y * 65535u * 64u) * 2u;
    if (p >= P.count) { return; }
    let a = pixel(p);
    var b = vec3<u32>(0u);
    if (p + 1u < P.count) { b = pixel(p + 1u); }
    let k = p / 2u * 3u;
    result[k] = a.x | (a.y << 16u); result[k + 1u] = a.z | (b.x << 16u); result[k + 2u] = b.y | (b.z << 16u);
}
"""


CONV = """
struct Params { w: u32, h: u32, cin: u32, cout: u32, first: u32, last: u32, a: u32, b: u32 };
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> weight: array<mat4x4<f32>>;
@group(0) @binding(2) var<storage, read> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> P: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) { return; }
    for (var o = 0u; o < P.cout; o++) {
        var s = bias[o];
        for (var dy = 0u; dy < 3u; dy++) {
            let y = i32(id.y + dy) - 1;
            if (y < 0 || y >= i32(P.h)) { continue; }
            for (var dx = 0u; dx < 3u; dx++) {
                let x = i32(id.x + dx) - 1;
                if (x < 0 || x >= i32(P.w)) { continue; }
                let at = (u32(y) * P.w + u32(x)) * P.cin;
                let wb = (o * 9u + dy * 3u + dx) * P.cin;
                for (var i = 0u; i < P.cin; i++) { s += weight[wb + i] * src[at + i]; }
            }
        }
        if (P.last == 0u) { s = select(0.1 * s, s, s > vec4<f32>(0.0)); }
        dst[(id.y * P.w + id.x) * P.cout + o] = s;
    }
}
"""


def selftest(name=""):
    """Vergleicht Grafikkarte und Prozessor an einer kleinen Aufgabe (Ergebnis und Tempo)."""
    import time

    from . import align
    rng = np.random.default_rng(1)
    n, r, w = 10, 512, 2048
    base = rng.normal(0.05, 0.01, (r, w, 3)).astype(np.float32)
    data = [kernel.encode(base + rng.normal(0, 0.01, base.shape).astype(np.float32)) for _ in range(n)]
    valid = [np.ones((r, w), np.uint8)] * n
    args = (data, valid, np.zeros((n, 3)), np.ones(n), "sigma", 2.5, np.array([[3e5, 1.0]] * 3))
    t = align.Transform(np.array([[1, 0.01, 2.3], [-0.01, 1, 4.6], [0, 0, 1.0]]), (w, r))
    g = Gpu(name)
    try:
        g.stack(*args)  # erster Lauf übersetzt nur das Programm
        g.warp(base, *t.grid(), (w, r), np.zeros((3, 3)))
        z = rng.normal(0, 1, (512, 512, 3)).astype(np.float32)
        g.denoise(z)
        t0 = time.perf_counter()
        a = g.stack(*args)
        t1 = time.perf_counter()
        b = g.warp(base, *t.grid(), (w, r), np.zeros((3, 3)))
        t2 = time.perf_counter()
        c = g.denoise(z)
        t3 = time.perf_counter()
    finally:
        g.close()
    gpu_times = {"stack": t1 - t0, "warp": t2 - t1, "ai": t3 - t2}
    from . import denoise
    from .hardware import cores, parallel
    ref = np.empty_like(a)

    def cpu(y0, y1):
        ref[y0:y1], _ = kernel.stack([d[y0:y1] for d in data], [v[y0:y1] for v in valid], *args[2:])

    parallel(cpu, r, 8)  # Fäden und Speicher vorwärmen
    denoise.residual_cpu(z)
    t4 = time.perf_counter()
    parallel(cpu, r, max(8, r // cores()))
    t5 = time.perf_counter()
    warped, ok = align.warp(base, *t.maps())
    kernel.encode_plane(warped, np.zeros((3, 3)))
    t6 = time.perf_counter()
    d = denoise.residual_cpu(z)
    t7 = time.perf_counter()
    ok[:4], ok[-4:], ok[:, :4], ok[:, -4:] = False, False, False, False
    same = np.nanmax(np.abs(a - ref)) < 1e-4 and np.abs(c - d).max() < 1e-2 and \
        np.median(np.abs(kernel.decode(b)[ok] - warped[ok])) < 1e-3
    return {"ok": bool(same), "name": g.name, "stack": [gpu_times["stack"], t5 - t4],
            "warp": [gpu_times["warp"], t6 - t5], "ai": [gpu_times["ai"], t7 - t6]}


class Gpu:
    def __init__(self, name="", adapter=None):
        import wgpu
        self.wgpu = wgpu
        found = adapters(name.endswith(GL)) if adapter is None else []
        if adapter is None:
            if not found:
                raise RuntimeError("keine nutzbare Grafikkarte gefunden" + (f" ({_error})" if _error else ""))
            name, adapter = next((x for x in found if x[0] == name), found[0])
        self.name = name
        limits = adapter.limits
        self.binding = min(int(limits["max-storage-buffer-binding-size"]),
                           int(limits["max-buffer-size"]), 512 << 20)
        self.device = adapter.request_device_sync(required_limits={
            "max-storage-buffer-binding-size": self.binding, "max-buffer-size": self.binding})
        self.lock = threading.Lock()  # die Karte arbeitet Aufträge nacheinander ab
        self.pipelines = {}

    def close(self):
        self.pipelines = {}
        self.device.destroy()

    def _run(self, key, code, inputs, out_bytes, uniform, items):
        """Ein Rechenschritt: Eingaben hochladen, ausführen, Ergebnis holen."""
        U = self.wgpu.BufferUsage
        dev = self.device
        with self.lock:
            if key not in self.pipelines:
                self.pipelines[key] = dev.create_compute_pipeline(
                    layout="auto", compute={"module": dev.create_shader_module(code=code),
                                            "entry_point": "main"})
            pipe = self.pipelines[key]
            buffers = [dev.create_buffer_with_data(data=d, usage=U.STORAGE) for d in inputs]
            out = dev.create_buffer(size=out_bytes, usage=U.STORAGE | U.COPY_SRC)
            uni = dev.create_buffer_with_data(data=uniform, usage=U.UNIFORM)
            try:
                entries = [{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                           for i, b in enumerate(buffers + [out, uni])]
                group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=entries)
                enc = dev.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(pipe)
                cp.set_bind_group(0, group)
                groups = -(-items // 64)
                cp.dispatch_workgroups(min(groups, 65535), -(-groups // 65535))
                cp.end()
                dev.queue.submit([enc.finish()])
                return np.frombuffer(dev.queue.read_buffer(out), np.uint32)
            finally:
                for b in buffers + [out, uni]:
                    b.destroy()

    # ---------- Stapeln ----------
    def block_rows(self, n, w):
        """Zeilen je Auftrag: klein genug für den Speicher und damit die Anzeige flüssig bleibt."""
        pixels = min(self.binding // (6 * n + 8), self.binding // 28, 12_000_000 // n, 2_000_000)
        return max(2, pixels // w // 2 * 2)

    def stack(self, data, valid, offsets, weights, method, kappa, model, strong_kappa=None):
        """data: n Streifen (r, w, 3) uint16. Liefert float32-Bild; mit strong_kappa zusätzlich Bitmasken starker
        Ausreißer (r, w, Wörter)."""
        n, (r, w) = len(data), data[0].shape[:2]
        count = r * w
        cube = np.zeros(n * count * 3 + (n * count * 3) % 2, np.uint16)
        for i, d in enumerate(data):
            cube[i * count * 3:(i + 1) * count * 3] = d.ravel()
        words = -(-count // 32)
        bits = np.zeros((n, words * 4), np.uint8)
        for i, v in enumerate(valid):
            b = np.packbits(v.ravel() != 0, bitorder="little")
            bits[i, :len(b)] = b
        frame = np.c_[np.round(offsets), weights].astype(np.float32)
        find = strong_kappa is not None
        out_words = -(-n // 32) if find else 0
        uniform = np.zeros(20, np.uint32)
        uniform[:4] = count, n, words, out_words
        uniform[4:7] = np.array([kappa, kernel.mad_scale(n), strong_kappa or 0], np.float32).view(np.uint32)
        uniform[7] = 3 if find else kernel.METHOD[method]
        uniform[8:] = np.c_[np.asarray(model, np.float32), np.zeros((3, 2), np.float32)] \
            .astype(np.float32).ravel().view(np.uint32)
        res = self._run(("stack", n), STACK.replace("NNN", str(n)), [cube, bits, frame],
                        count * (3 + out_words) * 4, uniform, count)
        img = res[:count * 3].view(np.float32).reshape(r, w, 3).copy()
        img[img < -1e8] = np.nan
        img = (img - np.float32(kernel.PEDESTAL)) * np.float32(1 / kernel.SCALE)
        return (img, res[count * 3:].reshape(r, w, out_words)) if find else img

    # ---------- Ausrichten ----------
    def warp(self, img, grid, cell, size, plane):
        """Bikubisch verzerren, Ebene addieren, als uint16 ablegen. grid: siehe Transform.grid."""
        src = kernel.encode(img)
        w, h = size
        sh, sw = src.shape[:2]
        rows = max(2, min(self.binding // (6 * w), 1_500_000 // w) // 2 * 2)
        out = np.empty((h, w, 3), np.uint16)
        y = 0
        while y < h:
            r = min(rows, h - y)
            g0, g1 = int(np.floor((y + 0.5) / cell + 0.5)), int(np.floor((y + r - 0.5) / cell + 0.5)) + 2
            part = grid[g0:g1]
            top = int(np.clip(np.floor(part[..., 1].min()) - 2, 0, sh - 1))
            bottom = int(np.clip(np.ceil(part[..., 1].max()) + 4, top + 1, sh))
            if (bottom - top) * sw * 6 + 4 > self.binding and r > 2:
                rows = max(2, r // 4 * 2)  # stark gedreht: kleinere Streifen
                continue
            strip = src[top:bottom].ravel()
            strip = np.concatenate([strip, np.zeros(2 + len(strip) % 2, np.uint16)])
            count = r * w
            uniform = np.zeros(24, np.uint32)
            uniform[:4] = w, count, sw, bottom - top
            uniform[4] = np.array([cell], np.float32).view(np.uint32)[0]
            uniform[5:10] = grid.shape[1], y, top, sh, g0
            uniform[12:] = (np.c_[np.asarray(plane, np.float32).reshape(3, 3), np.zeros(3, np.float32)]
                            * np.float32(kernel.SCALE)).astype(np.float32).ravel().view(np.uint32)
            res = self._run("warp", WARP, [strip, np.ascontiguousarray(part, np.float32)],
                            -(-count // 2) * 12, uniform, -(-count // 2))
            out[y:y + r] = res.view(np.uint16)[:count * 3].reshape(r, w, 3)
            y += r
        return out

    # ---------- KI-Entrauschen ----------
    def _load_net(self):
        from . import denoise
        U, dev = self.wgpu.BufferUsage, self.device
        layers = []
        for w, b in denoise.weights():
            cin, cout = w.shape[2] // 4, w.shape[3] // 4
            # je Ausgangs- und Eingangsgruppe eine 4x4-Matrix (spaltenweise)
            m = w.reshape(3, 3, cin, 4, cout, 4).transpose(4, 0, 1, 2, 3, 5)
            layers.append((cin, cout, *[dev.create_buffer_with_data(
                data=np.ascontiguousarray(x, np.float32), usage=U.STORAGE) for x in (m, b)]))
        pipe = dev.create_compute_pipeline(layout="auto", compute={
            "module": dev.create_shader_module(code=CONV), "entry_point": "main"})
        return pipe, layers

    def denoise(self, z):
        """Rauschanteil einer Kachel; alle Schichten laufen, ohne Zwischenergebnisse zurückzuholen."""
        from . import denoise
        U, dev = self.wgpu.BufferUsage, self.device
        x = denoise._down(z)
        h, w = x.shape[1:]
        with self.lock:
            if "net" not in self.pipelines:
                self.pipelines["net"] = self._load_net()
            pipe, layers = self.pipelines["net"]
            current = dev.create_buffer_with_data(data=np.ascontiguousarray(x.transpose(1, 2, 0)), usage=U.STORAGE)
            used, enc = [current], dev.create_command_encoder()
            try:
                for i, (cin, cout, weight, bias) in enumerate(layers):
                    last = i == len(layers) - 1
                    out = dev.create_buffer(size=h * w * cout * 16, usage=U.STORAGE | U.COPY_SRC)
                    uni = dev.create_buffer_with_data(data=np.array(
                        [w, h, cin, cout, i == 0, last, 0, 0], np.uint32), usage=U.UNIFORM)
                    used += [out, uni]
                    group = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
                        {"binding": k, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                        for k, b in enumerate((current, weight, bias, out, uni))])
                    cp = enc.begin_compute_pass()
                    cp.set_pipeline(pipe)
                    cp.set_bind_group(0, group)
                    cp.dispatch_workgroups(-(-w // 8), -(-h // 8))
                    cp.end()
                    current = out
                dev.queue.submit([enc.finish()])
                y = np.frombuffer(dev.queue.read_buffer(current), np.float32).reshape(h, w, 12)
            finally:
                for b in used:
                    b.destroy()
        return denoise._up(y.transpose(2, 0, 1))

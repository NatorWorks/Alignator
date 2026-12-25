"""Kommandozeile. Ohne Argumente startet die grafische Oberfläche."""
import argparse
import glob
import os
import sys
from dataclasses import fields

from . import config, i18n
from . import imageio as io
from .pipeline import Cancelled, Pipeline, Settings


def expand(items):
    out = []
    for item in items or []:
        if os.path.isdir(item):
            out += [os.path.join(item, f) for f in os.listdir(item) if io.ext(f) in io.ALL_EXT]
        else:
            out += glob.glob(item) or [item]
    return sorted(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):  # Windows-Konsolen kennen nicht alle Zeichen
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if argv in (["--einrichten"], ["--entfernen"]):  # Verknüpfungen für den aktuellen Benutzer
        from . import desktop
        (desktop.install if argv[0] == "--einrichten" else desktop.uninstall)()
        return 0
    if argv[:1] == ["--hardware"] or argv[:1] == ["--gpu-test"]:
        # eigener Prozess: ein fehlerhafter Grafiktreiber reißt so nicht das Programm mit
        import json
        from . import gpu
        try:
            answer = gpu.selftest(argv[1] if len(argv) > 1 else "") if argv[0] == "--gpu-test" \
                else {"gpus": [name for name, _ in gpu.adapters("opengl" in argv)], "note": gpu.diagnosis()}
        except Exception as e:
            answer = {"ok": False, "error": str(e)}
        print("HARDWARE " + json.dumps(answer), flush=True)
        os._exit(0)
    if argv == ["--deinstallieren"]:  # Rechtsklick auf das Programmsymbol
        from .gui import run_uninstall
        return run_uninstall()
    if argv == ["--version"]:
        from . import COPYRIGHT, __version__
        print(f"Alignator {__version__} – {COPYRIGHT}")
        return 0
    if not argv or argv == ["--gui"]:
        from .gui import run
        return run()
    p = argparse.ArgumentParser(prog="alignator", description="Astrofotos stapeln.")
    p.add_argument("--project", help="Projektdatei (.json) als Ausgangswerte")
    p.add_argument("--boundary-point", action="append", metavar="X,Y",
                   help="Punkt der Grenzlinie, relativ 0..1 (mehrfach angeben)")
    for f in fields(Settings):
        if f.name in ("boundary", "gpu_use"):
            continue
        flag = "--" + f.name.replace("_", "-")
        kind = f.type if isinstance(f.type, type) else {"str": str, "int": int, "float": float,
                                                        "bool": bool, "list": list, "dict": dict}[f.type]
        if kind is bool:
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif kind is list:
            p.add_argument(flag, nargs="+", metavar="DATEI", help="Dateien oder Ordner")
        else:
            p.add_argument(flag, type=kind, default=None)
    a = p.parse_args(argv)
    s = Settings.load(a.project) if a.project else Settings()
    for f in fields(Settings):
        v = getattr(a, f.name, None)
        if f.name != "boundary" and v is not None:
            setattr(s, f.name, expand(v) if isinstance(v, list) else v)
    if a.boundary_point:
        s.boundary = [tuple(float(c) for c in pt.split(",")) for pt in a.boundary_point]
    try:
        i18n.set_language(config.load()["language"])
        Pipeline(s, log=lambda m: print(i18n.tr(m))).run()
    except (ValueError, RuntimeError, OSError, Cancelled) as e:
        print(i18n.tr(f"Fehler: {e}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0

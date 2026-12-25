"""Fertiges Bild an den RAW-Konverter des Benutzers übergeben."""
import glob
import os
import shlex
import subprocess
import sys

FLATPAK = bool(os.environ.get("FLATPAK_ID"))
WINDOWS = sys.platform == "win32"

# Programme, die sicher gefunden werden sollen; alles andere wählt man als Datei aus
LINUX = ("darktable", "rawtherapee", "art", "vkdt", "digikam", "showfoto", "gimp")
WINDOWS_PATHS = (
    r"Adobe\Adobe Lightroom Classic*\Lightroom.exe", r"Adobe\Adobe Lightroom CC\lightroom.exe",
    r"Adobe\Adobe Photoshop*\Photoshop.exe", r"Capture One\*\CaptureOne.exe",
    r"Capture One*\CaptureOne.exe", r"DxO\DxO PhotoLab*\DxO.PhotoLab*.exe", r"darktable\bin\darktable.exe",
    r"RawTherapee\*\rawtherapee.exe", r"RawTherapee*\rawtherapee.exe", r"ART\*\ART.exe", r"ART*\ART.exe",
    r"Affinity\*\Photo.exe", r"ON1\*\ON1 Photo RAW*.exe", r"Skylum\*\Luminar*.exe",
    r"Nikon\NX Studio\*.exe", r"Canon\Digital Photo Professional 4\DPPViewer.exe")
# Programme der Kamerahersteller und DxO lesen meist nur DNG bestimmter Kameras oder gar keins
PREFER_TIFF = ("dppviewer", "nx studio", "nxstudio", "dxo", "imaging edge", "edit.exe", "om workspace",
               "x raw studio", "silkypix")


def _desktop_entry(path):
    """(Name, Befehl als Liste) aus einer .desktop-Datei oder None."""
    name, command, inside = "", "", False
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line.startswith("["):
                    inside = line == "[Desktop Entry]"
                elif inside and line.startswith("Name=") and not name:
                    name = line[5:]
                elif inside and line.startswith("Exec=") and not command:
                    command = line[5:]
        parts = shlex.split(command)
    except (OSError, ValueError):
        return None
    return (name or os.path.basename(path), parts) if parts else None


def installed():
    """Gefundene Konverter als Liste (Name, Pfad)."""
    found = {}
    if FLATPAK:
        return []
    if WINDOWS:
        roots = [os.environ.get(k, "") for k in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")]
        roots.append(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"))
        for root in dict.fromkeys(r for r in roots if r):
            for pattern in WINDOWS_PATHS:
                for path in glob.glob(os.path.join(root, pattern)):
                    folder = pattern.split("\\")[0]
                    name = os.path.splitext(os.path.basename(path))[0]
                    found.setdefault(path, name if folder.lower() in name.lower() else f"{name} ({folder})")
        return sorted(((n, p) for p, n in found.items()), key=lambda x: x[0].lower())
    dirs = [os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"),
            *(os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":"),
            "/usr/share", "/var/lib/flatpak/exports/share", "/var/lib/snapd/desktop",
            os.path.expanduser("~/.local/share/flatpak/exports/share")]
    for folder in dict.fromkeys(dirs):
        for path in sorted(glob.glob(os.path.join(folder, "applications", "*.desktop"))):
            words = os.path.basename(path)[:-8].lower().replace("-", ".").replace("_", ".").split(".")
            if any(w in LINUX for w in words):
                entry = _desktop_entry(path)
                if entry and entry[0] not in found.values():
                    found[path] = entry[0]
    return sorted(((n, p) for p, n in found.items()), key=lambda x: x[0].lower())


def label(path):
    """Anzeigename eines gewählten Programms."""
    if path.endswith(".desktop"):
        entry = _desktop_entry(path)
        if entry:
            return entry[0]
    name = os.path.basename(path)
    return os.path.splitext(name)[0] if name.lower().endswith((".exe", ".appimage", ".desktop")) else name


def chosen(settings):
    """Eingerichtete Konverter als Liste {'path', 'format'}; der erste ist der Standard."""
    out = []
    for e in settings.get("converters", []):
        if isinstance(e, dict) and isinstance(e.get("path"), str) and e["path"] \
                and e["path"] not in [x["path"] for x in out]:
            out.append({"path": e["path"], "format": "tif" if e.get("format") == "tif" else "dng"})
    if not out and settings.get("converter"):  # Einstellung aus Version 1.4 und älter
        out.append({"path": settings["converter"], "format": settings.get("converter_format", "dng")})
    return out


def suggested_format(path):
    return "tif" if any(k in path.lower() for k in PREFER_TIFF) else "dng"


def problem(path):
    """Warum sich die Datei nicht als Konverter eignet, '' wenn alles passt."""
    if not path or not os.path.isfile(path):
        return "Das Programm wurde nicht gefunden: " + (path or "–")
    if path.endswith(".desktop"):
        return "" if _desktop_entry(path) else "Diese Datei startet kein Programm: " + path
    if WINDOWS:
        ok = path.lower().endswith((".exe", ".bat", ".cmd", ".com"))
    else:
        ok = os.access(path, os.X_OK)
    return "" if ok else "Diese Datei ist kein ausführbares Programm: " + path


def command(program, image):
    if not program.endswith(".desktop"):
        return [program, image]
    out, used = [], False
    for part in _desktop_entry(program)[1]:
        if part in ("%f", "%F", "%u", "%U"):
            out.append(image)
            used = True
        elif part == "%%":
            out.append("%")
        elif not (len(part) == 2 and part[0] == "%"):
            out.append(part)
    return out if used else out + [image]


def clean_environment():
    """Umgebung ohne alles, was nur für Alignator gilt; sonst lädt das andere Programm falsche Bibliotheken."""
    env = dict(os.environ)
    own = [os.path.normcase(os.path.abspath(p)) for p in (sys.prefix, env.get("APPDIR")) if p]
    own = [p for p in own if p not in ("/usr", os.sep)]
    for key in ("LD_LIBRARY_PATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QML2_IMPORT_PATH",
                "PYTHONPATH", "PYTHONHOME", "QT_QPA_FONTDIR"):
        if key in env:
            keep = [p for p in env[key].split(os.pathsep)
                    if p and not any(os.path.normcase(os.path.abspath(p)).startswith(o) for o in own)]
            if keep:
                env[key] = os.pathsep.join(keep)
            else:
                del env[key]
    for key in ("APPIMAGE", "APPDIR", "ARGV0", "OWD"):
        env.pop(key, None)
    return env


def start(program, image):
    """Startet den Konverter unabhängig von Alignator und gibt den Prozess zurück."""
    if FLATPAK:  # aus der Sandbox heraus öffnet das System das Programm und fragt, welches
        args = ["xdg-open", image]
    else:
        trouble = problem(program)
        if trouble:
            raise ValueError(trouble)
        args = command(program, image)
    extra = {"creationflags": 0x00000008 | 0x00000200} if WINDOWS else {"start_new_session": True}
    if WINDOWS and program.lower().endswith((".bat", ".cmd")):
        extra = {}
    try:
        return subprocess.Popen(args, env=clean_environment(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                cwd=os.path.dirname(image), **extra)
    except OSError as e:
        raise ValueError(f"Das Programm ließ sich nicht starten: {e.strerror or e}") from e

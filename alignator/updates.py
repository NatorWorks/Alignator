"""Updates für Programm und KI-Modell über die Veröffentlichungen eines GitHub-Projekts."""
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

from . import __version__, ai

API = "https://api.github.com/repos/{}/releases/latest"


def default_repo():
    """Vom Paket mitgegebene Update-Adresse, z. B. 'name/alignator'; leer = keine."""
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "daten", "update.json")
        with open(path, encoding="utf-8") as f:
            return clean_repo(json.load(f).get("github", ""))
    except (OSError, ValueError, AttributeError):
        return ""


def clean_repo(text):
    """Nimmt 'name/projekt' oder die ganze Adresse; ungültig = leer."""
    m = re.fullmatch(r"(?:https?://github\.com/)?([\w.-]+/[\w.-]+?)(?:\.git)?(?:/.*)?", (text or "").strip())
    return m[1] if m else ""


def _open(url, timeout=15):
    if not url.lower().startswith("https://"):
        raise ValueError("Unsichere Update-Adresse abgelehnt.")
    context = ssl.create_default_context()
    try:
        import certifi
        context.load_verify_locations(certifi.where())
    except ImportError:
        pass
    request = urllib.request.Request(url, headers={"User-Agent": "Alignator/" + __version__,
                                                   "Accept": "application/octet-stream, application/json"})
    return urllib.request.urlopen(request, timeout=timeout, context=context)


def number(version):
    return tuple(int(x) for x in re.findall(r"\d+", version)[:4]) or (0,)


def package_kind():
    """Woher läuft das Programm? Bestimmt, welche Datei das Update ist."""
    if sys.platform == "win32":
        return "windows"
    if os.environ.get("FLATPAK_ID"):
        return "flatpak"
    if os.environ.get("APPIMAGE"):
        return "appimage"
    if os.path.abspath(__file__).startswith("/opt/alignator/"):
        for kind, cmd in (("deb", ["dpkg-query", "-W", "alignator"]), ("rpm", ["rpm", "-q", "alignator"])):
            if shutil.which(cmd[0]) and subprocess.run(cmd, capture_output=True).returncode == 0:
                return kind
    return ""


def _matches(kind, name):
    name = name.lower()
    bits32 = sys.maxsize < 2 ** 32
    if kind == "windows":
        return name.endswith("setup.exe")
    if kind == "deb":
        return name.endswith(".deb") and ("32" in name) == bits32
    return name.endswith({"appimage": ".appimage", "rpm": ".rpm", "flatpak": ".flatpak"}.get(kind, "\0"))


def check(repo):
    """{'program': …, 'model': …}, jeweils None oder dict(version, url, name, sha256, notes)."""
    try:
        with _open(API.format(repo)) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ValueError("Das Projekt gibt es nicht oder es hat noch keine Veröffentlichung.") from e
        raise ValueError(f"Der Update-Server meldet Fehler {e.code}.") from e
    except (urllib.error.URLError, OSError) as e:
        raise ValueError("Keine Verbindung zum Update-Server.") from e
    result = {"program": None, "model": None}

    def entry(asset, version):
        digest = asset.get("digest") or ""
        return dict(version=version, url=asset["browser_download_url"], name=asset["name"],
                    sha256=digest[7:] if digest.startswith("sha256:") else "",
                    notes=(data.get("body") or "")[:3000])

    version, kind = str(data.get("tag_name", "")).lstrip("vV"), package_kind()
    for asset in data.get("assets", []):
        if number(version) > number(__version__) and kind and _matches(kind, asset["name"]):
            result["program"] = entry(asset, version)
        m = re.fullmatch(r"ki-modell-(\d+)\.onnx", asset["name"])
        if m and int(m[1]) > ai.model_version():
            result["model"] = entry(asset, m[1])
    return result


def download(info, target, progress=lambda f: None, stopped=lambda: False):
    """Lädt eine Datei und prüft sie. Ohne passende Prüfsumme wird nichts installiert."""
    if not re.fullmatch(r"[0-9a-f]{64}", info["sha256"]):
        raise ValueError("Zu diesem Update fehlt die Prüfsumme – aus Sicherheitsgründen abgebrochen.")
    digest = hashlib.sha256()
    part = target + ".teil"
    try:
        with _open(info["url"], 60) as r, open(part, "wb") as f:
            total, done = int(r.headers.get("Content-Length") or 0), 0
            while True:
                block = r.read(1 << 18)
                if not block:
                    break
                if stopped():
                    raise ValueError("Update abgebrochen.")
                f.write(block)
                digest.update(block)
                done += len(block)
                progress(done / total if total else 0.5)
        if digest.hexdigest() != info["sha256"]:
            raise ValueError("Die geladene Datei ist beschädigt (Prüfsumme falsch).")
        os.replace(part, target)
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as e:
        raise ValueError("Download fehlgeschlagen. Bitte die Internetverbindung prüfen.") from e
    finally:
        if os.path.exists(part):
            os.remove(part)
    return target


def install_model(info, progress=lambda f: None, stopped=lambda: False):
    target = ai.updated_path(int(info["version"]))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    download(info, target, progress, stopped)
    try:
        ai.check_model(target)
    except Exception as e:
        os.remove(target)
        raise ValueError("Das neue KI-Modell lässt sich nicht laden und wurde verworfen.") from e


def install_program(info, progress=lambda f: None, stopped=lambda: False):
    """Installiert das Update und liefert den Hinweis für den Benutzer."""
    kind = package_kind()
    if kind == "flatpak":  # in der Sandbox darf sich das Programm nicht selbst ersetzen
        return "Diese Ausgabe wird über Flatpak aktualisiert: flatpak update"
    if kind == "appimage":
        target = os.path.realpath(os.environ["APPIMAGE"])
        new = download(info, target + ".neu", progress, stopped)
        os.chmod(new, 0o755)
        os.replace(new, target)
        return "Update installiert. Bitte Alignator neu starten."
    folder = tempfile.mkdtemp(prefix="alignator-update-")
    path = download(info, os.path.join(folder, os.path.basename(info["name"])), progress, stopped)
    if kind == "windows":
        os.startfile(path)  # noqa: Setup führt durch den Rest
        return "Das Setup wurde gestartet. Bitte Alignator jetzt schließen."
    os.chmod(folder, 0o755)
    command = ["apt-get", "install", "-y", path] if kind == "deb" else \
        [shutil.which("dnf") or "dnf", "install", "-y", path]
    done = subprocess.run(["pkexec"] + command, capture_output=True, text=True)
    if done.returncode in (126, 127):
        raise ValueError("Die Installation wurde nicht freigegeben. Die Datei liegt hier: " + path)
    if done.returncode:
        raise ValueError("Installation fehlgeschlagen: " + (done.stderr or done.stdout).strip()[-400:])
    shutil.rmtree(folder, ignore_errors=True)
    return "Update installiert. Bitte Alignator neu starten."

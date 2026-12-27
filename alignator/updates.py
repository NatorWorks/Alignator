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

API = "https://api.github.com/repos/{}/releases?per_page=30"
PAGE = "https://github.com/{}/releases"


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


def _version_of(asset, release):
    """Version einer Datei: aus ihrem Namen, sonst aus Tag oder Titel der Veröffentlichung. Unbekannt = ''."""
    m = re.search(r"alignator[-_. ]*v?(\d+(?:\.\d+)+)", asset, re.I)
    for text in () if m else (release.get("tag_name"), release.get("name")):
        m = m or re.search(r"(?<![\d.])v?(\d+(?:\.\d+)+)", str(text or ""), re.I)
    return m[1] if m else ""


def check(repo):
    """Was gibt es Neues? dict mit

    program, model: None oder dict(version, url, name, sha256, notes)
    newest: höchste veröffentlichte Programmversion ('' = keine gefunden)
    note: warum es trotz neuerer Version kein Paket für diese Installation gibt, sonst ''
    """
    try:
        with _open(API.format(repo)) as r:
            releases = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ValueError("Dieses GitHub-Projekt gibt es nicht oder es ist nicht öffentlich.") from e
        if e.code in (403, 429):
            raise ValueError("GitHub nimmt gerade keine weiteren Abfragen an. Bitte in einer Stunde noch einmal versuchen.") from e
        raise ValueError(f"Der Update-Server meldet Fehler {e.code}.") from e
    except (urllib.error.URLError, OSError) as e:
        raise ValueError("Keine Verbindung zum Update-Server.") from e
    result = {"program": None, "model": None, "newest": "", "note": ""}
    kind = package_kind()
    for release in releases if isinstance(releases, list) else []:
        if release.get("draft"):
            continue
        for asset in release.get("assets", []):
            digest, name = asset.get("digest") or "", asset["name"]

            def entry(version):
                return dict(version=version, url=asset["browser_download_url"], name=name,
                            sha256=digest[7:] if digest.startswith("sha256:") else "",
                            notes=(release.get("body") or "")[:3000])

            m = re.fullmatch(r"ki-modell-(\d+)\.onnx", name)
            if m:
                if int(m[1]) > max(ai.model_version(), int((result["model"] or {"version": 0})["version"])):
                    result["model"] = entry(m[1])
                continue
            version = _version_of(name, release)
            if not version or not re.search(r"\.(exe|deb|rpm|appimage|flatpak)$", name, re.I):
                continue
            if number(version) > number(result["newest"]):
                result["newest"] = version
            if kind and _matches(kind, name) and number(version) > number((result["program"] or {"version": __version__})["version"]):
                result["program"] = entry(version)
    if not result["newest"]:
        result["note"] = "In dem GitHub-Projekt ist noch kein Installationspaket veröffentlicht."
    elif not result["program"] and number(result["newest"]) > number(__version__):
        result["note"] = ("Für deine Art der Installation liegt dort noch kein Paket." if kind else
                          "Alignator läuft hier ohne Installationspaket. Bitte die neue Version von Hand laden.")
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


def _downloads():
    for name in ("Downloads", "Schreibtisch", "Desktop"):
        path = os.path.join(os.path.expanduser("~"), name)
        if os.path.isdir(path):
            return path
    return os.path.expanduser("~")


def silent():
    """Lässt sich ein Update ohne Rückfrage und ohne Passwort einspielen?"""
    kind = package_kind()
    return kind == "windows" or kind == "appimage" and os.access(os.path.dirname(os.path.realpath(os.environ["APPIMAGE"])), os.W_OK)


def install_program(info, progress=lambda f: None, stopped=lambda: False):
    """Installiert das Update und liefert den Hinweis für den Benutzer. Danach genügt ein Neustart, siehe restart()."""
    kind = package_kind()
    if kind == "flatpak":  # in der Sandbox darf sich das Programm nicht selbst ersetzen
        path = download(info, os.path.join(_downloads(), os.path.basename(info["name"])), progress, stopped)
        return f"Die neue Version liegt hier: {path}. Zum Einspielen im Terminal: flatpak install --user --reinstall \"{path}\""
    if kind == "appimage":
        target = os.path.realpath(os.environ["APPIMAGE"])
        new = download(info, target + ".neu", progress, stopped)
        os.chmod(new, 0o755)
        os.replace(new, target)
        return "Update installiert. Bitte Alignator neu starten."
    folder = tempfile.mkdtemp(prefix="alignator-update-")
    path = download(info, os.path.join(folder, os.path.basename(info["name"])), progress, stopped)
    if kind == "windows":  # laufende Dateien lassen sich nicht ersetzen: Das Setup arbeitet nach dem Schließen
        global _setup
        _setup = path
        return "Update geladen. Es wird beim Schließen von Alignator eingespielt."
    os.chmod(folder, 0o755)
    command = ["apt-get", "install", "-y", path] if kind == "deb" else \
        [shutil.which("dnf") or "dnf", "install", "-y", path]
    if not shutil.which("pkexec"):
        raise ValueError("Hier fehlt pkexec für die Freigabe. Bitte im Terminal ausführen: sudo " + " ".join(command))
    done = subprocess.run(["pkexec"] + command, capture_output=True, text=True)
    if done.returncode in (126, 127):
        raise ValueError("Die Installation wurde nicht freigegeben. Die Datei liegt hier: " + path)
    if done.returncode:
        raise ValueError("Installation fehlgeschlagen: " + (done.stderr or done.stdout).strip()[-400:])
    shutil.rmtree(folder, ignore_errors=True)
    return "Update installiert. Bitte Alignator neu starten."


_setup = ""  # geladenes Windows-Setup, das beim Beenden läuft


def finish(start_again=False):
    """Beim Beenden aufrufen: spielt ein geladenes Windows-Setup ein und startet das Programm auf Wunsch neu."""
    global _setup
    if sys.platform == "win32":
        program = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        start = f'start "" "{program}" -I -m alignator\r\n' if start_again else ""
        if not _setup and not start:
            return
        script = os.path.join(tempfile.mkdtemp(prefix="alignator-start-"), "weiter.cmd")
        lines = "@echo off\r\nping -n 4 127.0.0.1 >nul\r\n" + (f'"{_setup}" /S\r\n' if _setup else "") + start
        with open(script, "w", encoding="oem", errors="replace", newline="") as f:
            f.write(lines)
        _setup = ""
        subprocess.Popen(["cmd", "/c", script], creationflags=0x08000000, close_fds=True)  # ohne Konsolenfenster
    elif start_again:
        kind = package_kind()
        command = [os.environ["APPIMAGE"]] if kind == "appimage" else ["/usr/bin/alignator"] if kind in ("deb", "rpm") else []
        if command:
            clean = {k: v for k, v in os.environ.items() if k not in ("APPIMAGE", "APPDIR", "ARGV0", "LD_LIBRARY_PATH")}
            subprocess.Popen(command, env=clean, start_new_session=True, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

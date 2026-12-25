"""Alignator sauber deinstallieren: Programm, Verknüpfungen und auf Wunsch die eigenen Daten."""
import os
import shutil
import subprocess
import sys

from . import ai, config, desktop

PACKAGE = "alignator"
FLATPAK_ID = "io.github.saschapape.Alignator"
PROGRAM = "/opt/alignator/alignator"
TERMINAL = {"deb": "sudo apt remove alignator", "rpm": "sudo dnf remove alignator",
            "flatpak": f"flatpak uninstall --delete-data {FLATPAK_ID}"}


def _env():
    """Umgebung für Programme des Systems, ohne die mitgelieferten Bibliotheken."""
    return {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "QT_PLUGIN_PATH", "PYTHONHOME", "PYTHONPATH")}


def _owns(*command):
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=20, env=_env())
        return done.returncode == 0 and PACKAGE in done.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def windows_uninstaller():
    return os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "Deinstallieren.exe")


def kind():
    """Wie Alignator installiert ist: windows, flatpak, appimage, deb, rpm oder '' (Quellcode)."""
    if sys.platform == "win32":
        return "windows" if os.path.isfile(windows_uninstaller()) else ""
    if os.environ.get("FLATPAK_ID"):
        return "flatpak"
    if os.environ.get("APPIMAGE"):
        return "appimage"
    if not os.path.realpath(__file__).startswith("/opt/alignator/"):
        return ""
    if _owns("dpkg-query", "-S", PROGRAM):
        return "deb"
    return "rpm" if _owns("rpm", "-qf", PROGRAM) else ""


def command(how):
    """Befehl, der das Paket entfernt. pkexec fragt im Fenster des Systems nach dem Passwort."""
    if not shutil.which("pkexec"):
        return None
    if how == "deb":
        return ["pkexec", "env", "DEBIAN_FRONTEND=noninteractive", "apt-get", "remove", "-y", PACKAGE]
    if how == "rpm":  # entfernt genau dieses Paket und sonst nichts
        return ["pkexec", "rpm", "-e", PACKAGE]
    return None


def remove_package(how):
    """(erledigt, Meldung); wird die Passwortfrage abgebrochen, bleibt alles, wie es war."""
    done = subprocess.run(command(how), capture_output=True, text=True, env=_env())
    if done.returncode == 0:
        return True, ""
    if done.returncode in (126, 127):
        return False, "Abgebrochen. Es wurde nichts entfernt."
    lines = (done.stderr or done.stdout).strip().splitlines()
    return False, "Deinstallation fehlgeschlagen: " + (lines[-1] if lines else str(done.returncode))


def personal_folders():
    """Ordner mit Einstellungen, Gelerntem und geladenen KI-Dateien, soweit vorhanden."""
    found = [config.folder(), os.path.dirname(ai.large_path())]
    return [p for p in found if os.path.basename(p) in ("alignator", "alignator-modelle") and os.path.isdir(p)
            and not os.path.islink(p)]


def remove_personal():
    for p in personal_folders():
        shutil.rmtree(p, ignore_errors=True)


def remove_shortcuts():
    desktop.uninstall()

"""Verknüpfungen auf Desktop und im Startmenü (Linux).

In die Startleiste trägt sich Alignator nicht ein. Beim Entfernen verschwindet ein dort angehefteter Eintrag mit.

Unter Windows legt Setup.exe die Verknüpfungen an.
"""
import ast
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading

NAME = "alignator.desktop"
SYSTEM_ENTRY = "/usr/share/applications/" + NAME
SYSTEM_ICON = "/usr/share/icons/hicolor/256x256/apps/alignator.png"
HOME = os.path.expanduser("~")
DATA = os.environ.get("XDG_DATA_HOME") or os.path.join(HOME, ".local", "share")
CONFIG = os.environ.get("XDG_CONFIG_HOME") or os.path.join(HOME, ".config")
MARKER = os.path.join(CONFIG, "alignator", "eingerichtet")
USER_ENTRY = os.path.join(DATA, "applications", NAME)
APPIMAGE_TARGET = os.path.join(HOME, "Applications", "Alignator.AppImage")


def _run(*cmd):
    """Führt ein Hilfsprogramm des Systems aus; fehlt es, ist das kein Fehler."""
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "QT_PLUGIN_PATH")}
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15, env=env)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def display_choice(env):
    """Womit Qt das Fenster anzeigen soll: Wert für QT_QPA_PLATFORM oder None (Qt wählt selbst).

    Manche Systeme geben fest "wayland" oder "xcb" vor, auch wenn die Sitzung etwas anderes ist. Dann würde
    das Programm nicht starten. Mit einer Liste nimmt Qt das Zweite, wenn das Erste nicht geht.
    """
    wish = env.get("QT_QPA_PLATFORM", "")
    if ";" in wish:
        return None
    if wish.startswith("wayland"):
        return wish + ";xcb"
    return "xcb;wayland" if wish == "xcb" else None


def has_display(env):
    """Gibt es überhaupt eine grafische Sitzung (X11 oder Wayland)?"""
    if env.get("DISPLAY") or env.get("WAYLAND_DISPLAY") or env.get("WAYLAND_SOCKET"):
        return True
    if env.get("QT_QPA_PLATFORM", "").split(":")[0] in ("offscreen", "minimal"):
        return True
    return os.path.exists(os.path.join(env.get("XDG_RUNTIME_DIR") or "/nirgends", "wayland-0"))


def desktop_dir():
    try:
        with open(os.path.join(CONFIG, "user-dirs.dirs"), encoding="utf-8") as f:
            m = re.search(r'^XDG_DESKTOP_DIR="(.*)"', f.read(), re.M)
        if m:
            path = m.group(1).replace("$HOME", HOME)
            # laut Standard bedeutet "nur $HOME": kein Desktop-Ordner
            return path if os.path.isdir(path) and os.path.realpath(path) != os.path.realpath(HOME) \
                else None
    except OSError:
        pass
    for name in ("Schreibtisch", "Desktop"):
        if os.path.isdir(os.path.join(HOME, name)):
            return os.path.join(HOME, name)
    return None


def _write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, mode)


def entry_text(command, icon):
    return (f"[Desktop Entry]\nType=Application\nName=Alignator\n"
            f"Comment=Astrofotos stapeln\nComment[en]=Stack astrophotos\nExec={command}\nIcon={icon}\nTerminal=false\n"
            "Categories=Graphics;Photography;\nStartupWMClass=alignator\n")


def install():
    """Legt alle Verknüpfungen für den aktuellen Benutzer an."""
    if sys.platform == "win32":
        return
    _remove_old_version()
    appimage = os.environ.get("APPIMAGE")
    if appimage and os.path.isfile(appimage):
        # an einen festen Ort kopieren, damit die Verknüpfung den Download-Ordner überlebt
        if os.path.realpath(appimage) != os.path.realpath(APPIMAGE_TARGET):
            os.makedirs(os.path.dirname(APPIMAGE_TARGET), exist_ok=True)
            shutil.copy2(appimage, APPIMAGE_TARGET + ".neu")
            os.chmod(APPIMAGE_TARGET + ".neu", 0o755)
            os.replace(APPIMAGE_TARGET + ".neu", APPIMAGE_TARGET)
        icon = os.path.join(DATA, "icons", "hicolor", "256x256", "apps", "alignator.png")
        os.makedirs(os.path.dirname(icon), exist_ok=True)
        shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "daten",
                                     "alignator.png"), icon)
        # auch die Datei selbst bekommt im Dateimanager das Alignator-Symbol
        _run("gio", "set", APPIMAGE_TARGET, "metadata::custom-icon", "file://" + icon)
        text = entry_text(f'"{APPIMAGE_TARGET}"', icon)
        _write(USER_ENTRY, text)
    elif os.path.exists(SYSTEM_ENTRY):
        with open(SYSTEM_ENTRY, encoding="utf-8") as f:
            text = f.read()
        # Fester Pfad zum Symbol: Direkt nach der Installation kennt der Desktop den bloßen Namen noch nicht
        # und zeigt sonst ein leeres Blatt.
        if os.path.isfile(SYSTEM_ICON):
            text = re.sub(r"^Icon=.*$", "Icon=" + SYSTEM_ICON, text, flags=re.M)
    else:
        return  # aus dem Quellcode gestartet
    folder = desktop_dir()
    if folder:
        shortcut = os.path.join(folder, NAME)
        _write(shortcut, text, 0o755)
        # GNOME/Cinnamon fragen sonst erst, ob dem Starter vertraut wird
        _run("gio", "set", shortcut, "metadata::trusted", "true")
    _write(MARKER, "")


def uninstall():
    if sys.platform == "win32":
        return
    _pin(False)
    folder = desktop_dir()
    paths = [MARKER, APPIMAGE_TARGET,
             os.path.join(DATA, "icons", "hicolor", "256x256", "apps", "alignator.png")]
    if folder:
        paths.append(os.path.join(folder, NAME))
    if _contains(USER_ENTRY, "Alignator.AppImage"):
        paths.append(USER_ENTRY)
    for p in paths:
        if os.path.isfile(p):
            os.remove(p)


def _contains(path, text):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return text in f.read()
    except OSError:
        return False


def _remove_old_version():
    """Räumt Verknüpfungen des Vorgängers „Sternstapler“ weg, wenn er nicht mehr installiert ist."""
    if os.path.exists("/opt/sternstapler"):
        return
    old = "sternstapler.desktop"
    paths = [os.path.join(DATA, "applications", old)]
    if desktop_dir():
        paths.append(os.path.join(desktop_dir(), old))
    found = [p for p in paths if _contains(p, "Name=Sternstapler")]
    starter = os.path.join(HOME, ".local", "bin", "sternstapler")
    if _contains(starter, "sternstapler/venv"):
        found.append(starter)
    for p in found:
        os.remove(p)
    if found:
        _pin(False, old)


# ---------- Startleiste ----------
def _pin(on, name=NAME):
    desk = (os.environ.get("XDG_CURRENT_DESKTOP") or "").lower()
    if "cinnamon" in desk:
        _pin_cinnamon(on, name)
    elif "kde" in desk:
        _pin_kde(on, name)
    else:
        _pin_gnome(on, name)


def _pin_gnome(on, name):
    value = _run("gsettings", "get", "org.gnome.shell", "favorite-apps")
    if value is None:
        return
    try:
        apps = list(ast.literal_eval(value.replace("@as ", "")))
    except (ValueError, SyntaxError):
        return
    new = [a for a in apps if a != name] + ([name] if on else [])
    if (name in apps) != on:
        _run("gsettings", "set", "org.gnome.shell", "favorite-apps", str(new))


def _pin_cinnamon(on, name):
    patterns = (os.path.join(CONFIG, "cinnamon", "spices"), os.path.join(HOME, ".cinnamon", "configs"))
    for base in patterns:
        for path in glob.glob(os.path.join(base, "grouped-window-list@cinnamon.org", "*.json")):
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                apps = data["pinned-apps"]["value"]
                if (name in apps) == on:
                    continue
                data["pinned-apps"]["value"] = [a for a in apps if a != name] + ([name] if on else [])
                with open(path + ".neu", "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=4, ensure_ascii=False)
                os.replace(path + ".neu", path)
            except (OSError, ValueError, KeyError, TypeError):
                continue


def _pin_kde(on, name):
    url = "applications:" + name
    script = """
    var url = %s, on = %s;
    panels().forEach(function (p) { p.widgets().forEach(function (w) {
        if (w.type != "org.kde.plasma.icontasks" && w.type != "org.kde.plasma.taskmanager") return;
        w.currentConfigGroup = ["General"];
        var list = String(w.readConfig("launchers", "")).split(",").filter(function (x) {
            return x && x != url; });
        if (on) list.push(url);
        w.writeConfig("launchers", list);
        w.reloadConfig();
    }); });""" % (json.dumps(url), "true" if on else "false")
    for tool in ("qdbus6", "qdbus-qt6", "qdbus", "qdbus-qt5"):
        if shutil.which(tool):
            _run(tool, "org.kde.plasmashell", "/PlasmaShell",
                 "org.kde.PlasmaShell.evaluateScript", script)
            return


def first_start(window):
    """Beim ersten Start fehlende Verknüpfungen anlegen; das AppImage fragt vorher.

    Läuft erst, wenn das Fenster steht, und im Hintergrund, damit nichts hängt.
    """
    if sys.platform == "win32" or os.environ.get("FLATPAK_ID") or os.path.exists(MARKER):
        return  # Setup.exe und Flatpak legen die Verknüpfungen selbst an
    from .qt import QTimer
    QTimer.singleShot(500, lambda: _first_start(window))


def _first_start(window):
    if os.environ.get("APPIMAGE"):
        from .i18n import tr
        from .qt import QMessageBox
        answer = QMessageBox.question(
            window, tr("Alignator einrichten?"),
            tr("Soll Alignator nach „Applications“ in deinem persönlichen Ordner kopiert und "
            "im Startmenü und auf dem Desktop eingetragen werden?"))
        if answer != QMessageBox.Yes:
            try:
                _write(MARKER, "")
            except OSError:
                pass
            return
    threading.Thread(target=_install_quietly).start()


def _install_quietly():
    try:
        install()
    except OSError as e:
        print("Verknüpfungen konnten nicht angelegt werden:", e, file=sys.stderr)

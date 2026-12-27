"""Fenster für Anleitung, Version, Hardware und Updates."""
import html
import json
import os
import subprocess
import sys
from urllib.parse import quote

import cv2
import numpy as np

from . import AUTHOR, COPYRIGHT, __version__, ai, config, denoise, handover, hardware, i18n, librawshim, removal, updates
from . import imageio as io
from .i18n import tr
from .qt import (QApplication, QCheckBox, QComboBox, QDesktopServices, QDialog, QDialogButtonBox,
                 QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QImage, QLabel, QLineEdit, QListWidget, QMenu, QPixmap, QProgressBar, QPushButton, QSlider, QSpinBox, Qt, QThread, QTimer,
                 QUrl, QVBoxLayout, Signal)


class Job(QThread):
    """Führt eine Funktion im Hintergrund aus: job(fortschritt, gestoppt)."""
    progress = Signal(float)
    done = Signal(object, str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job, self.stop = job, False

    def run(self):
        try:
            self.done.emit(self.job(self.progress.emit, lambda: self.stop), "")
        except Exception as e:
            self.done.emit(None, str(e) or type(e).__name__)


def spaced(layout, gap=10):
    layout.setSpacing(gap)
    return layout


def ask_self(*args, timeout=90):
    """Startet das Programm für eine Hardware-Abfrage ein zweites Mal und liest die Antwort."""
    flags = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    env = dict(os.environ)
    if not sys.flags.isolated:  # Paketordner weitergeben, falls er nicht fest installiert ist
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        r = subprocess.run([sys.executable, *(["-I"] if sys.flags.isolated else []), "-m", "alignator",
                            *args], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                           env=env, **flags)
        for line in r.stdout.decode("utf-8", "replace").splitlines():
            if line.startswith("HARDWARE "):
                return json.loads(line[9:])
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def find_gpus():
    """{'gpus': Namen, 'note': warum keine nutzbar ist}; erst Vulkan/DirectX, ersatzweise OpenGL."""
    first = ask_self("--hardware")
    if first and first["gpus"]:
        return first
    second = ask_self("--hardware", "opengl")
    if second and second["gpus"]:
        return second
    return first or second or {"gpus": [], "note": "Die Abfrage der Grafikkarte ist abgestürzt. Bitte den "
                                                   "Grafiktreiber aktualisieren."}


def grow(dialog):
    """Macht ein Fenster hoch genug für neuen, umbrochenen Text."""
    dialog.layout().activate()
    need = dialog.layout().totalHeightForWidth(dialog.width())
    if need > dialog.height():
        dialog.resize(dialog.width(), need)


def _run(d):
    d.adjustSize()
    for label in d.findChildren(QLabel):  # mehrzeilige Texte nicht zusammendrücken lassen
        if not label.wordWrap() and label.text():
            label.setMinimumHeight(label.sizeHint().height())
    grow(d)
    return d.exec()


def gpu_speed(answer):
    """Tempo der Karte je Aufgabe im Vergleich zum ganzen Prozessor; 0, wo sie nur aufhalten würde."""
    limit = {"stack": 0.15, "warp": 0.3, "ai": 0.15}
    speed = {k: answer[k][1] / max(answer[k][0], 1e-9) for k in limit}
    return {k: round(x, 2) if x > limit[k] else 0.0 for k, x in speed.items()}


# ---------- Anleitung ----------
def _scene():
    """Kleine Beispiel-Landschaft; liefert Bild und Bodenmaske."""
    h, w = 190, 270
    y = np.linspace(0, 1, h)[:, None]
    img = np.zeros((h, w, 3), np.float32)
    img[:] = np.array([18, 24, 58]) * (1 - y[..., None]) + np.array([64, 62, 110]) * y[..., None]
    band = np.exp(-((np.arange(w)[None, :] - (60 + 170 * y)) / 26.0) ** 2)
    img += band[..., None] * np.array([55, 50, 62])
    rng = np.random.default_rng(4)
    for _ in range(150):
        cv2.circle(img, (int(rng.integers(w)), int(rng.integers(h))), int(rng.random() > 0.9),
                   (float(rng.integers(150, 255)),) * 3, -1, cv2.LINE_AA)
    ground = np.zeros((h, w), np.uint8)
    hills = [(0, 128), (45, 104), (90, 132), (140, 92), (196, 134), (235, 116), (w, 138), (w, h), (0, h)]
    cv2.fillPoly(ground, [np.array(hills, np.int32)], 1, cv2.LINE_8)
    for x, top, s in ((58, 82, 1.0), (214, 90, 0.9)):  # zwei Tannen ragen in den Himmel
        for k in range(3):
            a, b = int(top + 14 * k * s), int(8 * s + 5 * k * s)
            cv2.fillPoly(ground, [np.array([(x, a), (x - b, a + int(20 * s)), (x + b, a + int(20 * s))])], 1)
    img[ground > 0] = (14, 16, 20)
    return np.clip(img, 0, 255), ground


def howto_pixmap():
    img, ground = _scene()
    h, w = ground.shape
    red = np.float32([235, 60, 70])

    def tint(mask):
        a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7)[..., None] * 0.6
        return img * (1 - a) + red * a

    half = ground.copy()
    half[:, 150:] = 0
    strokes = np.zeros_like(ground)
    cv2.polylines(strokes, [np.array([(8, 172), (140, 168), (12, 150), (138, 140)])], False, 1, 26)
    second = tint((strokes & ground) | (half & ground))
    cv2.circle(second, (150, 146), 15, (255, 255, 255), 2, cv2.LINE_AA)
    panels = [img, second, tint(ground)]
    gap = np.full((h, 14, 3), (23, 26, 35), np.float32)
    sheet = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    big = cv2.resize(np.clip(sheet, 0, 255).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    big = np.ascontiguousarray(big)
    q = QImage(big.data, big.shape[1], big.shape[0], 3 * big.shape[1], QImage.Format_RGB888).copy()
    return QPixmap.fromImage(q)


HOWTO = """
<p><b>Rot = alles, was nicht Himmel ist.</b> Boden, Berge, Bäume, Häuser und Personen müssen rot
maskiert sein. Der Himmel bleibt frei.</p>
<ol>
<li>Oben auf <b>✦ KI-Maske</b> klicken: Alignator färbt den Boden selbst rot.</li>
<li>Fehlt etwas, <b>Maske hinzufügen</b> wählen und Boden, Bäume oder Häuser rot übermalen.</li>
<li>Ist Himmel rot geworden, <b>Maske löschen</b> wählen und dort wegwischen.</li>
<li>Pinselgröße mit dem Regler ändern. Das Mausrad zoomt, für feine Kanten näher heranzoomen.</li>
</ol>
<p>Die Maske wird bei „Landschaft + Milchstraße“ gebraucht. Lieber etwas zu viel
Rot am Horizont als zu wenig. Die rechte Maustaste macht jeweils das Gegenteil. Neu anfangen: Menü ⋯,
„Maske zurücksetzen“.</p>
"""


PARTS = """Enthält: Python (PSF), Qt (LGPLv3), OpenCV (Apache 2.0) mit FFmpeg (LGPL 2.1), numpy (BSD), LibRaw (LGPL 2.1), \
Lensfun (LGPLv3, Daten CC BY-SA 3.0), wgpu (MIT/Apache 2.0), tifffile (BSD), Pillow (MIT-CMU), das KI-Modell \
„skyseg“ von xiongzhu666 (MIT), „BiSeNet“ von CoinCheung (MIT, trainiert mit COCO-Stuff) und eigene Netze \
für Masken, Milchstraße und Entrauschen (trainiert u. a. mit CC0-Panoramen von Poly Haven und ambientCG). Teile des Programmcodes entstanden mit \
KI-Unterstützung.

Lizenz: GPL-3.0-or-later (Datei LICENSE im Programmordner). Alle Lizenzen und Quellcode-Adressen: Datei QUELLEN \
und Ordner lizenzen im Programmordner."""

DONATE_TO = "sascha.pape@gmx.net"
DONATE = """
<p style='font-size:17px'><b>Danke, dass du Alignator benutzt!</b></p>
<p>Alignator ist ein persönliches Projekt und entsteht in meiner Freizeit. Wenn dir das Programm gefällt,
freue ich mich sehr, wenn du mir einen Kaffee ausgibst: Jede Spende ist willkommen, egal wie hoch sie ist.</p>
<p>Der gesamte Erlös wird in dieses Projekt gesteckt.</p>
<p>Klaren Himmel!<br>Sascha Pape</p>
"""


def _close_row(dialog):
    row = QDialogButtonBox(QDialogButtonBox.Close)
    row.button(QDialogButtonBox.Close).setText("Schließen")
    row.rejected.connect(dialog.reject)
    return row


def show_howto(parent):
    d = QDialog(parent)
    d.setWindowTitle("Anleitung: Maske malen")
    v = QVBoxLayout(d)
    pic = QLabel()
    pic.setPixmap(howto_pixmap().scaledToWidth(780, Qt.SmoothTransformation))
    v.addWidget(pic)
    names = spaced(QHBoxLayout())
    for text in ("1 · Aufnahme", "2 · Boden rot übermalen", "3 · Fertig: alles außer Himmel ist rot"):
        label = QLabel(text)
        label.setAlignment(Qt.AlignCenter)
        names.addWidget(label, 1)
    v.addLayout(names)
    text = QLabel(i18n.HOWTO_EN if i18n.language == "en" else HOWTO)
    text.setWordWrap(True)
    text.setTextFormat(Qt.RichText)
    v.addWidget(text)
    v.addWidget(_close_row(d))
    i18n.apply(d)
    _run(d)


def show_version(parent, icon):
    d = QDialog(parent)
    d.setWindowTitle("Version")
    v = QVBoxLayout(d)
    row = spaced(QHBoxLayout())
    pic = QLabel()
    pic.setPixmap(QPixmap(icon).scaledToWidth(96, Qt.SmoothTransformation))
    row.addWidget(pic)
    bits = 64 if sys.maxsize > 2 ** 32 else 32
    text = QLabel(f"<p style='font-size:21px'><b>Alignator</b></p><p>{tr(f'Ein Projekt von {AUTHOR}')}</p>"
                  f"<p>{tr(f'Version {__version__} ({bits} Bit)')}</p>")
    row.addWidget(text, 1)
    v.addLayout(row)
    parts = QLabel(i18n.PARTS_EN if i18n.language == "en" else PARTS)
    parts.setObjectName("hint")
    parts.setWordWrap(True)
    v.addWidget(parts)
    owner = QLabel(COPYRIGHT)
    owner.setObjectName("hint")
    v.addWidget(owner)
    v.addWidget(_close_row(d))
    d.setMinimumWidth(460)
    i18n.apply(d)
    _run(d)


# ---------- Deinstallation ----------
class Uninstall(QDialog):
    """Entfernt Alignator so, wie es installiert wurde. Danach ist self.removed True und das Programm beendet sich."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle(tr("Alignator deinstallieren"))
        self.setMinimumWidth(480)
        self.how, self.job, self.removed = removal.kind(), None, False
        v = QVBoxLayout(self)
        self.text = QLabel({
            "": "Diese Kopie wurde aus dem Quellcode gestartet und ist nicht installiert. Zum Entfernen genügt es, "
                "ihren Ordner zu löschen.",
            "flatpak": "Alignator ist als Flatpak installiert. Entfernen lässt es sich im Softwaremanager oder mit "
                       "diesem Befehl im Terminal:",
        }.get(self.how, "Entfernt werden das Programm, der Eintrag im Startmenü und die Verknüpfungen. "
                        "Deine Fotos und gestapelten Bilder bleiben erhalten."))
        self.text.setWordWrap(True)
        v.addWidget(self.text)
        self.manual = self.how == "flatpak" or self.how in ("deb", "rpm") and not removal.command(self.how)
        if self.manual:
            line = QLabel(removal.TERMINAL[self.how])
            line.setTextFormat(Qt.PlainText)
            line.setTextInteractionFlags(Qt.TextSelectableByMouse)
            v.addWidget(line)
        self.personal = QCheckBox("Auch meine Einstellungen, das Gelernte und geladene KI-Dateien löschen")
        self.personal.setVisible(self.how in ("deb", "rpm", "appimage") and not self.manual)
        v.addWidget(self.personal)
        row = QDialogButtonBox()
        self.close_button = row.addButton("Abbrechen", QDialogButtonBox.RejectRole)
        self.button = row.addButton("Deinstallieren", QDialogButtonBox.ActionRole)
        self.button.setVisible(bool(self.how) and not self.manual)
        self.button.clicked.connect(self.run)
        row.rejected.connect(self.reject)
        v.addWidget(row)
        i18n.apply(self)

    def run(self):
        if self.how == "windows":  # fragt selbst nach und braucht das beendete Programm
            subprocess.Popen([removal.windows_uninstaller()])
            self.finish()
            return
        self.button.setEnabled(False)
        self.close_button.setEnabled(False)
        self.text.setText(tr("Alignator wird entfernt …"))
        how = self.how
        self.job = Job(lambda progress, stopped: (True, "") if how == "appimage" else removal.remove_package(how), self)
        self.job.done.connect(self.package_gone)
        self.job.start()

    def package_gone(self, answer, error):
        done, note = answer if answer else (False, error)
        if not done:
            self.text.setText(tr(note))
            self.button.setEnabled(True)
            self.close_button.setEnabled(True)
            grow(self)
            return
        removal.remove_shortcuts()
        if self.personal.isChecked():
            removal.remove_personal()
        self.finish()

    def finish(self):
        self.removed = True
        self.accept()

    def reject(self):
        if not (self.job and self.job.isRunning()):
            super().reject()


# ---------- Spenden und Kameras ----------
def donate_url():
    return ("https://www.paypal.com/cgi-bin/webscr?cmd=_donations&business=" + quote(DONATE_TO, safe="")
            + "&item_name=Alignator&currency_code=EUR")


def show_donate(parent):
    d = QDialog(parent)
    d.setWindowTitle("Buy me a Coffee")
    v = QVBoxLayout(d)
    text = QLabel(i18n.DONATE_EN if i18n.language == "en" else DONATE)
    text.setWordWrap(True)
    v.addWidget(text)
    address = QLabel(f"PayPal: <b>{DONATE_TO}</b>")
    address.setTextInteractionFlags(Qt.TextSelectableByMouse)
    v.addWidget(address)
    note = QLabel()
    note.setObjectName("hint")
    row = spaced(QHBoxLayout())
    pay = QPushButton("Mit PayPal spenden")
    pay.setObjectName("primary")

    def open_paypal():
        if not QDesktopServices.openUrl(QUrl(donate_url())):
            note.setText(tr("Der Browser ließ sich nicht öffnen. Bitte die Adresse in PayPal eingeben."))

    def copy():
        QApplication.clipboard().setText(DONATE_TO)
        note.setText(tr("Adresse kopiert."))

    pay.clicked.connect(open_paypal)
    take = QPushButton("Adresse kopieren")
    take.clicked.connect(copy)
    row.addWidget(pay, 1)
    row.addWidget(take)
    v.addLayout(row)
    v.addWidget(note)
    v.addWidget(_close_row(d))
    d.setMinimumWidth(480)
    i18n.apply(d)
    _run(d)


def cameras():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "daten", "kameras.txt")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().split("\n")[:-1]
    except OSError:
        return []


def show_cameras(parent):
    d = QDialog(parent)
    d.setWindowTitle("Unterstützte Kameras")
    d.resize(480, 520)
    v = QVBoxLayout(d)
    names = cameras()
    info = QLabel(f"{len(names)} Kameras (LibRaw {librawshim.version()}). Dazu kommen alle Kameras, die DNG "
                  "aufnehmen.")
    info.setWordWrap(True)
    v.addWidget(info)
    search = QLineEdit()
    search.setPlaceholderText("Suchen …")
    v.addWidget(search)
    box = QListWidget()
    v.addWidget(box, 1)

    def fill(text=""):
        words = text.lower().split()
        box.clear()
        box.addItems([n for n in names if all(w in n.lower() for w in words)])

    search.textChanged.connect(fill)
    fill()
    v.addWidget(_close_row(d))
    i18n.apply(d)
    _run(d)


# ---------- KI-Inhalte ----------
class AiContent(QDialog):
    """Zeigt alle KI-Bestandteile und installiert beim Öffnen sofort, was fehlt."""

    def __init__(self, parent, settings):
        super().__init__(parent)
        self.setWindowTitle("KI-Inhalte")
        self.setMinimumWidth(520)
        self.settings, self.job = settings, None
        v = QVBoxLayout(self)
        form = QFormLayout()
        form.setHorizontalSpacing(24)
        v.addLayout(form)
        self.small, self.team, self.clean, self.large = QLabel(), QLabel(), QLabel(), QLabel()
        form.addRow("Himmelserkennung", self.small)
        form.addRow("KI-Team für genaue Masken", self.team)
        form.addRow("KI-Entrauschen", self.clean)
        form.addRow("Große Himmelserkennung (176 MB)", self.large)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        v.addWidget(self.bar)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.PlainText)
        v.addWidget(self.text)
        note = QLabel("Die KI rechnet nur auf deinem Rechner. Es werden keine Bilder übertragen.")
        note.setObjectName("hint")
        note.setWordWrap(True)
        v.addWidget(note)
        row = spaced(QHBoxLayout())
        self.again = QPushButton("Erneut versuchen")
        self.again.clicked.connect(self._install)
        self.remove = QPushButton("Große Himmelserkennung entfernen")
        self.remove.clicked.connect(self._remove)
        row.addWidget(self.again)
        row.addWidget(self.remove)
        row.addStretch()
        v.addLayout(row)
        self.close_row = _close_row(self)
        v.addWidget(self.close_row)
        i18n.apply(self)
        self._install()

    def _show(self, busy):
        self.small.setText(tr(f"✓ installiert (Version {ai.model_version()})"))
        self.clean.setText(tr("✓ installiert" if denoise.available() else "fehlt"))
        self.team.setText(tr("✓ installiert" if ai.team_available() else "fehlt"))
        self.large.setText(tr("✓ installiert" if ai.large_installed() else "wird geladen …" if busy else
                              "nicht installiert"))
        self.bar.setVisible(busy)
        self.remove.setVisible(ai.large_installed() and not busy)
        self.close_row.button(QDialogButtonBox.Close).setText(tr("Abbrechen" if busy else "Schließen"))

    def _install(self):
        repo = self.settings["update_repo"] or updates.default_repo()
        self.again.hide()
        self.bar.setValue(0)
        self.text.setText(tr("KI-Inhalte werden geladen und installiert …"))

        def job(progress, stopped):
            if not ai.large_installed():
                ai.install_large(lambda f: progress(0.95 * f), stopped)
            if repo and not stopped():  # neuere Himmelserkennung aus dem eigenen Projekt
                found = updates.check(repo)["model"]
                if found:
                    updates.install_model(found, lambda f: progress(0.95 + 0.05 * f), stopped)

        def finished(_, error):
            self._show(False)
            self.again.setVisible(bool(error))
            self.text.setText(tr(error or "Alle KI-Inhalte sind installiert und werden ab sofort benutzt."))
            grow(self)

        self._show(True)
        self.job = Job(job, self)
        self.job.progress.connect(lambda x: self.bar.setValue(int(x * 1000)))
        self.job.done.connect(finished)
        self.job.start()

    def _remove(self):
        try:
            ai.remove_large()
        except OSError as e:
            self.text.setText(str(e))
            return
        self._show(False)
        self.again.setText(tr("Laden und installieren"))
        self.again.show()
        self.text.setText(tr("Entfernt. Es wird wieder die mitgelieferte Himmelserkennung benutzt."))

    def done(self, code):
        if self.job and self.job.isRunning():
            self.job.stop = True
            self.job.wait()
        super().done(code)


# ---------- Exif-Daten ----------
def _number(v, digits=1):
    text = f"{v:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{v:.0f}"
    return text if i18n.language == "en" else text.replace(".", ",")


def _seconds(t):
    text = io.seconds_text(t)
    return text if i18n.language == "en" else text.replace(".", ",")


def camera_name(info):
    make, model = (info.get("make") or "").strip(), (info.get("model") or "").strip()
    return model if model.lower().startswith(make.lower()) else f"{make} {model}".strip()


def gear_text(info):
    """Kamera, Objektiv und Blende in einer Zeile. Was nicht in den Dateien steht, fehlt einfach."""
    lens = (info.get("lens") or "").strip(" -\0")
    aperture = info.get("aperture")
    return " · ".join(v for v in (camera_name(info), lens, f"f/{_number(aperture)}" if aperture else "") if v)


def exif_rows(path, shown, info, saved=""):
    """Zeilen (Bezeichnung, angezeigtes Bild, gestapeltes Bild). info: Aufnahmedaten des Stapels oder {}."""
    unknown = "–"

    def common(d):
        size = d.get("result_size") or d.get("size")
        balance = []
        if d.get("wb_mode"):
            balance.append(tr("Automatisch" if d["wb_mode"] == "auto" else "Manuell"))
        kelvin = io.colour_temperature(d["matrix"], d["wb"]) if "matrix" in d else None
        if kelvin:
            balance.append(tr(f"etwa {round(kelvin / 50) * 50:.0f} K"))
        t = d.get("time")
        return {
            "Kamera": camera_name(d), "Objektiv": d.get("lens") or "",
            "Brennweite": f"{_number(d['focal'])} mm" if d.get("focal") else "",
            "Blende": f"f/{_number(d['aperture'])}" if d.get("aperture") else "",
            "ISO-Wert": f"{d['iso']:.0f}" if d.get("iso") else "",
            "Weißabgleich": ", ".join(balance),
            "Verschlusszeit": _seconds(d.get("shutter")),
            "Aufnahmezeit": ("{2:02d}.{1:02d}.{0:04d}, {3:02d}:{4:02d}" if i18n.language == "de" else
                             "{0:04d}-{1:02d}-{2:02d}, {3:02d}:{4:02d}").format(*t) if t and t[0] else "",
            "Bildgröße": f"{size[0]} × {size[1]} px" if size else ""}

    left = common(shown)
    left.update({"Datei": os.path.basename(path), "Aufnahmen": "1", "Gesamte Belichtungszeit": left["Verschlusszeit"]})
    right = dict.fromkeys(left, "")
    if info.get("frames"):
        right = common(info)
        n, times, isos = info["frames"], info.get("shutters", []), info.get("isos", [])
        if times:
            right["Verschlusszeit"] = f"{n} × {_seconds(times[0])}" if times[-1] < 1.02 * times[0] else \
                f"{_seconds(times[0])} – {_seconds(times[-1])}"
        if len(isos) > 1:
            right["ISO-Wert"] = f"{isos[0]} – {isos[-1]}"
        right["Gesamte Belichtungszeit"] = total_text(info)
        right["Aufnahmen"] = str(n)
        right["Datei"] = os.path.basename(saved) if saved else tr("noch nicht gespeichert")
    order = ("Datei", "Kamera", "Objektiv", "Brennweite", "Blende", "ISO-Wert", "Weißabgleich", "Verschlusszeit",
             "Aufnahmen", "Gesamte Belichtungszeit", "Aufnahmezeit", "Bildgröße")
    return [(k, left[k] or unknown, right[k] or unknown) for k in order]


def total_text(info):
    """Gesamte Belichtungszeit des Stapels; ab einer Minute auch in Sekunden."""
    total = info.get("total")
    if not total:
        return ""
    return _seconds(total) if total < 60 else f"{_seconds(total)} ({_number(total, 0)} s)"


def show_stacked(parent, info):
    """Liste aller Aufnahmen mit Belichtungszeit; nicht verwendete sind gekennzeichnet."""
    d = QDialog(parent)
    d.setWindowTitle(tr("Gestapelte Bilder"))
    d.setMinimumWidth(480)
    v = QVBoxLayout(d)
    images = info.get("images", [])
    n = sum(used for *_, used in images)
    head = QLabel(f"{n} von {len(images)} Bildern gestapelt")
    v.addWidget(head)
    time = QLabel(f"Gesamte Belichtungszeit: {total_text(info) or '–'}")
    v.addWidget(time)
    v.addSpacing(6)
    rows = QListWidget()
    rows.setMinimumHeight(260)
    for path, seconds, used in images:
        text = f"{'✓' if used else '✗'}  {os.path.basename(path)}   {_seconds(seconds) or '–'}"
        rows.addItem(text if used else f"{text}   {tr('nicht verwendet')}")
    v.addWidget(rows, 1)
    if n < len(images):
        note = QLabel("Warum ein Bild nicht verwendet wurde, steht im Protokoll.")
        note.setObjectName("hint")
        note.setWordWrap(True)
        v.addWidget(note)
    _close_row(d)
    i18n.apply(d)
    _run(d)


def show_exif(parent, path, info, saved=""):
    d = QDialog(parent)
    d.setWindowTitle("Exif-Daten")
    d.setMinimumWidth(680)
    v = QVBoxLayout(d)
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        rows = exif_rows(path, io.photo_data(path) if path else {}, info, saved)
    finally:
        QApplication.restoreOverrideCursor()
    grid = QGridLayout()
    grid.setHorizontalSpacing(26)
    grid.setVerticalSpacing(9)
    grid.setColumnStretch(1, 1)
    grid.setColumnStretch(2, 1)
    v.addLayout(grid)
    for k, text in ((1, "Angezeigtes Bild"), (2, "Gestapeltes Bild")):
        head = QLabel(f"<b>{tr(text)}</b>")
        grid.addWidget(head, 0, k)
    for y, row in enumerate(rows, 1):
        for x, text in enumerate(row):
            label = QLabel(tr(text) if x == 0 else text)
            label.setTextFormat(Qt.PlainText)  # Angaben aus Dateien nie als HTML anzeigen
            label.setWordWrap(x > 0)
            if x:
                label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            else:
                label.setObjectName("hint")
            grid.addWidget(label, y, x)
    if not info.get("frames"):
        note = QLabel("Es ist noch kein Bild gestapelt. Nach dem Stapeln stehen seine Daten rechts." if path else
                      "Noch keine Aufnahmen geladen.")
        note.setObjectName("hint")
        note.setWordWrap(True)
        v.addSpacing(6)
        v.addWidget(note)
    buttons = _close_row(d)
    copy = buttons.addButton("Kopieren", QDialogButtonBox.ActionRole)
    plain = "\n".join([f"\t{tr('Angezeigtes Bild')}\t{tr('Gestapeltes Bild')}"]
                      + [f"{tr(a)}\t{b}\t{c}" for a, b, c in rows])
    copy.clicked.connect(lambda: QApplication.clipboard().setText(plain))
    v.addSpacing(6)
    v.addWidget(buttons)
    i18n.apply(d)
    _run(d)


# ---------- RAW-Konverter ----------
class Converters(QDialog):
    """Liste der Programme, in denen die fertigen Bilder weiterbearbeitet werden."""

    def __init__(self, parent, settings):
        super().__init__(parent)
        self.setWindowTitle("RAW-Konverter einrichten")
        self.setMinimumWidth(600)
        self.entries = handover.chosen(settings)
        self.single = settings["converter_format"]
        v = QVBoxLayout(self)
        info = QLabel("Hier kannst du mehrere Programme eintragen. Bei mehreren fragt „An RAW-Konverter übergeben“, "
                      "welches das fertige Bild öffnen soll. Das oberste ist dein Standard." if not handover.FLATPAK else
                      "In der Flatpak-Ausgabe fragt dein System beim Übergeben selbst, mit welchem Programm "
                      "das Bild geöffnet werden soll.")
        info.setWordWrap(True)
        v.addWidget(info)
        self.list = QListWidget()
        self.list.setMinimumHeight(130)
        self.add_button, self.browse_button = QPushButton("Gefundenes hinzufügen"), QPushButton("Programmdatei auswählen …")
        self.browse_button.setToolTip("Unter Windows die .exe, unter Linux das Programm, ein AppImage oder eine "
                                      ".desktop-Datei")
        self.found = QMenu(self.add_button)
        self.add_button.setMenu(self.found)
        for name, path in handover.installed():
            self.found.addAction(name, lambda *_, p=path: self.add(p))
        self.add_button.setEnabled(not self.found.isEmpty())
        self.browse_button.clicked.connect(self._browse)
        self.up, self.remove = QPushButton("Als Standard"), QPushButton("Entfernen")
        self.up.clicked.connect(self._first)
        self.remove.clicked.connect(self._remove)
        self.place = QLabel()
        self.place.setObjectName("hint")
        self.place.setWordWrap(True)
        self.place.setTextInteractionFlags(Qt.TextSelectableByMouse)
        if not handover.FLATPAK:
            row = spaced(QHBoxLayout())
            row.addWidget(self.add_button)
            row.addWidget(self.browse_button)
            row.addStretch()
            v.addLayout(row)
            v.addWidget(self.list)
            row = spaced(QHBoxLayout())
            row.addWidget(self.up)
            row.addWidget(self.remove)
            row.addStretch()
            v.addLayout(row)
            v.addWidget(self.place)
        self.format = QComboBox()
        self.format.addItem("DNG, wie eine RAW-Datei (empfohlen)", "dng")
        self.format.addItem("TIFF 16 Bit, falls das Programm kein DNG öffnet", "tif")
        self.format.setCurrentIndex(max(0, self.format.findData(self.single)))
        self.format.currentIndexChanged.connect(self._format_changed)
        form = QFormLayout()
        form.addRow("Format", self.format)
        v.addLayout(form)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Übernehmen")
        self.buttons.button(QDialogButtonBox.Cancel).setText("Abbrechen")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)
        self.list.currentRowChanged.connect(lambda _: self._show())
        i18n.apply(self)
        self.fill(0)

    def fill(self, row):
        self.list.blockSignals(True)
        self.list.clear()
        for k, e in enumerate(self.entries):
            self.list.addItem(("★  " if k == 0 else "     ") + handover.label(e["path"]) + f"  ({e['format'].upper()})")
        self.list.setCurrentRow(min(row, len(self.entries) - 1))
        self.list.blockSignals(False)
        self._show()

    def current(self):
        k = self.list.currentRow()
        return self.entries[k] if 0 <= k < len(self.entries) else None

    def _show(self):
        e = self.current()
        trouble = handover.problem(e["path"]) if e else "Noch kein Programm ausgewählt."
        self.place.setText(tr(trouble) if trouble else e["path"])
        self.up.setEnabled(bool(e) and self.list.currentRow() > 0)
        self.remove.setEnabled(bool(e))
        if not handover.FLATPAK:
            self.format.setEnabled(bool(e))
        if e:
            self.format.blockSignals(True)
            self.format.setCurrentIndex(self.format.findData(e["format"]))
            self.format.blockSignals(False)
        grow(self)

    def _format_changed(self, *_):
        self.single = self.format.currentData()
        if self.current():
            self.current()["format"] = self.single
            self.fill(self.list.currentRow())

    def add(self, path):
        """Trägt ein Programm ein; ungeeignete Dateien werden mit Begründung abgelehnt."""
        trouble = handover.problem(path)
        if trouble:
            self.place.setText(tr(trouble))
            grow(self)
            return False
        known = [e["path"] for e in self.entries]
        if path not in known:
            self.entries.append({"path": path, "format": handover.suggested_format(path)})
        self.fill(known.index(path) if path in known else len(known))
        return True

    def _first(self):
        self.entries.insert(0, self.entries.pop(self.list.currentRow()))
        self.fill(0)

    def _remove(self):
        k = self.list.currentRow()
        del self.entries[k]
        self.fill(max(0, k - 1))

    def _browse(self):
        if handover.WINDOWS:
            start, pattern = os.environ.get("ProgramFiles", ""), tr("Programme (*.exe *.bat *.cmd)")
        else:
            start, pattern = "/usr/bin", tr("Alle Dateien (*)")
        if self.current():
            start = os.path.dirname(self.current()["path"])
        path, _ = QFileDialog.getOpenFileName(self, tr("Programmdatei auswählen"), start, pattern)
        if path:
            self.add(os.path.normpath(path))

    def result_values(self):
        first = self.entries[0] if self.entries else {"path": "", "format": self.single}
        return {"converters": self.entries, "converter": first["path"], "converter_format": first["format"]}


# ---------- Leistung ----------
class Performance(QDialog):
    def __init__(self, parent, settings, gpus, test=False, note=""):
        super().__init__(parent)
        self.setWindowTitle("Leistung und Hardware")
        self.setMinimumWidth(620)
        self.values, self.job = settings, None
        n, best = hardware.logical_cores(), hardware.recommended_cores()
        v = QVBoxLayout(self)
        lines = [f"Prozessor: {hardware.cpu_name()} ({n} Kerne/Threads)",
                 f"Arbeitsspeicher: {hardware.total_ram() / 2 ** 30:.0f} GB",
                 f"Grafikkarte: {', '.join(gpus) if gpus else 'keine nutzbare gefunden'}"]
        found = QLabel(f"<p><b>{tr('Gefundene Hardware')}</b></p><p>"
                       + "<br>".join(html.escape(tr(x)) for x in lines) + "</p>")
        found.setWordWrap(True)
        v.addWidget(found)
        form = QFormLayout()
        v.addLayout(form)
        row = spaced(QHBoxLayout())
        self.cores = QSlider(Qt.Horizontal)
        self.cores.setRange(1, n)
        self.cores.setValue(settings["cores"] or best)
        self.cores_label = QLabel()
        self.cores_label.setMinimumWidth(150)
        self.cores.valueChanged.connect(self._show_cores)
        row.addWidget(self.cores, 1)
        row.addWidget(self.cores_label)
        form.addRow("Prozessorkerne", row)
        self.best = best
        self._show_cores(self.cores.value())
        self.ram = QSpinBox()
        self.ram.setRange(0, 1000000)
        self.ram.setSingleStep(500)
        self.ram.setSpecialValueText("automatisch")
        self.ram.setSuffix(" MB")
        self.ram.setValue(settings["ram_mb"])
        form.addRow("Arbeitsspeicher", self.ram)
        self.gpu = QCheckBox("Grafikkarte (GPU) gemeinsam mit dem Prozessor benutzen")
        self.gpu.setChecked(settings["gpu"] and bool(gpus))
        self.gpu.setEnabled(bool(gpus))
        form.addRow("", self.gpu)
        self.names = QComboBox()
        self.names.addItems(gpus)
        if settings["gpu_name"] in gpus:
            self.names.setCurrentText(settings["gpu_name"])
        self.names.setEnabled(len(gpus) > 1)
        form.addRow("Karte", self.names)
        self.test = QPushButton("Grafikkarte testen")
        self.test.setEnabled(bool(gpus))
        self.test.clicked.connect(self._test)
        self.answer = QLabel("RAW-Entwicklung und Sternsuche laufen immer auf dem Prozessor." if gpus else
                             note or "Benötigt wird ein aktueller Grafiktreiber mit Vulkan (Windows auch DirectX 12).")
        self.answer.setTextInteractionFlags(Qt.TextSelectableByMouse)  # Befehle zum Kopieren
        self.answer.setWordWrap(True)
        form.addRow("", self.test)
        form.addRow(self.answer)
        self.temp = settings["temp_dir"]
        row = spaced(QHBoxLayout())
        self.temp_label = QLabel(self.temp or "neben den Aufnahmen")
        self.temp_label.setWordWrap(True)
        choose = QPushButton("Ordner …")
        choose.clicked.connect(self._choose_temp)
        row.addWidget(self.temp_label, 1)
        row.addWidget(choose)
        form.addRow("Zwischendateien", row)
        row = spaced(QHBoxLayout())
        reset = QPushButton("Empfohlene Werte")
        reset.clicked.connect(self._reset)
        row.addWidget(reset)
        row.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Cancel).setText("Abbrechen")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        row.addWidget(buttons)
        v.addLayout(row)
        self.use, self.tested = dict(settings["gpu_use"]), settings["gpu_setup"]
        i18n.apply(self)
        if test and gpus:
            self._test()

    def _say(self, text):
        self.answer.setText(text)
        grow(self)

    def showEvent(self, event):
        super().showEvent(event)
        grow(self)

    def _choose_temp(self):
        folder = QFileDialog.getExistingDirectory(self, tr("Ordner für Zwischendateien"), self.temp)
        if folder:
            self.temp = folder
            self.temp_label.setText(folder)

    def _show_cores(self, n):
        self.cores_label.setText(tr(f"{n}" + (" (empfohlen)" if n == self.best else "")))

    def _reset(self):
        self.cores.setValue(self.best)
        self.ram.setValue(0)
        self.temp = ""
        self.temp_label.setText(tr("neben den Aufnahmen"))

    def _test(self):
        self.test.setEnabled(False)
        self._say(tr("Test läuft …"))
        name = self.names.currentText()
        self.job = Job(lambda progress, stopped: ask_self("--gpu-test", name), self)
        self.job.done.connect(self._tested)
        self.job.start()

    def _tested(self, r, error):
        self.test.setEnabled(True)
        if not r or not r.get("ok"):
            self.gpu.setChecked(False)
            self.use, self.tested = {}, ""
            self._say(tr("Test fehlgeschlagen – bitte beim Prozessor bleiben. "
                         + str((r or {}).get("error", ""))))
            return
        self.use, self.tested = gpu_speed(r), self.names.currentText()
        names = {"stack": "Stapeln", "warp": "Ausrichten", "ai": "KI-Entrauschen"}
        jobs = ", ".join(tr(names[k]) for k, x in self.use.items() if x) or tr("nichts, sie würde nur aufhalten")
        speed = {k: r[k][1] / max(r[k][0], 1e-9) for k in names}
        self.gpu.setChecked(any(self.use.values()))
        self._say(tr(
            f"Ergebnis stimmt. Tempo der Karte allein, verglichen mit dem ganzen Prozessor: Stapeln "
            f"{speed['stack']:.1f}×, Ausrichten {speed['warp']:.1f}×, KI-Entrauschen {speed['ai']:.1f}×. "
            f"Gemeinsam mit dem Prozessor arbeitet sie an: {jobs}."))

    def done(self, code):
        if self.job:
            self.job.wait()
        super().done(code)

    def result_values(self):
        n = self.cores.value()
        return {"cores": 0 if n == self.best else n, "ram_mb": self.ram.value(),
                "gpu": self.gpu.isChecked(), "gpu_name": self.names.currentText(),
                "gpu_use": self.use, "gpu_setup": self.tested, "temp_dir": self.temp}


# ---------- Updates ----------
class Updates(QDialog):
    def __init__(self, parent, settings, found=None):
        super().__init__(parent)
        self.setWindowTitle("Updates")
        self.setMinimumWidth(540)
        self.settings, self.found, self.job = settings, found, None
        self.again = False  # nach dem Schließen neu starten
        v = spaced(QVBoxLayout(self), 12)
        self.head = QLabel()
        self.head.setObjectName("figure")
        v.addWidget(self.head)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.PlainText)  # Texte aus dem Netz nie als HTML anzeigen
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.text)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.hide()
        v.addWidget(self.bar)
        self.program = QPushButton("Jetzt aktualisieren")
        self.program.setObjectName("primary")
        self.program.clicked.connect(lambda: self._install("program"))
        self.restart = QPushButton("Alignator neu starten")
        self.restart.setObjectName("primary")
        self.restart.clicked.connect(self._restart)
        self.restart.hide()
        self.model = QPushButton("KI-Modell aktualisieren")
        self.model.clicked.connect(lambda: self._install("model"))
        for b in (self.program, self.restart, self.model):
            v.addWidget(b)
        self.check = QCheckBox("Bei jedem Start nach Updates suchen")
        self.check.setChecked(settings["update_check"])
        self.auto = QCheckBox("Updates automatisch einspielen")
        self.auto.setToolTip("AppImage und Windows aktualisieren sich dann von selbst. Bei deb und rpm fragt das "
                             "System vorher nach deinem Passwort.")
        self.auto.setChecked(settings["update_auto"])
        self.auto.setEnabled(self.check.isChecked())
        self.check.toggled.connect(self.auto.setEnabled)
        v.addWidget(self.check)
        v.addWidget(self.auto)
        row = spaced(QHBoxLayout())
        label = QLabel("Quelle auf GitHub")
        label.setObjectName("hint")
        row.addWidget(label)
        self.repo = QLineEdit(settings["update_repo"] or updates.default_repo())
        self.repo.setPlaceholderText("name/projekt")
        row.addWidget(self.repo, 1)
        self.page = QPushButton("Im Browser öffnen")
        self.page.clicked.connect(self._open_page)
        row.addWidget(self.page)
        v.addLayout(row)
        row = spaced(QHBoxLayout())
        self.search = QPushButton("Jetzt suchen")
        self.search.clicked.connect(self._search)
        row.addWidget(self.search)
        row.addStretch(1)
        close = QPushButton("Schließen")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        v.addLayout(row)
        i18n.apply(self)
        self._show()
        if found is None and updates.clean_repo(self.repo.text()):
            QTimer.singleShot(0, self._search)  # wer das Fenster öffnet, will es wissen

    def _show(self):
        f = self.found or {}
        program, model = f.get("program"), f.get("model")
        self.program.setVisible(bool(program))
        self.model.setVisible(bool(model))
        self.head.setText(tr(f"Alignator {program['version']} ist da" if program else f"Installiert: Alignator {__version__}"))
        if self.found is None:
            self.text.setText(tr("Noch nicht gesucht." if self.repo.text() else
                              "Es ist noch keine Update-Adresse hinterlegt. Trage das GitHub-Projekt ein, in dem "
                              "die neuen Versionen veröffentlicht werden."))
            return
        lines = []
        if program:
            lines.append(f"Installiert ist Version {__version__}.")
        elif f.get("newest"):
            lines.append(f"Neueste Version auf GitHub: {f['newest']}")
        if model:
            lines.append(f"Neues KI-Modell: {model['version']}")
        if f.get("note"):
            lines.append(f["note"])
        elif not program and not model:
            lines.append("Alles ist auf dem neuesten Stand.")
        notes = program["notes"] if program else ""
        self.text.setText("\n".join(tr(x) for x in lines) + ("\n\n" + notes[:800] if notes else ""))

    def _busy(self, on):
        for b in (self.search, self.program, self.model, self.restart):
            b.setEnabled(not on)
        self.bar.setValue(0)
        self.bar.setVisible(on)

    def _run(self, job, finished):
        self._busy(True)
        self.job = Job(job, self)
        self.job.progress.connect(lambda x: self.bar.setValue(int(x * 1000)))
        self.job.done.connect(finished)
        self.job.start()

    def _open_page(self):
        repo = updates.clean_repo(self.repo.text())
        if repo:
            QDesktopServices.openUrl(QUrl(updates.PAGE.format(repo)))

    def _search(self):
        repo = updates.clean_repo(self.repo.text())
        if not repo:
            self.text.setText(tr("Bitte das GitHub-Projekt in der Form name/projekt eintragen."))
            return
        self.text.setText(tr("Suche nach Updates …"))

        def finished(found, error):
            self._busy(False)
            if error:
                self.text.setText(tr(error))
            else:
                self.found = found
                self._show()

        self._run(lambda progress, stopped: updates.check(repo), finished)

    def _install(self, what):
        info = self.found[what]
        install = updates.install_program if what == "program" else updates.install_model
        self.text.setText(tr("Wird geladen und eingespielt …"))

        def finished(message, error):
            self._busy(False)
            if not error:
                self.found[what] = None
                self.program.setVisible(bool(self.found.get("program")))
                self.model.setVisible(bool(self.found.get("model")))
                self.restart.setVisible(what == "program" and updates.package_kind() in ("windows", "appimage", "deb", "rpm"))
            self.text.setText(tr(error or message or "KI-Modell aktualisiert."))

        self._run(lambda progress, stopped: install(info, progress, stopped), finished)

    def _restart(self):
        self.again = True
        self.accept()

    def done(self, code):
        if self.job and self.job.isRunning():
            self.job.stop = True
            self.job.wait()
        repo = updates.clean_repo(self.repo.text())
        self.settings["update_repo"] = "" if repo == updates.default_repo() else repo
        self.settings["update_check"] = self.check.isChecked()
        self.settings["update_auto"] = self.auto.isChecked()
        config.save(self.settings)
        super().done(code)

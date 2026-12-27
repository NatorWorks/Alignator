"""Grafische Oberfläche (Qt / PySide6) für Linux und Windows."""
import os
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
from .qt import (QApplication, QBrush, QButtonGroup, QCheckBox, QColor, QComboBox, QDesktopServices,
                 QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsScene, QGraphicsView,
                 QHBoxLayout, QIcon, QImage, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                 QMessageBox, QPainter, QPainterPath, QPen, QPixmap, QPlainTextEdit, QPointF,
                 QProgressBar, QPushButton, QScrollArea, QSize, QSizePolicy, QSlider, QSpinBox, Qt,
                 QThread, QT6, QTimer, QToolButton, QTranslator, QUrl, QVBoxLayout, QWidget, Signal, position)
from . import AUTHOR, COPYRIGHT, ai, align, config, desktop, dialogs, handover, i18n, learning, lens, post, sky, themes, updates
from . import imageio as io
from .i18n import tr
from .pipeline import METHODS, MODES, Cancelled, Pipeline, Settings

DIST = {"off": "Aus", "lens": "Objektiv (Tele)", "complex": "Weitwinkel"}
LP = {"off": "Aus", "deepsky": "Teleskop", "uneven": "Weitwinkel",
      "iaa": "Weitwinkel, Vordergrund schützen"}
SPACE = {"srgb": "sRGB", "adobe": "Adobe RGB", "linear": "Linear"}
SKY = {"full": "Ganzes Bild", "auto": "Automatisch (KI)", "boundary": "Grenzlinie",
       "mask": "Selbst gemalt"}
PRESETS = [("freeze", "🏔  Landschaft + Milchstraße", "Festes Stativ: Sterne ausrichten, Boden bleibt scharf"),
           ("align", "✨  Nachgeführt", "Montierung oder reiner Himmel: Sterne ausrichten"),
           ("trails", "🌀  Startrails", "Sterne ziehen Kreise")]

ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "daten", "alignator.png")


def to_pixmap(rgb):
    h, w = rgb.shape[:2]
    rgb = np.ascontiguousarray(rgb)
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def spaced(layout, gap=10):
    """Knöpfe nebeneinander sollen erkennbar getrennt stehen."""
    layout.setSpacing(gap)
    return layout


def coffee_cup(colour):
    """Kaffeetasse mit Dampf in der Schriftfarbe des Designs; gezeichnet, damit sie überall gleich aussieht."""
    pix = QPixmap(80, 80)  # vierfach, scharf auch auf hochauflösenden Bildschirmen
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.scale(4, 4)
    pen = QPen(QColor(colour), 1.6)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    handle = QPainterPath(QPointF(14, 9.3))
    handle.cubicTo(QPointF(19.6, 8.4), QPointF(19.6, 14.6), QPointF(13.4, 13.8))
    painter.drawPath(handle)
    for x in (5.6, 8.5, 11.4):
        steam = QPainterPath(QPointF(x, 5.6))
        steam.cubicTo(QPointF(x - 1.6, 4), QPointF(x + 1.6, 3), QPointF(x, 1.4))
        painter.drawPath(steam)
    cup = QPainterPath(QPointF(3, 8))
    cup.lineTo(14, 8)
    cup.lineTo(14, 12)
    cup.cubicTo(QPointF(14, 17), QPointF(3, 17), QPointF(3, 12))
    cup.closeSubpath()
    painter.setBrush(QColor(colour))
    painter.drawPath(cup)
    painter.drawLine(QPointF(2, 18.8), QPointF(15, 18.8))
    painter.end()
    return QIcon(pix)


class Text(QLabel):
    """Beschriftung, die sich in der eingestellten Sprache anzeigt."""

    def __init__(self, text=""):
        super().__init__(tr(text))

    def setText(self, text):
        super().setText(tr(text))


class Shortened(QLabel):
    """Einzeilige Beschriftung, die sich bei Platzmangel mit … kürzt; der volle Text steht im Hinweis."""

    def __init__(self):
        super().__init__()
        self.full = ""
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, text):
        self.full = text
        self.setToolTip(text)
        self._fit()

    def _fit(self):
        super().setText(self.fontMetrics().elidedText(self.full, Qt.ElideRight, max(0, self.width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class Worker(QThread):
    log = Signal(str)
    progress = Signal(float)
    done = Signal(object, str)  # Ergebnis, Fehlermeldung

    def __init__(self, job):
        super().__init__()
        self.job = job
        self.stop = threading.Event()

    def run(self):
        try:
            self.done.emit(self.job(self), "")
        except Cancelled as e:
            self.log.emit(str(e))
            self.done.emit(None, "")
        except Exception as e:
            self.done.emit(None, str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}")


class View(QGraphicsView):
    """Vorschau mit Zoom (Mausrad), Verschieben und Maskenwerkzeugen."""

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setAcceptDrops(False)
        self.item = None
        self.overlay = None
        self.ring = None
        self.shown = None
        self.fitted = True
        self.painting = None
        self.viewport().setMouseTracking(True)

    def clear(self):
        self.scene().clear()
        self.item = self.overlay = self.ring = self.shown = None

    def show_image(self, rgb, line=()):
        size = self.item.pixmap().size() if self.item else None
        pix = to_pixmap(rgb)
        self.clear()
        self.shown = rgb
        self.item = self.scene().addPixmap(pix)
        self.overlay = self.scene().addPixmap(QPixmap())
        self.scene().setSceneRect(self.item.boundingRect())
        if len(line):
            path = QPainterPath(QPointF(*line[0]))
            for p in line[1:]:
                path.lineTo(QPointF(*p))
            pen = QPen(QColor("#ffd166"), 2)
            pen.setCosmetic(True)
            self.scene().addPath(path, pen)
            r = max(3, pix.width() / 250)
            for x, y in line:
                self.scene().addEllipse(x - r, y - r, 2 * r, 2 * r, pen, QBrush(QColor("#ffd166")))
        if size != pix.size():
            self.fit()

    def show_mask(self, mask):
        """Legt den Boden (alles außer Himmel) rot über das Bild; nur diese Ebene wird erneuert."""
        if self.overlay is None:
            return
        if mask is None:
            self.overlay.setPixmap(QPixmap())
            return
        h, w = mask.shape
        rgba = np.empty((h, w, 4), np.uint8)
        rgba[:, :, :3] = (235, 60, 70)
        rgba[:, :, 3] = cv2.convertScaleAbs(1 - mask, alpha=125)
        self.overlay.setPixmap(QPixmap.fromImage(
            QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)))

    def show_ring(self, pos):
        """Kreis in Pinselgröße unter dem Mauszeiger."""
        if self.ring is not None:
            self.scene().removeItem(self.ring)
            self.ring = None
        if pos is None or self.item is None or self.app.tool not in ("sky", "ground"):
            return
        r = self.app.brush_radius()
        pen = QPen(QColor("#ffffff"), 1.5)
        pen.setCosmetic(True)
        self.ring = self.scene().addEllipse(pos.x() - r, pos.y() - r, 2 * r, 2 * r, pen)

    def leaveEvent(self, event):
        self.show_ring(None)
        super().leaveEvent(event)

    def fit(self):
        if self.item:
            self.resetTransform()
            self.fitInView(self.item, Qt.KeepAspectRatio)
            self.fitted = True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit()

    def wheelEvent(self, event):
        f = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self.fitted = False
        self.show_ring(self.mapToScene(position(event)))

    def mousePressEvent(self, event):
        if self.item and self.app.tool in ("sky", "ground", "line"):
            p = self.mapToScene(position(event))
            self.painting = p
            self.app.apply_tool(p, p, event.button() == Qt.RightButton)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.painting is not None and self.app.tool != "line":
            p = self.mapToScene(position(event))
            self.app.apply_tool(self.painting, p, bool(event.buttons() & Qt.RightButton))
            self.painting = p
        else:
            super().mouseMoveEvent(event)
        self.show_ring(self.mapToScene(position(event)))

    def mouseReleaseEvent(self, event):
        self.painting = None
        super().mouseReleaseEvent(event)


class Window(QMainWindow):
    def __init__(self, gpus=None, found_updates=None):
        super().__init__()
        self.setWindowTitle("Alignator")
        self.setWindowIcon(QIcon(ICON))
        free = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1280, free.width() - 20), min(800, free.height() - 50))
        self.setAcceptDrops(True)
        self.files = {"lights": [], "darks": [], "flats": []}
        self.base = ""
        self.sky_mode = "auto"
        self.paint = None
        self.points = []
        self.linear = None      # Vorschau der Aufnahme (linear)
        self.result = None      # Vorschau des Ergebnisses
        self.shown_base = None
        self.shown_result = None
        self.tool = "move"
        self.line_shown = False
        self.worker = None
        self.fields = {}        # Name -> (lesen, setzen)
        self.config = config.load()
        self.qt_language()
        self.gpus = gpus        # None: Suche läuft noch
        self.gpu_note = ""      # warum keine Karte nutzbar ist
        self.jobs = []
        self.full_result = None  # fertiges Bild in voller Auflösung
        self.saved = True
        self.info = {}          # Aufnahmedaten zum fertigen Bild
        self.judged = None      # (Vorschau, Urteile der KIs dazu)
        self.corrected = False  # Maske der KI wurde mit dem Pinsel geändert und noch nicht gelernt
        self.handed = {}        # Endung -> Datei, in der das fertige Bild schon liegt
        self.found_updates = found_updates
        self.start_again = False
        self._build()
        self.set_preset("freeze")
        i18n.apply(self)
        if gpus is not None:  # nach dem Umschalten der Sprache ist schon alles bekannt
            self.hardware_found(gpus, "")
            return
        self.background(lambda progress, stopped: dialogs.find_gpus(), self.hardware_found)
        repo = self.config["update_repo"] or updates.default_repo()
        if repo and self.config["update_check"]:
            self.background(lambda progress, stopped: updates.check(repo), self.updates_found)

    # ---------- Hardware und Updates ----------
    def background(self, job, finished):
        j = dialogs.Job(job, self)
        j.done.connect(finished)
        j.finished.connect(lambda: self.jobs.remove(j))
        self.jobs.append(j)
        j.start()

    def hardware_found(self, found, error):
        if isinstance(found, dict):
            self.gpus, self.gpu_note = found["gpus"], found.get("note", "")
        else:
            self.gpus = found if isinstance(found, list) else []
        if not self.gpus:
            self.gpu_action.blockSignals(True)  # nur anzeigen, die Einstellung bleibt
            self.gpu_action.setChecked(False)
            self.gpu_action.blockSignals(False)
            self.gpu_action.setEnabled(False)
            self.gpu_action.setText(tr("Grafikkarte (GPU): keine nutzbare gefunden"))
            if self.gpu_note:
                self.logbox.appendPlainText(tr("Grafikkarte: " + self.gpu_note))
            return
        name = self.config["gpu_name"] if self.config["gpu_name"] in self.gpus else self.gpus[0]
        if self.config["gpu_setup"] != name:  # neue Karte oder erster Start: einmal messen und einschalten
            self.background(lambda progress, stopped: dialogs.ask_self("--gpu-test", name),
                            lambda answer, error: self.gpu_measured(name, answer))

    def gpu_measured(self, name, answer):
        ok = bool(answer and answer.get("ok"))
        use = dialogs.gpu_speed(answer) if ok else {}
        on = any(use.values())
        self.config.update(gpu=on, gpu_name=name, gpu_use=use, gpu_setup=name)
        config.save(self.config)
        self.gpu_action.blockSignals(True)
        self.gpu_action.setChecked(on)
        self.gpu_action.blockSignals(False)
        text = f"Grafikkarte {name}: " + ("eingeschaltet, sie arbeitet beim Stapeln mit." if on else
                                          "funktioniert, würde diesen Rechner aber nur aufhalten." if ok else
                                          "Test fehlgeschlagen, der Prozessor rechnet allein. "
                                          + str((answer or {}).get("error", "")))
        self.logbox.appendPlainText(tr(text))
        if not self.files["lights"]:
            self.status.setText(text)

    def toggle_gpu(self, on):
        self.config["gpu"] = on
        if self.gpus is not None:
            config.save(self.config)
        if on and self.gpus and (not any(self.config["gpu_use"].values())
                                 or self.config["gpu_setup"] != (self.config["gpu_name"] or self.gpus[0])):
            self.show_performance(test=True)

    def show_performance(self, *_, test=False):
        if self.gpus is None:
            self.status.setText("Die Hardware wird noch erkannt, bitte gleich noch einmal versuchen.")
            return
        d = dialogs.Performance(self, self.config, self.gpus, test, self.gpu_note)
        if d.exec():
            self.config.update(d.result_values())
            config.save(self.config)
        self.gpu_action.blockSignals(True)
        self.gpu_action.setChecked(self.config["gpu"])
        self.gpu_action.blockSignals(False)

    def updates_found(self, found, error):
        if not found or not (found["program"] or found["model"]):
            return
        self.found_updates = found
        program = found["program"]
        what = "Programmversion " + program["version"] if program else "neues KI-Modell"
        self.status.setText(f"Update verfügbar: {what}. Menü ⋯, „Nach Updates suchen …“.")
        if not program or not self.config["update_auto"]:
            return
        if updates.silent():
            def installed(message, error):
                if not error:
                    self.found_updates = None
                    self.status.setText(f"Alignator {program['version']} ist eingespielt und startet beim nächsten Mal.")
                self.logbox.appendPlainText(tr(error or message))

            self.background(lambda progress, stopped: updates.install_program(program, progress, stopped), installed)
        elif not self.files["lights"] and QApplication.activeModalWidget() is None:
            self.show_updates()  # deb und rpm brauchen das Passwort, also fragen

    def show_updates(self):
        d = dialogs.Updates(self, self.config, self.found_updates)
        d.exec()
        self.found_updates = d.found if d.found and (d.found["program"] or d.found["model"]) else None
        if d.again:
            self.start_again = True
            self.close()

    # ---------- Aufbau ----------
    def _button(self, text, slot, tip="", checkable=False, name=""):
        b = QPushButton(text)
        b.setCheckable(checkable)
        b.setToolTip(tip)
        b.setCursor(Qt.PointingHandCursor)
        if name:
            b.setObjectName(name)
        b.clicked.connect(slot)
        return b

    @staticmethod
    def _widest(button, texts):
        """Breite für die längste Beschriftung, damit der Knopf beim Wechsel nicht springt."""
        now, widths = button.text(), []
        button.ensurePolished()
        for text in texts:
            button.setText(tr(text))
            widths.append(button.sizeHint().width())
        button.setText(now)
        return max(widths)

    def _label(self, text, name):
        label = Text(text)
        label.setObjectName(name)
        label.setWordWrap(True)
        return label

    def _build(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        side = QWidget()
        side.setObjectName("side")
        side.setFixedWidth(346)
        column = QVBoxLayout(side)
        column.setContentsMargins(0, 0, 0, 14)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("sidebody")
        v = QVBoxLayout(body)
        v.setContentsMargins(16, 14, 16, 8)
        scroll.setWidget(body)
        column.addWidget(scroll)

        head = spaced(QHBoxLayout())
        logo = QLabel()
        ratio = self.devicePixelRatioF()
        pix = QPixmap(ICON).scaled(int(28 * ratio), int(28 * ratio), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        pix.setDevicePixelRatio(ratio)
        logo.setPixmap(pix)
        head.addWidget(logo)
        head.addWidget(self._label("Alignator", "title"))
        head.addStretch()
        version = self._button("Version", lambda: dialogs.show_version(self, ICON))
        head.addWidget(version)
        menu_button = QToolButton()
        menu_button.setText("⋯")
        menu = QMenu(self)
        menu.addAction("Projekt öffnen …", self.open_project)
        menu.addAction("Projekt speichern …", self.save_project)
        self.save_action = menu.addAction("Ergebnis speichern …", self.save_result)
        self.save_action.setEnabled(False)
        menu.addAction("Exif-Daten …", self.show_exif)
        menu.addSeparator()
        self.hand_action = menu.addAction("An RAW-Konverter übergeben", lambda: self.hand_over())
        self.hand_action.setEnabled(False)
        menu.addAction("RAW-Konverter einrichten …", self.choose_converter)
        menu.addSeparator()
        menu.addAction("Anleitung: Maske malen", lambda: dialogs.show_howto(self))
        menu.addAction("Horizont als Linie setzen", lambda: self.set_tool("line"))
        menu.addAction("Maske zurücksetzen", self.reset_mask)
        menu.addSeparator()
        self.team_action = menu.addAction("KI-Maske: höchste Genauigkeit (mehrere KIs)")
        self.team_action.setCheckable(True)
        self.team_action.setChecked(self.config["ai_team"] and ai.team_available())
        self.team_action.setEnabled(ai.team_available())
        self.team_action.toggled.connect(self.switch_team)
        self.learn_action = menu.addAction("KI lernt aus meinen Maskenkorrekturen")
        self.learn_action.setCheckable(True)
        self.learn_action.setChecked(self.config["ai_learn"])
        self.learn_action.setEnabled(ai.team_available())
        self.learn_action.toggled.connect(lambda on: self.keep("ai_learn", on))
        menu.addAction("Gelerntes vergessen …", self.forget_learned)
        menu.addSeparator()
        self.gpu_action = menu.addAction("Grafikkarte (GPU) benutzen")
        self.gpu_action.setCheckable(True)
        self.gpu_action.setChecked(self.config["gpu"])
        self.gpu_action.toggled.connect(self.toggle_gpu)
        menu.addAction("Leistung und Hardware …", self.show_performance)
        self.lens_action = menu.addAction("Objektivkorrektur (Lensfun, nur RAW)")
        self.lens_action.setCheckable(True)
        menu.addSeparator()
        menu.addAction("Nach Updates suchen …", self.show_updates)
        menu.addAction("Unterstützte Kameras …", lambda: dialogs.show_cameras(self))
        menu.addAction("Alignator deinstallieren …", self.uninstall)
        menu.addSeparator()
        self.author_action = menu.addAction(f"{tr(f'Ein Projekt von {AUTHOR}')}  ·  {COPYRIGHT[:6]}")
        self.author_action.setEnabled(False)  # nur ein dezenter Hinweis, kein Befehl
        menu_button.setMenu(menu)
        menu_button.setPopupMode(QToolButton.InstantPopup)
        version.ensurePolished()
        menu_button.setFixedHeight(version.sizeHint().height())  # Qt 5 macht ihn sonst doppelt so hoch
        head.addWidget(menu_button)
        v.addLayout(head)
        self.ai_button = self._button("", self.install_ai, "Lädt alle KI-Modelle für bessere Himmelserkennung "
                                                           "(176 MB) und hält sie aktuell")
        self.show_ai_state()
        v.addWidget(self.ai_button)

        v.addWidget(self._label("1 · AUFNAHMEN", "step"))
        v.addWidget(self._button("＋  Sternenbilder hinzufügen", lambda: self.pick("lights"),
                                 "Oder Dateien ins Fenster ziehen"))
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.ExtendedSelection)
        self.list.setMinimumHeight(110)
        self.list.setMaximumHeight(160)
        self.list.itemDoubleClicked.connect(lambda i: self.set_base(self.list.row(i)))
        self.list.setToolTip("Doppelklick: als Basisbild (★) verwenden")
        v.addWidget(self.list)
        row = spaced(QHBoxLayout())
        row.addWidget(self._button("Entfernen", self.remove))
        self.dark_button = self._button("Darks", lambda: self.pick("darks"), "Dunkelbilder")
        self.flat_button = self._button("Flats", lambda: self.pick("flats"),
                                        "Vignettierungsbilder")
        row.addWidget(self.dark_button)
        row.addWidget(self.flat_button)
        v.addLayout(row)

        v.addWidget(self._label("2 · ART DER AUFNAHME", "step"))
        self.presets = {}
        group = QButtonGroup(self)
        for key, text, tip in PRESETS:
            if not QT6:  # ältere Systeme haben oft keine Schrift mit diesen Symbolen
                text = text.split(None, 1)[1]
            b = self._button(text, lambda _=False, k=key: self.set_preset(k), tip, True, "preset")
            group.addButton(b)
            self.presets[key] = b
            v.addWidget(b)
        self.preset_hint = self._label("", "hint")
        v.addWidget(self.preset_hint)

        v.addWidget(self._label("3 · BILDLOOK", "step"))
        form = QFormLayout()
        v.addLayout(form)
        self._combo(form, "light_pollution", "Lichtverschmutzung", LP)
        self._slider(form, "lp_strength", "Stärke", 0)
        self._slider(form, "milky_way", "Milchstraße hervorheben", 0)
        self._slider(form, "star_enhance", "Sterne betonen", 0.0)
        self._slider(form, "ai_denoise", "KI-Entrauschen", 0.0)
        self._check(v, "auto_brightness", "Automatisch aufhellen", False)

        v.addWidget(self._label("4 · SPEICHERN", "step"))
        row = spaced(QHBoxLayout())
        self.auto_save = QCheckBox("Automatisch als")
        self.auto_save.setToolTip("Legt das fertige Bild nach dem Stapeln neben den Aufnahmen ab")
        self.auto_save.setChecked(self.config["auto_save"])
        self.format = QComboBox()
        for key in ("tif", "tiff", "fits", "jpg", "png", "dng"):
            self.format.addItem("." + key, key)
        self.format.setCurrentIndex(max(0, self.format.findData(self.config["save_format"])))
        self.save_button = self._button("Speichern …", self.save_result, "Fertiges Bild speichern")
        self.save_button.setEnabled(False)
        row.addWidget(self.auto_save)
        row.addWidget(self.format, 1)
        row.addWidget(self.save_button)
        v.addLayout(row)

        self.more = self._button("Erweiterte Einstellungen  ▸", self.toggle_more, checkable=True)
        v.addWidget(self.more)
        self.advanced = QWidget()
        a = QVBoxLayout(self.advanced)
        a.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        a.addLayout(form)
        self._combo(form, "mode", "Modus", MODES)
        self._combo(form, "method", "Verfahren", METHODS)
        self._combo(form, "distortion", "Verzeichnung", DIST, "complex")
        self._combo(form, "color_space", "Farbraum", SPACE)
        self.lens_box = QComboBox()
        self.lens_box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.lens_box.setMinimumContentsLength(8)
        self.lens_box.addItem("Aus den Bilddaten", "")
        form.addRow("Objektiv", self.lens_box)
        self._number(form, "kappa", "Sigma-Grenze", 2.5, 1.5, 4.0, 0.1)
        self._number(form, "min_quality", "Schlechte verwerfen", 0.0, 0.0, 0.9, 0.05)
        self._number(form, "gradient", "Übergang am Horizont", 0.02, 0.0, 0.2, 0.01)
        self._number(form, "trail_fade", "Kometen-Effekt", 0.0, 0.0, 1.0, 0.1)
        self._number(form, "timelapse", "Zeitraffer: Bilder/Frame", 0, 0, 500, 1)
        self._number(form, "timelapse_step", "Zeitraffer: Schritt", 1, 1, 100, 1)
        self._number(form, "fps", "Video: Bilder/s", 25, 1, 60, 1)
        for name, text, default in (
                ("use_ai", "KI für Himmelserkennung", True),
                ("local_norm", "Helligkeitsverläufe angleichen", True),
                ("weighting", "Nach Qualität gewichten", True),
                ("hot_pixels", "Hotpixel entfernen", True),
                ("unify_exposure", "Belichtung angleichen", False),
                ("homogenize_flats", "Vignettierung homogenisieren", False),
                ("hdr", "HDR-Streckung", False),
                ("neutralize", "Hintergrund farbneutral", False),
                ("denoise", "Farbrauschen mindern", False),
                ("merge_pixels", "Pixel zusammenfassen 2×2", False),
                ("upscale2", "Doppelte Auflösung (langsam)", False),
                ("trail_fill", "Lücken in Startrails füllen", True),
                ("video", "Zeitraffer als MP4", False)):
            self._check(a, name, text, default)
        a.addWidget(self._button("Darks und Flats leeren", self.clear_calibration))
        self.lens_check = QCheckBox("Objektivkorrektur (Lensfun, nur RAW)")
        a.insertWidget(1, self.lens_check)
        self.lens_check.toggled.connect(self.lens_action.setChecked)
        self.lens_action.toggled.connect(self.lens_check.setChecked)
        self.lens_check.toggled.connect(self.fill_lenses)
        self.fields["lens_correction"] = (self.lens_check.isChecked, self.lens_check.setChecked)
        self.fields["lens_name"] = (lambda: self.lens_box.currentData() or "", self.choose_lens)
        for w in (self.lens_check, self.lens_action, self.lens_box):
            w.setEnabled(lens.available())
        self.advanced.hide()
        v.addWidget(self.advanced)
        v.addStretch()

        bottom = QVBoxLayout()
        bottom.setContentsMargins(16, 6, 16, 0)
        bottom.setSpacing(10)
        self.start_button = self._button("Stapeln", self.start, name="primary")
        self.cancel_button = self._button("Abbrechen", self.cancel)
        self.cancel_button.hide()
        bottom.addWidget(self.start_button)
        bottom.addWidget(self.cancel_button)
        self.hand_button = self._button("An RAW-Konverter übergeben", lambda: self.hand_over(),
                                        "Öffnet das fertige Bild direkt in deinem RAW-Konverter")
        self.hand_button.setEnabled(False)
        bottom.addWidget(self.hand_button)
        column.addLayout(bottom)
        layout.addWidget(side)

        right = QVBoxLayout()
        right.setContentsMargins(12, 12, 12, 12)
        right.setSpacing(8)
        bar = spaced(QHBoxLayout(), 8)
        bar.addWidget(self._button("✦ KI-Maske", self.ai_mask, "Himmel automatisch erkennen"))
        self.tools = {}
        group = QButtonGroup(self)
        for key, text, tip in (("move", "Ansicht", "Verschieben; Mausrad zoomt"),
                               ("ground", "Maske hinzufügen",
                                "Boden und alles, was nicht Himmel ist, rot übermalen; rechte Taste löscht"),
                               ("sky", "Maske löschen",
                                "Rot wieder entfernen, wo Himmel ist")):
            b = self._button(text, lambda _=False, k=key: self.set_tool(k), tip, True)
            group.addButton(b)
            self.tool_group = group
            self.tools[key] = b
            bar.addWidget(b)
        bar.addWidget(QLabel("Pinselgröße"))
        self.brush = QSlider(Qt.Horizontal)
        self.brush.setRange(5, 120)
        self.brush.setValue(35)
        self.brush.setMinimumWidth(40)
        self.brush.setMaximumWidth(120)
        bar.addWidget(self.brush)
        self.brush_label = self._label("35", "hint")
        self.brush_label.setFixedWidth(24)
        self.brush.valueChanged.connect(lambda v: self.brush_label.setText(str(v)))
        bar.addWidget(self.brush_label)
        bar.addWidget(self._button("Anleitung", lambda: dialogs.show_howto(self), "So wird die Maske gemalt"))
        bar.addStretch(1)
        self.compare = self._button("Vergleich Vorher", self.redraw, "Zwischen Basisbild und gestapeltem Bild umschalten", True)
        self.compare.toggled.connect(lambda on: self.compare.setText(tr("Vergleich Nachher" if on else "Vergleich Vorher")))
        self.compare.setEnabled(False)
        bar.addWidget(self.compare)
        bar.addWidget(self._button("Einpassen", lambda: self.view.fit()))
        right.addLayout(bar)
        self.view = View(self)
        right.addWidget(self.view, 1)
        self.summary = QWidget()  # erscheint nach dem Stapeln
        self.summary.setObjectName("summary")
        self.summary.setAttribute(Qt.WA_StyledBackground, True)
        row = spaced(QHBoxLayout(self.summary), 24)
        row.setContentsMargins(14, 8, 8, 8)
        texts = spaced(QVBoxLayout(), 3)
        row.addLayout(texts, 1)
        line = spaced(QHBoxLayout(), 24)
        texts.addLayout(line)
        self.summary_count, self.summary_time = Text(), Text()
        for label in (self.summary_count, self.summary_time):
            label.setObjectName("figure")
            line.addWidget(label)
        self.summary_gear = Shortened()  # Kamera, Objektiv und Blende, soweit bekannt
        self.summary_gear.setObjectName("hint")
        line.addStretch(1)
        texts.addWidget(self.summary_gear)
        row.addWidget(self._button("Bilder anzeigen", lambda: dialogs.show_stacked(self, self.info),
                                    "Zeigt, welche Aufnahmen im fertigen Bild stecken"))
        self.summary.hide()
        right.addWidget(self.summary)
        self.status = self._label("Sternenbilder hinzufügen oder ins Fenster ziehen.", "hint")
        status = spaced(QHBoxLayout())
        status.addWidget(self.status, 1)
        self.theme_button = self._button("☾", self.switch_brightness,
                                         "Zwischen hellem und dunklem Design wechseln")
        self.colour_button = QPushButton("Farben")
        self.colour_button.setToolTip("Farbthema wählen")
        self.colour_menu = QMenu(self.colour_button)
        self.colour_button.setMenu(self.colour_menu)
        self.fill_colours()
        self.language_button = self._button("Deutsch" if i18n.language == "en" else "English",
                                            self.switch_language)
        self.language_button.setToolTip("Auf Deutsch umschalten" if i18n.language == "en" else
                                        "Switch to English")
        for w in (self.theme_button, self.colour_button, self.language_button):
            status.addWidget(w)
        self.coffee_button = self._button("", lambda: dialogs.show_donate(self), "Buy me a Coffee")
        self.coffee_button.setAccessibleName("Buy me a Coffee")
        self.coffee_button.setIconSize(QSize(20, 20))
        self.coffee_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Ignored)  # so hoch wie die Nachbarn
        status.addWidget(self.coffee_button)
        status.addWidget(self._button("Protokoll", lambda: self.logbox.setVisible(
            not self.logbox.isVisible())))
        right.addLayout(status)
        right.addSpacing(6)  # der Fortschrittsbalken steht deutlich unter den Knöpfen
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        right.addWidget(self.progress)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setFixedHeight(130)
        self.logbox.hide()
        right.addWidget(self.logbox)
        layout.addLayout(right, 1)
        self.apply_theme()
        self.compare.setMinimumWidth(self._widest(self.compare, ("Vergleich Vorher", "Vergleich Nachher")))
        self.tools["move"].setChecked(True)
        self.view.setDragMode(QGraphicsView.ScrollHandDrag)

    # ---------- Design und Sprache ----------
    def fill_colours(self):
        self.colour_menu.clear()
        for dark, title in ((True, "Dunkel"), (False, "Hell")):
            self.colour_menu.addAction(tr(title)).setEnabled(False)
            for key, t in themes.THEMES.items():
                if t.dark != dark:
                    continue
                pix = QPixmap(28, 16)
                pix.fill(QColor(t.back))
                painter = QPainter(pix)
                painter.fillRect(9, 0, 10, 16, QColor(t.button))
                painter.fillRect(19, 0, 9, 16, QColor(t.accent))
                painter.end()
                action = self.colour_menu.addAction(QIcon(pix), tr(t.name),
                                                    lambda *_, k=key: self.choose_theme(k))
                if key == self.config["theme"]:
                    font = action.font()
                    font.setBold(True)
                    action.setFont(font)
            if dark:
                self.colour_menu.addSeparator()

    def choose_theme(self, key):
        self.config["theme"] = key
        self.config["theme_dark" if themes.get(key).dark else "theme_light"] = key
        config.save(self.config)
        self.apply_theme()
        self.fill_colours()

    def switch_brightness(self):
        dark = themes.get(self.config["theme"]).dark
        self.choose_theme(self.config["theme_light" if dark else "theme_dark"])

    def apply_theme(self):
        QApplication.instance().setPalette(themes.palette(self.config["theme"]))
        QApplication.instance().setStyleSheet(themes.stylesheet(self.config["theme"]))
        self.theme_button.setText("☀" if themes.get(self.config["theme"]).dark else "☾")
        self.coffee_button.setIcon(coffee_cup(themes.get(self.config["theme"]).text))

    @staticmethod
    def qt_language():
        """Auch die Fenster von Qt selbst (Dateiauswahl) in der eingestellten Sprache zeigen."""
        app = QApplication.instance()
        old = getattr(app, "translator", None)
        if old is not None:
            app.removeTranslator(old)
        app.translator = None
        if i18n.language == "de":
            t = QTranslator(app)
            if t.load(os.path.join(os.path.dirname(ICON), "qtbase_de.qm" if QT6 else "qtbase5_de.qm")):
                app.installTranslator(t)
                app.translator = t

    def switch_language(self):
        """Baut das Fenster in der anderen Sprache neu auf und übernimmt alles Eingestellte."""
        if self.worker and self.worker.isRunning():
            self.status.setText("Bitte warten, bis das Stapeln fertig ist.")
            return
        self.config["language"] = "de" if i18n.language == "en" else "en"
        config.save(self.config)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        for j in list(self.jobs):
            j.wait()
        QApplication.processEvents()
        i18n.set_language(self.config["language"])
        new = Window(self.gpus or [], self.found_updates)
        new.gpu_note = self.gpu_note
        new.adopt(self)
        new.setGeometry(self.geometry())
        new.showMaximized() if self.isMaximized() else new.show()
        QApplication.instance().window = new
        QApplication.restoreOverrideCursor()
        self.saved = True
        self.close()
        self.deleteLater()

    def adopt(self, old):
        s = old.settings()
        if s.mode in self.presets:
            self.set_preset(s.mode)
        for name, (_, put) in self.fields.items():
            if name != "lens_correction":
                put(getattr(s, name))
        self.files, self.base, self.points = old.files, old.base, old.points
        self.sky_mode, self.paint, self.linear = old.sky_mode, old.paint, old.linear
        self.shown_base, self.result, self.shown_result = old.shown_base, old.result, old.shown_result
        self.full_result, self.saved = old.full_result, old.saved
        self.fields["lens_correction"][1](s.lens_correction)
        self.info, self.handed = old.info, old.handed
        self.judged, self.corrected = old.judged, old.corrected
        self.result_ready(self.full_result is not None)
        self.compare.setEnabled(self.result is not None)
        self.auto_save.setChecked(old.auto_save.isChecked())
        self.format.setCurrentIndex(old.format.currentIndex())
        self.logbox.setPlainText(old.logbox.toPlainText())
        self.refresh()
        self.redraw()

    def _combo(self, form, name, text, choices, default=None):
        box = QComboBox()
        box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(8)
        for key, label in choices.items():
            box.addItem(label, key)
        default = default or getattr(Settings(), name)
        box.setCurrentIndex(box.findData(default))
        form.addRow(text, box)
        self.fields[name] = (box.currentData, lambda v, b=box: b.setCurrentIndex(b.findData(v)))

    def _slider(self, form, name, text, default):
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 100)
        s.setValue(int(default * 100))
        form.addRow(text, s)
        self.fields[name] = (lambda: s.value() / 100, lambda v: s.setValue(int(round(v * 100))))

    def _number(self, form, name, text, default, low, high, step):
        box = QDoubleSpinBox() if isinstance(default, float) else QSpinBox()
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setValue(default)
        form.addRow(text, box)
        self.fields[name] = (box.value, box.setValue)

    def _check(self, layout, name, text, default):
        box = QCheckBox(text)
        box.setChecked(default)
        layout.addWidget(box)
        self.fields[name] = (box.isChecked, box.setChecked)

    def choose_lens(self, name):
        if name and self.lens_box.findData(name) < 0:
            self.lens_box.addItem(name, name)
        self.lens_box.setCurrentIndex(max(0, self.lens_box.findData(name)))

    def fill_lenses(self):
        """Zur Kamera passende Objektive aus der Lensfun-Datenbank anbieten."""
        path = self.current_base()
        if not self.lens_check.isChecked() or not path or not lens.available():
            return
        if not io.is_raw(path):
            self.status.setText("Die Objektivkorrektur wirkt nur bei RAW-Dateien.")
            return
        info, before = io.shot_info(path), self.lens_box.currentData()
        try:
            _, found = lens.find_lens(info)
            names = [x.model for x in lens.candidates(info)]
        except Exception as e:
            self.on_log(f"Lensfun: {e}")
            return
        self.lens_box.clear()
        self.lens_box.addItem(tr("Aus den Bilddaten" + (f": {found.model}" if found else "")), "")
        for name in names:
            self.lens_box.addItem(name, name)
        self.choose_lens(before if before in names else "")
        self.status.setText(f"Objektiv erkannt: {found.model}" if found else
                            "Objektiv nicht erkannt. Bitte unter „Erweiterte Einstellungen“ auswählen.")

    def toggle_more(self):
        self.advanced.setVisible(self.more.isChecked())
        self.more.setText(tr("Erweiterte Einstellungen  " + ("▾" if self.more.isChecked() else "▸")))

    def set_preset(self, key):
        self.presets[key].setChecked(True)
        self.fields["mode"][1](key)
        self.preset_hint.setText(next(tip for k, _, tip in PRESETS if k == key))
        self.sky_mode = "auto" if key == "freeze" else "full"
        self.redraw()

    # ---------- Dateien ----------
    def pick(self, key):
        pattern = " ".join(f"*{e} *{e.upper()}" for e in sorted(io.ALL_EXT))
        paths, _ = QFileDialog.getOpenFileNames(self, tr("Bilder wählen"), "",
                                                tr(f"Bilder ({pattern});;Alle Dateien (*)"))
        self.add(key, paths)

    def add(self, key, paths):
        paths = [os.path.abspath(p) for p in paths if io.ext(p) in io.ALL_EXT]
        if not paths:
            return
        first = not self.files["lights"]
        self.files[key] = sorted(set(self.files[key]) | set(paths))
        self.refresh()
        if key == "lights" and first:
            self.load_base()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = []
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if os.path.isdir(p):
                paths += [os.path.join(p, f) for f in os.listdir(p)]
            elif p:
                paths.append(p)
        self.add("lights", paths)

    def current_base(self):
        lights = self.files["lights"]
        if self.base in lights:
            return self.base
        return lights[len(lights) // 2] if lights else ""

    def refresh(self):
        self.list.clear()
        base = self.current_base()
        for p in self.files["lights"]:
            item = QListWidgetItem(("★  " if p == base else "     ") + os.path.basename(p))
            item.setToolTip(p)
            self.list.addItem(item)
        for key, button, text in (("darks", self.dark_button, "Darks"),
                                  ("flats", self.flat_button, "Flats")):
            n = len(self.files[key])
            button.setText(f"{text} ({n})" if n else text)
        n = len(self.files["lights"])
        self.status.setText(f"{n} Sternenbilder geladen." if n else
                            "Sternenbilder hinzufügen oder ins Fenster ziehen.")

    def remove(self):
        rows = {self.list.row(i) for i in self.list.selectedItems()}
        self.files["lights"] = [p for i, p in enumerate(self.files["lights"]) if i not in rows]
        self.refresh()
        self.load_base()

    def clear_calibration(self):
        self.files["darks"], self.files["flats"] = [], []
        self.refresh()

    def set_base(self, row):
        self.base = self.files["lights"][row]
        self.refresh()
        self.load_base()

    # ---------- Vorschau und Maske ----------
    @staticmethod
    def read_preview(path):
        img = io.read_image(path, half=True)
        s = min(1.0, 1600 / max(img.shape[:2]))
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

    @staticmethod
    def display(linear):
        shown = post.auto_brightness(linear, target=0.08, max_gain=30)
        return (io.linear_to_srgb(shown) * 255).astype(np.uint8)

    def load_base(self):
        self.result = self.shown_result = None
        self.compare.setChecked(False)
        self.compare.setEnabled(False)
        path = self.current_base()
        if not path:
            self.linear = self.shown_base = None
            self.view.clear()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.linear = self.read_preview(path)
        except Exception as e:
            self.linear = self.shown_base = None
            self.error(str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.shown_base = self.display(self.linear)
        if self.paint is None or self.paint.shape != self.linear.shape[:2]:
            self.paint = np.ones(self.linear.shape[:2], np.float32)
            self.corrected = False
            if self.sky_mode == "mask":
                self.sky_mode = "auto"
        self.redraw()
        self.fill_lenses()

    def redraw(self):
        if not hasattr(self, "view") or self.shown_base is None:
            return
        if self.result is not None and not self.compare.isChecked():
            if self.view.shown is not self.shown_result:
                self.view.show_image(self.shown_result)
            self.view.show_mask(None)
            return
        img = self.shown_base
        h, w = img.shape[:2]
        mask, line = None, []
        if self.result is None:
            if self.sky_mode == "mask":
                mask = self.paint
            elif self.sky_mode == "boundary":
                line = [(x * w, y * h) for x, y in sorted(self.points)]
                if len(self.points) >= 2:
                    mask = sky.boundary_mask(self.points, (w, h), self.fields["gradient"][0]())
        if self.view.shown is not img or line or self.line_shown:
            self.view.show_image(img, line)
        self.line_shown = bool(line)
        self.view.show_mask(mask)

    def reset_mask(self):
        self.points = []
        self.corrected = False
        if self.paint is not None:
            self.paint[:] = 1
        self.sky_mode = "auto" if self.fields["mode"][0]() == "freeze" else "full"
        self.back_to_base()
        self.set_tool("move")
        self.redraw()

    def brush_radius(self):
        return max(2, int(self.brush.value() / max(self.view.transform().m11(), 0.05)))

    def back_to_base(self):
        if self.result is not None:
            self.result = None
            self.compare.setChecked(False)
            self.compare.setEnabled(False)

    def set_tool(self, key):
        self.tool = key
        if key in self.tools:
            self.tools[key].setChecked(True)
        else:  # Horizontlinie: kein Knopf in der Leiste
            self.status.setText("Horizont anklicken: links setzt Punkte, rechts löscht sie.")
            self.tool_group.setExclusive(False)
            for b in self.tools.values():
                b.setChecked(False)
            self.tool_group.setExclusive(True)
        self.view.show_ring(None)
        self.view.setDragMode(QGraphicsView.ScrollHandDrag if key == "move"
                              else QGraphicsView.NoDrag)
        if key != "move":
            self.back_to_base()
            self.redraw()

    def keep(self, name, value):
        self.config[name] = value
        config.save(self.config)

    def switch_team(self, on):
        self.keep("ai_team", on)
        self.status.setText("Mehrere KIs bestimmen die Maske, das dauert etwas länger." if on else
                            "Eine KI bestimmt die Maske: schneller, aber gröber.")

    def forget_learned(self):
        n = learning.count()
        if not n:
            self.status.setText("Die KI hat noch nichts aus deinen Masken gelernt.")
        elif QMessageBox.question(self, "Alignator", tr(f"Die KI hat aus {n} deiner Masken gelernt. "
                                                        "Alles vergessen?")) == QMessageBox.Yes:
            learning.forget()
            self.status.setText("Vergessen. Es gilt wieder die ursprüngliche KI.")

    def compute_mask(self):
        if self.team_action.isChecked() and self.fields["use_ai"][0]():
            if self.judged is None or self.judged[0] is not self.linear:
                self.judged = (self.linear, {})
            return sky.fine_mask(self.linear, None, self.judged[1])
        stars = align.detect_stars(self.linear)
        return sky.auto_mask(self.linear, stars, self.fields["use_ai"][0]())

    def ai_mask(self):
        if self.linear is None:
            return
        self.back_to_base()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.paint = self.compute_mask()
        finally:
            QApplication.restoreOverrideCursor()
        self.sky_mode = "mask"
        self.redraw()
        # ohne Korrektur per Pinsel rechnet das Stapeln selbst und nutzt die Sternbewegung
        self.sky_mode = "auto"
        self.status.setText("Rot = Boden. Mit „Maske hinzufügen“ und „Maske löschen“ korrigieren.")

    def apply_tool(self, start, end, right):
        if self.linear is None:
            return
        self.back_to_base()
        h, w = self.linear.shape[:2]
        if self.tool == "line":
            p = (min(max(end.x() / w, 0), 1), min(max(end.y() / h, 0), 1))
            self.sky_mode = "boundary"
            if not right:
                self.points.append(p)
            elif self.points:
                self.points.remove(min(self.points,
                                       key=lambda q: (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2))
        else:
            if self.sky_mode != "mask":  # auf der automatischen Maske weitermalen
                if self.sky_mode == "auto":
                    self.paint = self.compute_mask()
                else:
                    self.paint = np.ones((h, w), np.float32)
                self.sky_mode = "mask"
            self.corrected = True
            value = 1.0 if (self.tool == "sky") != right else 0.0
            radius = self.brush_radius()
            a, b = (int(start.x()), int(start.y())), (int(end.x()), int(end.y()))
            cv2.line(self.paint, a, b, value, 2 * radius)
            cv2.circle(self.paint, b, radius, value, -1)
        self.redraw()

    # ---------- Einstellungen und Projekte ----------
    def settings(self):
        s = Settings(lights=list(self.files["lights"]), darks=list(self.files["darks"]),
                     flats=list(self.files["flats"]), base=self.base, boundary=list(self.points),
                     sky=self.sky_mode)
        for name, (get, _) in self.fields.items():
            setattr(s, name, get())
        s.ai_team = self.team_action.isChecked()
        for name in ("cores", "gpu", "gpu_name", "gpu_use", "ram_mb", "temp_dir"):
            setattr(s, name, self.config[name])
        return s

    def mask_to_file(self, s, path):
        if s.sky == "mask" and self.paint is not None:
            ok, data = cv2.imencode(".png", np.round(self.paint * 255).astype(np.uint8))
            data.tofile(path)  # auch bei Umlauten im Windows-Pfad
            s.mask_file = path

    def save_project(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("Projekt speichern"), "projekt.json",
                                              tr("Projekt (*.json)"))
        if path:
            s = self.settings()
            self.mask_to_file(s, os.path.splitext(path)[0] + "_maske.png")
            s.save(path)

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("Projekt öffnen"), "", tr("Projekt (*.json)"))
        if path:
            try:
                self.apply_settings(Settings.load(path))
            except Exception as e:
                self.error(str(e))

    def apply_settings(self, s):
        if s.mode in self.presets:
            self.set_preset(s.mode)
        for name, (_, put) in self.fields.items():
            put(getattr(s, name))
        self.files = {k: list(getattr(s, k)) for k in self.files}
        self.base, self.points = s.base, [tuple(p) for p in s.boundary]
        self.sky_mode = s.sky
        self.refresh()
        self.load_base()
        if s.sky == "mask" and self.linear is not None and os.path.exists(s.mask_file):
            self.paint = sky.load_mask(s.mask_file, self.linear.shape[1::-1])
            self.sky_mode = "mask"
            self.redraw()

    # ---------- Ausführen ----------
    def error(self, text):
        text = tr(text)
        self.logbox.appendPlainText(text)
        QMessageBox.warning(self, "Alignator", text)

    def busy(self, on):
        self.start_button.setEnabled(not on)
        self.cancel_button.setVisible(on)

    def run_job(self, job, finished):
        self.worker = Worker(job)
        self.worker.log.connect(self.on_log)
        self.worker.progress.connect(lambda f: self.progress.setValue(int(f * 1000)))
        self.worker.done.connect(finished)
        self.busy(True)
        self.worker.start()

    def on_log(self, text):
        self.logbox.appendPlainText(tr(text))
        self.status.setText(tr(text).strip())

    def cancel(self):
        if self.worker:
            self.worker.stop.set()

    def install_ai(self):
        """Lädt alles, was an KI noch fehlt, und installiert es."""
        if self.worker and self.worker.isRunning():
            self.status.setText("Bitte warten, bis das Stapeln fertig ist.")
            return
        dialogs.AiContent(self, self.config).exec()
        self.show_ai_state()

    def show_ai_state(self):
        self.ai_button.setText(tr("✓  KI-Inhalte installiert" if ai.large_installed() else
                                  "⇩  KI-Inhalte laden und installieren"))

    def start(self):
        if self.worker and self.worker.isRunning():
            return
        s = self.settings()
        if len(s.lights) < 2:
            self.error("Bitte mindestens zwei Sternenbilder hinzufügen.")
            return
        if not self.may_discard():
            return
        if s.timelapse > 1 or s.mode == "align_only":  # viele Einzelbilder: Ort vorher wählen
            path = self.ask_path("Wohin sollen die Einzelbilder?")
            if not path:
                return
        elif self.auto_save.isChecked():
            stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            path = os.path.join(os.path.dirname(s.lights[0]),
                                f"alignator_{stamp}.{self.format.currentData()}")
        else:
            path = ""
        self.config["auto_save"] = self.auto_save.isChecked()
        self.config["save_format"] = self.format.currentData()
        config.save(self.config)
        self.stack_to(s, path)

    def ask_path(self, title):
        first = self.format.currentData()
        kinds = {"tif": "TIFF 16 Bit (*.tif)", "tiff": "TIFF 16 Bit (*.tiff)", "fits": "FITS 32 Bit (*.fits)",
                 "jpg": "JPEG (*.jpg)", "png": "PNG 16 Bit (*.png)", "dng": "DNG linear 16 Bit (*.dng)"}
        kinds = {k: tr(t) for k, t in kinds.items()}
        folder = os.path.dirname(self.files["lights"][0]) if self.files["lights"] else ""
        path, chosen = QFileDialog.getSaveFileName(
            self, tr(title), os.path.join(folder, "alignator." + first),
            ";;".join([kinds[first]] + [t for k, t in kinds.items() if k != first]))
        if not path:
            return ""
        wanted = next((k for k, t in kinds.items() if t == chosen), first)
        if io.ext(path) not in io.SAVE_EXT:
            path += "." + wanted
        elif path.endswith("alignator." + first) and wanted != first:
            path = path[:-len(first)] + wanted  # nur das Format wurde umgestellt
        return path

    def save_result(self):
        if self.full_result is None or (self.worker and self.worker.isRunning()):
            return False
        path = self.ask_path("Ergebnis speichern")
        if not path:
            return False
        if os.path.abspath(path) in self.files["lights"] + self.files["darks"] + self.files["flats"]:
            self.error("Diese Datei ist eine deiner Aufnahmen und wird nicht überschrieben.")
            return False
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            io.write_image(path, self.full_result, self.fields["color_space"][0](), self.info)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            self.error(f"Speichern fehlgeschlagen: {e}")
            return False
        QApplication.restoreOverrideCursor()
        self.saved = True
        self.handed[io.ext(path)] = path
        self.status.setText("Gespeichert: " + path)
        return True

    def show_summary(self):
        """Anzahl der gestapelten Bilder und gesamte Belichtungszeit unter dem fertigen Bild."""
        images = self.info.get("images")
        if self.full_result is None or not images:
            self.summary.hide()
            return
        self.summary_count.setText(f"{self.info['frames']} von {len(images)} Bildern gestapelt")
        self.summary_time.setText(f"Gesamte Belichtungszeit: {dialogs.total_text(self.info)}" if self.info.get("total")
                                  else "Belichtungszeit steht nicht in den Dateien")
        gear = dialogs.gear_text(self.info)
        self.summary_gear.setText(gear)
        self.summary_gear.setVisible(bool(gear))
        self.summary.show()

    def result_ready(self, on):
        self.show_summary()
        for w in (self.save_button, self.save_action, self.hand_button, self.hand_action):
            w.setEnabled(on)

    def uninstall(self):
        if self.worker and self.worker.isRunning():
            self.status.setText("Bitte warten, bis das Stapeln fertig ist.")
            return
        if not self.may_discard():
            return
        d = dialogs.Uninstall(self)
        dialogs._run(d)
        if d.removed:
            self.saved = True
            if d.how != "windows":
                QMessageBox.information(self, "Alignator", tr("Alignator wurde entfernt und wird jetzt beendet."))
            self.close()

    # ---------- RAW-Konverter ----------
    def show_exif(self):
        dialogs.show_exif(self, self.current_base(), self.info if self.full_result is not None else {},
                          next(iter(self.handed.values()), ""))

    def choose_converter(self):
        d = dialogs.Converters(self, self.config)
        if not d.exec():
            return False
        self.config.update(d.result_values())
        config.save(self.config)
        return True

    def hand_over(self, entry=None):
        """Fertiges Bild neben den Aufnahmen ablegen und in einem RAW-Konverter öffnen."""
        if self.full_result is None or (self.worker and self.worker.isRunning()):
            return
        if handover.FLATPAK:
            entry = {"path": "", "format": self.config["converter_format"]}
        elif entry is None:
            entries = handover.chosen(self.config)
            if len(entries) > 1:  # Auswahl direkt über dem Knopf
                self.ask_converter(entries)
                return
            if not entries:
                if not self.choose_converter() or not handover.chosen(self.config):
                    return
                entries = handover.chosen(self.config)
            entry = entries[0]
        program, kind = entry["path"], entry["format"]
        if not handover.FLATPAK and handover.problem(program):
            self.error(handover.problem(program))
            self.choose_converter()
            return
        path = self.handed.get("." + kind, "")
        if not os.path.isfile(path):
            path = self.write_for_converter(kind)
        if not path:
            return
        try:
            process = handover.start(program, path)
        except ValueError as e:
            self.error(str(e))
            return
        name = handover.label(program) if program else "RAW-Konverter"
        self.status.setText(f"Übergeben an {name}: {path}")
        self.running = process
        QTimer.singleShot(3000, lambda: self.check_converter(process, name))

    def ask_converter(self, entries):
        menu = QMenu(self)
        for e in entries:
            menu.addAction(handover.label(e["path"]), lambda *_, e=e: self.hand_over(e))
        menu.addSeparator()
        menu.addAction(tr("RAW-Konverter einrichten …"), self.choose_converter)
        self.converter_menu = menu
        corner = self.hand_button.mapToGlobal(self.hand_button.rect().topLeft())
        corner.setY(corner.y() - menu.sizeHint().height())
        menu.popup(corner)

    def check_converter(self, process, name):
        """Ein sofortiger Abbruch des Konverters soll nicht unbemerkt bleiben."""
        if process.poll():
            self.status.setText(f"{name} wurde gleich wieder beendet (Code {process.returncode}). "
                                "Bitte das Programm unter ⋯ prüfen.")

    def write_for_converter(self, kind):
        folder = os.path.dirname(self.files["lights"][0]) if self.files["lights"] else ""
        path = os.path.join(folder, f"alignator_{time.strftime('%Y-%m-%d_%H-%M-%S')}.{kind}")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if not folder or not os.access(folder, os.W_OK):
                raise OSError(tr("Der Ordner der Aufnahmen ist schreibgeschützt."))
            io.write_image(path, self.full_result, self.fields["color_space"][0](), self.info)
        except (OSError, ValueError) as e:
            QApplication.restoreOverrideCursor()
            if os.path.exists(path):  # halb geschriebene Datei
                os.remove(path)
            self.error(f"Speichern fehlgeschlagen: {e}")
            path, _ = QFileDialog.getSaveFileName(self, tr("Wo soll das Bild für den RAW-Konverter liegen?"),
                                                  "alignator." + kind, f"{kind.upper()} (*.{kind})")
            if not path:
                return ""
            path = path if io.ext(path) == "." + kind else path + "." + kind
            if os.path.abspath(path) in self.files["lights"] + self.files["darks"] + self.files["flats"]:
                self.error("Diese Datei ist eine deiner Aufnahmen und wird nicht überschrieben.")
                return ""
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                io.write_image(path, self.full_result, self.fields["color_space"][0](), self.info)
            except (OSError, ValueError) as e2:
                QApplication.restoreOverrideCursor()
                self.error(f"Speichern fehlgeschlagen: {e2}")
                return ""
        QApplication.restoreOverrideCursor()
        self.saved = True
        self.handed["." + kind] = path
        return path

    def may_discard(self):
        """Nachfragen, bevor ein ungespeichertes Ergebnis verloren geht."""
        if self.saved or self.full_result is None:
            return True
        box = QMessageBox(self)
        box.setWindowTitle("Alignator")
        box.setText(tr("Das letzte Ergebnis ist noch nicht gespeichert."))
        save = box.addButton(tr("Speichern …"), QMessageBox.AcceptRole)
        drop = box.addButton(tr("Verwerfen"), QMessageBox.DestructiveRole)
        box.addButton(tr("Abbrechen"), QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is save:
            return self.save_result()
        return box.clickedButton() is drop

    def stack_to(self, s, path):
        s.output = path
        tmp = None
        try:
            if s.sky == "mask":
                fd, tmp = tempfile.mkstemp(suffix=".png")
                os.close(fd)
                self.mask_to_file(s, tmp)
            s.validate()
        except ValueError as e:
            self.error(str(e))
            return
        self.progress.setValue(0)
        lesson = None
        if s.sky == "mask" and self.corrected and self.config["ai_learn"] and self.judged \
                and self.judged[0] is self.linear and "team" in self.judged[1]:
            lesson = self.judged[1]["team"], self.paint.copy()
            self.corrected = False

        def job(worker):
            try:
                if lesson:
                    seen, truth = lesson
                    truth = cv2.resize(truth, seen[3].shape[::-1], interpolation=cv2.INTER_AREA)
                    better = learning.learn(*seen, truth)
                    worker.log.emit(f"Die KI hat deine Korrektur gelernt (Masken bisher: {learning.count()})" + (
                        "." if better else ", ändert ihr Urteil aber erst nach weiteren Beispielen."))
                p = Pipeline(s, log=worker.log.emit, progress=worker.progress.emit,
                             cancel=worker.stop.is_set)
                out = p.run()
                return out, p.result, p.info
            finally:
                if tmp and os.path.exists(tmp):
                    os.remove(tmp)

        self.run_job(job, self.finished)

    def finished(self, value, error):
        self.busy(False)
        if error:
            self.error(error)
            return
        if not value:
            return
        out, result, info = value
        if result is None:  # Ordner mit Zeitraffer oder ausgerichteten Bildern
            QDesktopServices.openUrl(QUrl.fromLocalFile(out))
            return
        self.full_result, self.saved = result, bool(out)
        self.info, self.handed = info, {io.ext(out): out} if out else {}
        self.result_ready(True)
        k = min(1.0, 1600 / max(result.shape[:2]))
        self.result = cv2.resize(result, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        self.shown_result = self.display(self.result)
        self.compare.setEnabled(True)
        self.compare.setChecked(False)
        self.set_tool("move")
        self.redraw()
        self.status.setText("Fertig: " + out if out else "Fertig. Jetzt speichern oder an den RAW-Konverter übergeben.")

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.stop.set()
            self.worker.wait()
        if not self.may_discard():
            self.start_again = False
            event.ignore()
            return
        for j in list(self.jobs):
            j.stop = True
            j.wait(5000)
        updates.finish(self.start_again)
        event.accept()


def _application():
    if sys.platform == "win32":  # eigenes Symbol in der Taskleiste statt dem von Python
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Alignator")
    elif sys.platform.startswith("linux") and QApplication.instance() is None:
        if not desktop.has_display(os.environ):
            sys.exit("Alignator braucht eine grafische Sitzung (X11 oder Wayland). "
                     "Hilfe zur Kommandozeile: alignator --help")
        choice = desktop.display_choice(os.environ)
        if choice:
            os.environ["QT_QPA_PLATFORM"] = choice
    if hasattr(Qt, "AA_EnableHighDpiScaling") and sys.modules.get("PyQt5"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = QApplication.instance() or QApplication(["alignator", *sys.argv[1:]])  # Name für die Taskleiste unter X11
    app.setApplicationName("Alignator")
    app.setDesktopFileName(os.environ.get("FLATPAK_ID", "alignator"))  # Symbol unter Wayland
    app.setWindowIcon(QIcon(ICON))
    app.setStyle("Fusion")
    i18n.set_language(config.load()["language"])
    return app


def run():
    app = _application()
    app.window = Window()
    app.window.showMaximized()
    desktop.first_start(app.window)
    return app.exec()


def run_uninstall():
    """Nur das Fenster zum Deinstallieren (Rechtsklick auf das Programmsymbol)."""
    app = _application()
    app.setPalette(themes.palette(config.load()["theme"]))
    d = dialogs.Uninstall(None)
    d.setStyleSheet(themes.stylesheet(config.load()["theme"]))
    dialogs._run(d)
    if d.removed and d.how != "windows":
        QMessageBox.information(None, "Alignator", tr("Alignator wurde entfernt."))
    return 0

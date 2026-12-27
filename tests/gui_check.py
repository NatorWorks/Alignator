"""Bedient die ganze Oberfläche automatisch: python3 tests/gui_check.py [Ordner für Bildschirmfotos]"""
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
CONFIG = tempfile.mkdtemp()
os.environ["XDG_CONFIG_HOME"] = os.environ["APPDATA"] = CONFIG
sys.path[:0] = [os.path.join(os.path.dirname(__file__), ".."), os.path.dirname(__file__)]
from test_all import frame  # noqa: E402

from alignator import ai, config, dialogs, gui, handover, i18n, imageio as io, learning, themes, updates  # noqa: E402
from alignator.qt import QCheckBox, QAbstractButton, QAbstractItemView, QColor, QPalette, QApplication, QComboBox, QDialog, QFileDialog, QLabel, QMenu, QMessageBox, QPointF  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
errors, warnings = [], []
sys.excepthook = lambda *a: (errors.append(a), sys.__excepthook__(*a))
QMessageBox.warning = staticmethod(lambda *a: warnings.append(a[2]))
app = QApplication([])
app.setStyle("Fusion")
system = QPalette(QColor("#f4f4f4"))  # helles System, das Programm startet dunkel
system.setColor(QPalette.Base, QColor("#ffffff"))
app.setPalette(system)


def pump(n=8):
    for _ in range(n):
        app.processEvents()
        time.sleep(0.02)


def wait(w):
    while w.worker.isRunning():
        pump(1)
    pump()


def shot(w, name):
    pump()
    w.grab().save(os.path.join(out, name + ".png"))


names = iter(["abgelehnt", "exif", "anleitung", "version", "leistung", "updates", "spenden", "kameras"] + ["en_" + n for n in (
    "anleitung", "version", "leistung", "updates", "spenden", "kameras", "konverter", "exif")])


def texts(top):
    """Alle sichtbaren Beschriftungen eines Fensters."""
    for x in [top] + top.findChildren(gui.QWidget):
        yield from (x.toolTip(), x.windowTitle())
        if isinstance(x, (QLabel, QAbstractButton)):
            yield x.text()
        if isinstance(x, QComboBox):
            yield from (x.itemText(i) for i in range(x.count()))
        if isinstance(x, QMenu):
            yield from (a.text() for a in x.actions())


german = set()


def look_for_german(top):
    if i18n.language == "en":
        for text in texts(top):
            if any(ch in text for ch in "äöüßÄÖÜ„") or any(f" {w} " in f" {text} " for w in (
                    "und", "der", "die", "das", "nicht", "mit", "Bilder", "Sterne", "Aufnahmen")):
                if text not in ("Deutsch", "Auf Deutsch umschalten") and "bild_ä" not in text and "konverter ä" not in text:
                    german.add(text)


def whole(d):
    """Kein sichtbarer Text darf abgeschnitten sein."""
    pump()
    for x in d.findChildren(QLabel) + d.findChildren(QCheckBox):
        if x.isVisible() and x.text() and x.pixmap().isNull() if isinstance(x, QLabel) and gui.QT6 else x.isVisible():
            wrap = isinstance(x, QLabel) and x.wordWrap()
            need = x.heightForWidth(x.width()) if wrap else x.sizeHint().height()
            assert x.height() >= need - 1 and (wrap or x.width() >= x.sizeHint().width() - 1), (x.text(), x.size(), need)


refuse = [False]


def fake_exec(self):
    self.show()
    look_for_german(self)
    whole(self)
    shot(self, next(names))
    if refuse[0]:
        return 0
    self.done(1)
    return 1


QDialog.exec = fake_exec
data = tempfile.mkdtemp()
paths = []
for i in range(6):
    paths.append(os.path.join(data, f"bild_ä{i}.tif"))
    io.write_image(paths[-1], frame(i))
w = gui.Window()
w.resize(1366, 768)
w.show()
w.add("lights", paths)
pump()
assert "Landschaft + Milchstraße" in w.presets["freeze"].text()
assert w.settings().milky_way == 0 and w.settings().lp_strength == 0  # Regler starten ganz links
w.ai_mask()
w.set_tool("ground")  # "Maske hinzufügen" malt Boden (rot)
before = w.paint.mean()
w.apply_tool(QPointF(60, 60), QPointF(200, 90), False)
assert w.sky_mode == "mask" and w.paint.mean() < before
shot(w, "maske")
low = w.paint.mean()
w.set_tool("sky")     # "Maske löschen"
w.apply_tool(QPointF(60, 60), QPointF(200, 90), False)
assert w.paint.mean() > low
w.reset_mask()

# mehrere KIs, Lernen aus Korrekturen
assert w.team_action.isChecked() and w.learn_action.isChecked() and w.settings().ai_team
w.team_action.setChecked(False)
assert not w.settings().ai_team and not config.load()["ai_team"]
w.ai_mask()
w.team_action.setChecked(True)
w.ai_mask()
w.set_tool("ground")
w.apply_tool(QPointF(60, 60), QPointF(200, 90), False)
assert w.corrected and learning.count() == 0
w.auto_save.setChecked(False)
w.start()
wait(w)
assert learning.count() == 1 and "gelernt" in w.logbox.toPlainText() and not w.corrected, w.logbox.toPlainText()
QMessageBox.question = staticmethod(lambda *a: QMessageBox.Yes)
w.forget_learned()
assert learning.count() == 0
w.saved = True
w.reset_mask()
# Abstände: Knöpfe nebeneinander und Fortschrittsbalken deutlich getrennt
row = [w.theme_button, w.colour_button, w.language_button]
for a, b in zip(row, row[1:]):
    assert 6 <= b.geometry().left() - a.geometry().right() <= 16, (a.geometry(), b.geometry())
assert w.progress.geometry().top() - w.language_button.geometry().bottom() >= 10
assert w.minimumSizeHint().width() <= 1300, w.minimumSizeHint()  # passt auf kleine Laptops
# Stapeln ohne Speichern, danach in allen Formaten sichern
w.auto_save.setChecked(False)
count = len(os.listdir(data))
w.start()
wait(w)
assert w.full_result is not None and not w.saved and len(os.listdir(data)) == count
assert w.summary.isVisible() and w.summary_count.text() == "6 von 6 Bildern gestapelt"
assert "nicht in den Dateien" in w.summary_time.text()
w.info.update(total=200.0, images=[(q, 40.0, k > 0) for k, q in enumerate(paths)], frames=5)
w.show_summary()
assert w.summary_time.text() == "Gesamte Belichtungszeit: 3 min 20 s (200 s)"
names = __import__("itertools").chain(["gestapelt"], names)
dialogs.show_stacked(w, w.info)
shot(w, "ergebnis")
assert w.compare.text() == "Vergleich Vorher" and w.view.shown is w.shown_result
wide = w.compare.width()
w.compare.click()
pump()
assert w.compare.text() == "Vergleich Nachher" and w.view.shown is w.shown_base and w.compare.width() == wide
shot(w, "vorher")
w.compare.click()
pump()
assert w.compare.text() == "Vergleich Vorher" and w.view.shown is w.shown_result
for ext in ("tif", "tiff", "fits", "jpg", "png", "dng"):
    target = os.path.join(data, "ergebnis." + ext)
    QFileDialog.getSaveFileName = staticmethod(lambda *a, t=target, **k: (t, ""))
    assert w.save_result() and os.path.getsize(target) > 1000, ext
assert w.saved
# Übergabe an den RAW-Konverter: ein Skript schreibt auf, was es bekommt
fake = os.path.join(data, "mein konverter ä.sh")
with open(fake, "w") as f:
    f.write('#!/bin/sh\necho "$1|$LD_LIBRARY_PATH" >> "%s.txt"\n[ -z "$2" ]\n' % fake)
os.environ["LD_LIBRARY_PATH"] = sys.prefix + "/lib" + os.pathsep + "/eigener/pfad"
w.config["converter"] = fake
refuse[0] = True
w.hand_over()  # noch nicht ausführbar: Meldung, danach Auswahl (im Test abgelehnt)
assert "kein ausführbares Programm" in warnings.pop()
refuse[0] = False
os.chmod(fake, 0o755)
second = os.path.join(data, "zweiter konverter ä.sh")
with open(second, "w") as f:
    f.write('#!/bin/sh\necho "$1" > "%s.txt"\n' % second)
w.config["converter"], w.config["converters"] = "", []
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (fake, ""))
d = dialogs.Converters(w, w.config)
d._browse()
assert not d.add(second) and "kein ausführbares" in d.place.text() and len(d.entries) == 1
os.chmod(second, 0o755)
assert d.add(second) and d.add(second) and len(d.entries) == 2
d.format.setCurrentIndex(d.format.findData("tif"))
assert [e["format"] for e in d.entries] == ["dng", "tif"]
d._first()
assert d.entries[0]["path"] == second
d.list.setCurrentRow(1)
d._first()
assert d.entries[0]["path"] == fake
d.show()
shot(d, "konverter")
w.config.update(d.result_values())
config.save(w.config)
assert handover.chosen(config.load()) == d.entries
d.close()
assert handover.chosen({"converter": fake, "converter_format": "tif"}) == [{"path": fake, "format": "tif"}]
w.hand_over()  # mehrere: Auswahl erscheint
names_shown = [a.text() for a in w.converter_menu.actions()]
assert "mein konverter ä.sh" in names_shown and "zweiter konverter ä.sh" in names_shown, names_shown
w.converter_menu.actions()[1].trigger()
pump(5)
assert open(second + ".txt").read().strip().endswith(".tif")
w.converter_menu.close()
w.config["converters"] = w.config["converters"][:1]
os.remove(second)
os.remove(second + ".txt")
w.handed = {}
before = set(os.listdir(data))
w.hand_over()
pump(1)
new = [f for f in os.listdir(data) if f not in before and f.endswith(".dng")]
line = open(fake + ".txt").read().strip()
assert len(new) == 1 and line == os.path.join(data, new[0]) + "|/eigener/pfad", (new, line)
w.hand_over()  # noch einmal: dieselbe Datei, keine zweite Kopie
pump(1)
assert len([f for f in os.listdir(data) if f.endswith(".dng")]) == 2 and w.saved
assert "Übergeben an" in w.status.text()
del os.environ["LD_LIBRARY_PATH"]
os.remove(fake)
os.remove(fake + ".txt")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (paths[0], ""))
assert not w.save_result() and "nicht überschrieben" in warnings.pop()
# automatisch speichern, andere Arten der Aufnahme
w.auto_save.setChecked(True)
w.format.setCurrentIndex(w.format.findData("jpg"))
for preset in ("align", "trails"):
    w.set_preset(preset)
    count = len(os.listdir(data))
    w.start()
    wait(w)
    time.sleep(1)
    assert w.saved and len(os.listdir(data)) == count + 1
# Abbrechen
w.set_preset("align")
w.start()
w.cancel()
wait(w)
assert w.start_button.isEnabled()
# Projekt sichern und laden
project = os.path.join(data, "projekt.json")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (project, ""))
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (project, ""))
w.save_project()
w.open_project()
# Fenster
while w.gpus is None:
    pump(1)
while w.jobs:
    pump(1)
assert w.gpus == [] and w.gpu_note and "keine nutzbare" in w.gpu_action.text() and w.gpu_note in w.logbox.toPlainText()
# Karte vorhanden: beim ersten Start einmal messen und einschalten, danach nicht mehr
asked, real_ask = [], dialogs.ask_self
answers = {"--gpu-test": {"ok": True, "name": "Karte", "stack": [0.1, 0.05], "warp": [0.1, 0.01], "ai": [0.1, 0.3]}}
dialogs.ask_self = lambda *a, **k: asked.append(a) or answers[a[0]]
w.gpu_action.setEnabled(True)
for _ in range(2):
    w.hardware_found({"gpus": ["Karte"], "note": ""}, "")
    while w.jobs:
        pump(1)
assert asked == [("--gpu-test", "Karte")] and w.gpu_action.isChecked() and w.settings().gpu
assert w.settings().gpu_use == {"stack": 0.5, "warp": 0.0, "ai": 3.0}, w.settings().gpu_use
d = dialogs.Performance(w, w.config, ["Karte"], True)
d.show()
d.job.wait()
pump()
assert "Stapeln, KI-Entrauschen" in d.answer.text() and d.gpu.isChecked()
whole(d)
shot(d, "leistung_karte")
d.close()
from alignator import gpu  # noqa: E402

note = "Intel (Treiber i915), NVIDIA (Treiber nouveau) ist da, aber Vulkan ist nicht installiert. Abhilfe: " \
       "sudo dnf install vulkan-loader mesa-vulkan-drivers"
d = dialogs.Performance(w, w.config, [], note=note)
d.show()
whole(d)
shot(d, "leistung_ohne")
d.close()
assert gpu.diagnosis()
answers = {"--hardware": None}
assert "abgestürzt" in dialogs.find_gpus()["note"]
dialogs.ask_self = real_ask
w.gpu_action.setChecked(False)
w.config["gpu"] = False
w.hardware_found({"gpus": [], "note": "Bitte den aktuellen Grafiktreiber von Intel, AMD oder NVIDIA installieren."}, "")
assert "Startrails" in w.presets["trails"].text()
assert "Sternenbilder hinzufügen" in " ".join(texts(w))
# KI-Inhalte: Download aus einer Attrappe, erst falsche, dann richtige Prüfsumme
import hashlib  # noqa: E402
import io as streams  # noqa: E402

model = open(ai.SMALL, "rb").read()


class Answer(streams.BytesIO):
    headers = {"Content-Length": str(len(model))}


big = os.path.join(CONFIG, "modelle", "gross.onnx")
ai.large_path, ai.LARGE_INPUT = lambda: big, 384
updates._open = lambda url, timeout=0: Answer(model)
updates.default_repo = lambda: ""


def content():
    d = dialogs.AiContent(w, w.config)
    d.show()
    while d.job.isRunning():
        pump(1)
    pump()
    look_for_german(d)
    return d


d = content()
assert "Prüfsumme" in d.text.text() and not ai.large_installed() and os.listdir(os.path.dirname(big)) == []
ai.LARGE_SHA256 = hashlib.sha256(model).hexdigest()
d.again.click()
while d.job.isRunning():
    pump(1)
pump()
assert ai.large_installed() and "Alle KI-Inhalte" in d.text.text(), d.text.text()
shot(d, "ki_inhalte")
w.show_ai_state()
assert "installiert" in w.ai_button.text()
d.remove.click()
assert not ai.large_installed()
d.close()
w.show_ai_state()
w.show_exif()
dialogs.show_howto(w)
assert w.author_action.text() == "Ein Projekt von Sascha Pape  ·  © 2026"
dialogs.show_version(w, gui.ICON)
w.show_performance()
w.found_updates = {"program": dict(version="99.1", notes="Neu: <b>schneller</b>"), "model": None, "newest": "99.1", "note": ""}
w.show_updates()
dialogs.show_donate(w)
assert "sascha.pape%40gmx.net" in dialogs.donate_url()
dialogs.show_cameras(w)
assert len(dialogs.cameras()) > 1200
w.more.click()
w.lens_check.setChecked(True)
shot(w, "erweitert")
assert w.lens_action.isChecked() == w.lens_check.isChecked()
# Farbthemen
for key in themes.THEMES:
    w.choose_theme(key)
    shot(w, "thema_" + key)
    # Dateiauswahl von Qt: Schrift und Grund müssen aus demselben Thema kommen
    f = QFileDialog(w, "x", data)
    f.setOption(QFileDialog.DontUseNativeDialog, True)
    f.resize(700, 400)
    f.show()
    pump(3)
    labels = [x.text() for x in f.findChildren(QLabel)]
    assert any("Suchen in" in x for x in labels), labels
    for view in f.findChildren(QAbstractItemView):
        if view.isVisible() and view.viewport().height() > 30:
            image = view.viewport().grab().toImage()
            ground = image.pixelColor(image.width() - 3, image.height() - 3).name()
            assert ground in (themes.get(key).field, themes.get(key).button), (key, view, ground)
    f.close()
w.choose_theme("salbei")
w.switch_brightness()
assert themes.get(w.config["theme"]).dark
w.switch_brightness()
assert w.config["theme"] == "salbei"
# Englisch: alles übernehmen, nichts Deutsches übrig lassen
w.set_preset("freeze")
w.brush.setValue(50)
w.set_tool("ground")
w.apply_tool(QPointF(60, 60), QPointF(200, 90), False)
painted, result = w.paint.copy(), w.full_result
w.switch_language()
w = app.window
pump()
assert i18n.language == "en" and (w.paint == painted).all() and w.full_result is result
assert w.sky_mode == "mask" and w.list.count() == 6 and "Landscape" in w.presets["freeze"].text()
look_for_german(w)
w.on_log("Himmel wird erkannt …")
assert w.status.text() == "Detecting the sky …"
dialogs.show_howto(w)
dialogs.show_version(w, gui.ICON)
w.show_performance()
w.show_updates()
dialogs.show_donate(w)
dialogs.show_cameras(w)
dialogs.Converters(w, w.config).exec()
w.show_exif()
d = content()
assert "in use" in d.text.text()
ai.remove_large()
d.close()
w.auto_save.setChecked(False)
w.start()
wait(w)
assert "Done" in w.status.text(), w.status.text()
log = w.logbox.toPlainText().split("Detecting the sky …\n", 1)[1]
assert "Sterne" not in log and "stars" in log, log
shot(w, "englisch")
w.saved = True
w.switch_language()
w = app.window
assert i18n.language == "de" and not german, german
w.saved = True
w.close()
pump()
assert not errors and not warnings, (errors, warnings)
print("Oberfläche in Ordnung", "Qt6" if gui.QMessageBox.__module__.startswith("PySide6") else "Qt5")

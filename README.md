# Alignator 2.1

Astrofotos ausrichten und stapeln unter Linux und Windows. Ein Projekt von Sascha Pape, © 2026.

## Installieren

| System | Datei | So geht es |
|---|---|---|
| Fedora (64 Bit) | `Alignator-2.1-Fedora.rpm` | Doppelklick, "Installieren". Oder: `sudo dnf install ./Alignator-2.1-Fedora.rpm` |
| Debian, Ubuntu, Mint (64 Bit) | `Alignator-2.1-Debian-Ubuntu-Mint.deb` | Doppelklick, "Installieren". Oder: `sudo apt install ./Alignator-2.1-Debian-Ubuntu-Mint.deb` |
| Jedes Linux (64 Bit), ohne Installation | `Alignator-2.1-x86_64.AppImage` | Rechtsklick, Eigenschaften, "Als Programm ausführen" erlauben, Doppelklick |
| Jedes Linux mit Flatpak (64 Bit) | `Alignator-2.1.flatpak` | `flatpak install --user ./Alignator-2.1.flatpak` (lädt die Laufzeit von Flathub nach) |
| Windows 10/11 (32 und 64 Bit) | `Alignator-2.1-Setup.exe` | Doppelklick. Das Setup ist nicht signiert, daher warnt Windows: "Weitere Informationen", dann "Trotzdem ausführen" |

Mindestens nötig: Debian 12, Ubuntu 22.04, Mint 21. Unter Linux gibt es nur 64-Bit-Pakete. Der Vorgänger "Sternstapler" wird
bei der Installation ersetzt.

Verknüpfungen entstehen im Startmenü, auf dem Desktop und bei GNOME, Cinnamon und KDE auch in
der Startleiste. Windows erlaubt Programmen das Anheften nicht: Alignator starten, Symbol unten
rechts anklicken, "An Taskleiste anheften". Fedora mit GNOME zeigt ab Werk keine Desktop-Symbole.

Was sich je Version geändert hat, steht in `AENDERUNGEN.txt`.

## Bedienen

1. Sternbilder hinzufügen oder ins Fenster ziehen, bei Bedarf Darks und Flats.
2. Art wählen: **Landschaft + Milchstraße** (festes Stativ), **Nachgeführt** oder **Startrails**.
3. **Stapeln**. Danach mit **Speichern …** sichern oder vorher "Automatisch als" ankreuzen.
   Formate: .tif, .tiff, .fits, .jpg, .png, .dng.

**Maske:** Rot ist alles, was nicht Himmel ist. "Anleitung" zeigt, wie man sie malt.

Die Regler „Stärke“ (Lichtverschmutzung) und „Milchstraße hervorheben“ stehen beim Start ganz links, also ohne
Wirkung.

**Milchstraße hervorheben** (Bildlook): Eine eigene KI erkennt, welcher Teil des Himmelslichts Milchstraße ist. Nur
dieser wird angehoben, bei mittlerer Stellung etwa 1,8-fach, ganz rechts etwa 2,6-fach; Staubbänder treten deutlicher
hervor. Sterne, Boden und Rauschen bleiben gleich, erfunden wird nichts. Ist keine Milchstraße zu erkennen, bleibt
das Bild unverändert. Ganz links = aus. Die Korrektur der Lichtverschmutzung spart die Milchstraße aus.

**Deinstallieren:** im Softwaremanager, im Menü ⋯ unter „Alignator deinstallieren …“ oder mit
`sudo dnf remove alignator` (Fedora) bzw. `sudo apt remove alignator` (Debian, Ubuntu, Mint). Unter Windows in den
Einstellungen unter „Apps“.

**KI-Maske: höchste Genauigkeit** (Menü ⋯): drei KIs bestimmen gemeinsam, was Himmel und was Vordergrund ist.
Eine erkennt sicher die Flächen, eine zweite schärfer die Umrisse, das dritte, eigens dafür trainierte Netz
führt beide zusammen und zieht die Kanten bis zur vollen Auflösung nach, am fertig gestapelten Boden. Auch
selbst gemalte Masken werden so an die wahren Kanten gelegt. Ausgeschaltet arbeitet nur eine KI, schneller
und gröber.

**KI lernt aus meinen Maskenkorrekturen** (Menü ⋯): Wird die KI-Maske mit dem Pinsel verbessert und dann
gestapelt, merkt sich Alignator Messwerte daraus (keine Bilder) und passt das Urteil an, sobald es an
mehreren Beispielen nachweislich besser wird. "Gelerntes vergessen" setzt das zurück.

**An RAW-Konverter übergeben** (Knopf unter "Stapeln"): legt das fertige Bild als DNG neben die Aufnahmen
und öffnet es im gewählten Programm. Welches das ist, steht unter Menü ⋯, "RAW-Konverter einrichten …";
dort lassen sich mehrere Programme eintragen, auch jede Programmdatei (.exe, AppImage, .desktop). Bei mehreren
erscheint beim Übergeben eine Auswahl; das Format lässt sich je Programm einstellen. Das DNG liegt im Farbraum der Kamera
vor, mit Weißabgleich, Kamera, Objektiv und Belichtung, sodass sich der Weißabgleich im Konverter noch
frei ändern lässt. Öffnet das Programm kein DNG, dort TIFF einstellen.

**Nach dem Stapeln** steht unter dem Bild, wie viele Aufnahmen verwendet wurden und wie lang die gesamte
Belichtungszeit ist. „Bilder anzeigen“ listet jede Aufnahme auf, nicht verwendete mit einem Kreuz.

**Exif-Daten** (Menü ⋯): Kamera, Objektiv, Blende, ISO, Weißabgleich und Verschlusszeit der angezeigten Aufnahme
und des gestapelten Bilds, dazu die gesamte Belichtungszeit aller verwendeten Aufnahmen. Die Farbtemperatur ist
aus den Kameradaten berechnet und kann etwas von der Anzeige anderer Programme abweichen.

**Aussehen und Sprache** (untere Leiste): Hell/Dunkel, elf Farbthemen, Deutsch/Englisch.

**KI-Inhalte laden und installieren** (Knopf unter "Version"): lädt die große Himmelserkennung (176 MB, MIT,
von huggingface.co/JianyuanWang/skyseg) mit Prüfsumme und Probelauf, dazu neuere KI-Modelle aus dem eigenen
GitHub-Projekt, falls eines eingetragen ist. Lässt sich dort auch wieder entfernen.

**KI-Entrauschen** (Bildlook): kleines eigenes Netz, das je Pixel höchstens das Dreifache des gemessenen
Rauschens verändert. Trainiert mit berechneten Himmeln und echten Landschaften (`tools/ki_training.py`).

**RAW-Formate:** LibRaw-Entwicklungsstand vom Dezember 2026 mit über 1300 Kameras, siehe Menü
"Unterstützte Kameras". Für neuere Kameras in `native/libraw_bauen.sh` den Stand (`LIBRAW_STAND`) erhöhen
und neu bauen.

**Leistung und Hardware** (Menü ⋯): Zahl der Prozessorkerne, Arbeitsspeicher, Grafikkarte samt Test. Beim
ersten Start misst Alignator die Karte und schaltet sie ein; abschalten geht im Menü ⋯. Karte und Prozessor
arbeiten gleichzeitig an Ausrichten, Stapeln und KI-Entrauschen und teilen sich die Arbeit nach Tempo.
Das Protokoll nennt nach dem Stapeln den Anteil der Karte. RAW-Entwicklung und Sternsuche laufen auf dem
Prozessor. Benutzt wird Vulkan, unter Windows auch DirectX 12, ersatzweise OpenGL. Fehlt ein Treiber, steht
im selben Fenster, was zu installieren ist (Fedora: `sudo dnf install vulkan-loader mesa-vulkan-drivers`,
Debian/Ubuntu/Mint: `sudo apt install libvulkan1 mesa-vulkan-drivers`).

**Objektivkorrektur** (Menü ⋯ oder erweiterte Einstellungen): Verzeichnung und Vignettierung nach
Lensfun, nur bei RAW und nur, wenn eingeschaltet. Erkennt das Programm das Objektiv nicht, lässt es
sich auswählen. Farbsäume werden nicht korrigiert. Unter 32-Bit-Windows nicht verfügbar.

**Updates** (Menü ⋯): Alignator prüft beim Start die Veröffentlichungen eines GitHub-Projekts. Die
Adresse wird im Update-Fenster eingetragen oder vor dem Bauen in `alignator/daten/update.json`.
Neue Pakete dort einfach als Dateien einer Veröffentlichung mit Versionsnummer (z. B. `v2.1`)
hochladen; ein neues KI-Modell als `ki-modell-2.onnx`.

Kommandozeile: `alignator --help`

## Pakete selbst bauen

    bash paket/bauen.sh appimage       # nur AppImage
    bash paket/bauen.sh alles          # alle Pakete

## Flathub

`Alignator-2.1.flatpak` ist zum eigenen Verteilen gedacht. Für die Aufnahme bei Flathub gelten Regeln
(https://docs.flathub.org/docs/for-app-authors/requirements): Das dortige Manifest darf keine von einer KI
erzeugten Inhalte enthalten und muss selbst geschrieben werden, auch der Antrag samt Texten. KI-Anteile
am Programm sind offenzulegen. Die Dateien in `paket/` sind deshalb nicht als Flathub-Einreichung gedacht.

## Lizenz

GPL-3.0-or-later, siehe `LICENSE`. Teile des Programmcodes, der Texte und der Paketskripte wurden mit
KI-Unterstützung (Claude) geschrieben.

## Spenden

Über jede Spende freut sich Sascha Pape: PayPal sascha.pape@gmx.net. Der Erlös fließt in dieses Projekt.

## Stand der Tests

- Automatische Tests (`python3 -m pytest tests`, `python3 tests/gui_check.py`), dazu eine echte
  Serie aus 10 Nikon-RAWs (Sterne von der ISS aus, Testdaten des Projekts rawpy) und 70 RAW-Dateien von Canon,
  Nikon, Sony, Fujifilm, Olympus/OM System, Panasonic, Pentax, Samsung, Sigma, Leica, Ricoh und DJI.
- GPU-Rechnung mit einem Vulkan-Softwaretreiber geprüft, nicht auf echten Grafikkarten.
- Milchstraße gemessen an einer künstlichen RAW-Serie mit bekanntem Inhalt, nicht an echten Milchstraßen-Serien.
- Übergabe geprüft mit darktable 4.6 und RawTherapee 5.10 unter Linux. Lightroom, Capture One und andere
  Windows-Programme wurden nicht getestet.
- Download der großen Himmelserkennung mit einer Attrappe geprüft, nicht mit der echten Datei.
- Maske geprüft an acht echten Nachtfotos mit Referenzmaske (Google, sky-optimization), die nicht zum Training
  gehörten: 0,03 bis 2,3 % falsche Pixel, im Mittel 1,1 %. Regeln und Auswahl des Netzes wurden
  an diesen Fotos abgestimmt, ganz unabhängig ist die Zahl also nicht.
- Dazu 63 Ansichten aus Panoramen, die vom Training ausgeschlossen waren: Fehler im Mittel 1,9 %, typisch 0,38 %.
  Auch hiernach wurden Netz und Regeln ausgewählt.
- Das Flatpak ist gebaut, aber nicht installiert getestet.
- Windows unter Wine, deb auf Ubuntu 24.04, rpm nur entpackt und gestartet.

## Fremdbestandteile

Python (PSF), Qt/PySide6 (LGPLv3), PyQt5 (GPLv3, nur 32-Bit-Windows), OpenCV (Apache 2.0), numpy (BSD),
LibRaw (LGPL 2.1), zlib, libjpeg-turbo (IJG/BSD), Lensfun (LGPLv3, Daten CC BY-SA 3.0), wgpu (MIT/Apache 2.0),
tifffile (BSD), Pillow (MIT-CMU), certifi (MPL 2.0), KI-Modell U²-Net-small von
xiongzhu666 (MIT, siehe `alignator/models/LICENSE-skyseg.txt`), BiSeNetM von CoinCheung (MIT, siehe
`alignator/models/LICENSE-bisenet.txt`, trainiert mit COCO-Stuff). Eigene Netze: Entrauschen, Vordergrund
sowie Milchstraße, trainiert mit berechneten Szenen und CC0-Panoramen von Poly Haven und ambientCG
(`tools/ki_*.py`, `tools/masken_*.py`, `tools/milchstrasse_*.py`; Laubformen `tools/blaetter.npz` von ambientCG, CC0).

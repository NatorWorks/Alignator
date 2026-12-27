<img width="1519" height="902" alt="Screenshot 2026-12-25 192745" src="https://github.com/user-attachments/assets/18b2971b-fd4c-40af-8220-8db16e70e2d6" />

# Alignator 1.0.1

Astrofotos ausrichten und stapeln unter Linux und Windows. Ein Projekt von Sascha Pape, © 2026.

## Bilder

![Fertiges Bild: Landschaft mit Milchstraße aus fünf Aufnahmen](bilder/1-ergebnis.png)

**KI-Maske:** Alignator erkennt selbst, was Himmel und was Vordergrund ist (rot).
![KI-Maske auf Kran und Brücke](bilder/2-ki-maske.png)

**Weniger Rauschen, keine Satellitenspuren:** Ausschnitt in voller Auflösung, links eine Aufnahme, rechts fünf gestapelt.
![Vergleich einer Aufnahme mit dem gestapelten Bild](bilder/3-vergleich.png)

![Kirschbaum unter der Milchstraße, acht Aufnahmen](bilder/4-kirschbaum.png)

**22 Farbthemen,** hier sechs davon.
![Sechs der Farbthemen](bilder/5-farbthemen.png)

**Deutsch und Englisch,** ein Klick genügt.
![Die Oberfläche auf Englisch](bilder/6-englisch.png)

## Installieren

| System | Datei | So geht es |
|---|---|---|
| Fedora (64 Bit) | `Alignator-1.0.1-Fedora.rpm` | Doppelklick, "Installieren". Oder: `sudo dnf install ./Alignator-1.0.1-Fedora.rpm` |
| Debian, Ubuntu, Mint (64 Bit) | `Alignator-1.0.1-Debian-Ubuntu-Mint.deb` | Doppelklick, "Installieren". Oder: `sudo apt install ./Alignator-1.0.1-Debian-Ubuntu-Mint.deb` |
| Jedes Linux (64 Bit), ohne Installation | `Alignator-1.0.1-x86_64.AppImage` | Rechtsklick, Eigenschaften, "Als Programm ausführen" erlauben, Doppelklick |
| Jedes Linux mit Flatpak (64 Bit) | `Alignator-1.0.flatpak` | `flatpak install --user ./Alignator-1.0.flatpak` (lädt die Laufzeit von Flathub nach) |
| Windows 10/11 (32 und 64 Bit) | `Alignator-1.0.1-Setup.exe` | Doppelklick. Das Setup ist nicht signiert, daher warnt Windows: "Weitere Informationen", dann "Trotzdem ausführen" |

Unter 32-Bit-Windows reicht der Speicher nur für kleinere Bilder, bei 20 Megapixeln oft nicht mehr.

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

**KI-Maske: höchste Genauigkeit** (Menü ⋯): vier KIs bestimmen gemeinsam, was Himmel und was Vordergrund ist.
Eine erkennt sicher die Flächen, eine zweite schärfer die Umrisse. Zwei eigens dafür trainierte Netze machen den Rest:
Eines führt beide Urteile zusammen, das andere arbeitet wie eine Lupe und zieht Zweige, Drähte und Lücken bis zur
vollen Auflösung nach, am fertig gestapelten Boden. Auch selbst gemalte Masken werden so an die wahren Kanten gelegt. Ausgeschaltet arbeitet nur eine KI, schneller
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

**Aussehen und Sprache** (untere Leiste): Hell/Dunkel, 22 Farbthemen, Deutsch/Englisch.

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

**Updates** (Menü ⋯): Alignator schaut beim Start in die Veröffentlichungen von
https://github.com/NatorWorks/Alignator. Gibt es dort eine neuere Version, lädt es das passende Paket, prüft die
Prüfsumme und spielt es ein. Je nach Paket:

| Paket | Was passiert |
|---|---|
| AppImage, Windows-Setup | geschieht von selbst; die neue Version läuft nach dem nächsten Start |
| Fedora, Debian/Ubuntu/Mint | Alignator meldet das Update, das System fragt beim Einspielen nach dem Passwort |
| Flatpak | die Datei landet unter "Downloads", dazu zeigt Alignator den Befehl zum Einspielen |

Das Einspielen und die Suche beim Start lassen sich im Update-Fenster abschalten.

### Eine neue Version bereitstellen

1. Auf der GitHub-Seite rechts auf "Releases", dann "Draft a new release".
2. Bei "Choose a tag" die Version eintragen, zum Beispiel `v1.1`, und "Create new tag" wählen.
3. Die Pakete mit unveränderten Dateinamen hineinziehen (`Alignator-1.1-Fedora.rpm` und so weiter).
   An den Namen erkennt Alignator Version und System. Dazu gehört immer auch der Quellcode derselben Version.
4. "Publish release". Ein gespeicherter Entwurf ("draft") wird nicht gefunden.

Ein neues KI-Modell lässt sich ebenso als `ki-modell-2.onnx` beilegen. In das Dateiverzeichnis des Projekts
hochgeladene Pakete werden nicht gefunden, nur die an einer Veröffentlichung.

Kommandozeile: `alignator --help`

## Pakete selbst bauen

    bash paket/bauen.sh appimage       # nur AppImage
    bash paket/bauen.sh alles          # alle Pakete

## Flathub

`Alignator-1.0.flatpak` ist zum eigenen Verteilen gedacht. Für die Aufnahme bei Flathub gelten Regeln
(https://docs.flathub.org/docs/for-app-authors/requirements): Das dortige Manifest darf keine von einer KI
erzeugten Inhalte enthalten und muss selbst geschrieben werden, auch der Antrag samt Texten. KI-Anteile
am Programm sind offenzulegen. Die Dateien in `paket/` sind deshalb nicht als Flathub-Einreichung gedacht.

## Lizenz

GPL-3.0-or-later, siehe `LICENSE`. Teile des Programmcodes, der Texte und der Paketskripte wurden mit
KI-Unterstützung (Claude) geschrieben.

## Spenden

Über jede Spende freut sich Sascha Pape: PayPal sascha.pape@gmx.net. Der Erlös fließt in dieses Projekt.

## Lizenz und Fremdbestandteile

Alignator: GPL 3 oder neuer (`LICENSE`), mit einer Zusatzerlaubnis für OpenSSL.

**Quellcode zu den fertigen Paketen:** Der von Alignator liegt hier im Projekt. Woher der Quellcode der enthaltenen
Bibliotheken (Qt, PySide6, PyQt5, OpenCV, FFmpeg, LibRaw, Lensfun und weitere) kommt, steht mit Version und Lizenz in
[`QUELLEN.md`](QUELLEN.md). Die Lizenztexte liegen in [`lizenzen`](lizenzen).

Python (PSF), Qt/PySide6 (LGPLv3), PyQt5 (GPLv3, nur 32-Bit-Windows), OpenCV (Apache 2.0), numpy (BSD),
LibRaw (LGPL 2.1), zlib, libjpeg-turbo (IJG/BSD), Lensfun (LGPLv3, Daten CC BY-SA 3.0), wgpu (MIT/Apache 2.0),
tifffile (BSD), Pillow (MIT-CMU), certifi (MPL 2.0), KI-Modell U²-Net-small von
xiongzhu666 (MIT, siehe `alignator/models/LICENSE-skyseg.txt`), BiSeNetM von CoinCheung (MIT, siehe
`alignator/models/LICENSE-bisenet.txt`, trainiert mit COCO-Stuff). Eigene Netze: Entrauschen, Vordergrund, Lupe
sowie Milchstraße, trainiert mit berechneten Szenen und CC0-Panoramen von Poly Haven und ambientCG
(`tools/ki_*.py`, `tools/masken_*.py`, `tools/milchstrasse_*.py`; Laubformen `tools/blaetter.npz` von ambientCG, CC0).

"""Sprachumschaltung Deutsch/Englisch.

Der Quelltext ist deutsch; tr() übersetzt fertige Texte kurz vor der Anzeige. '{}' steht für
wechselnde Teile (Dateinamen, Zahlen, eingebettete Meldungen) und wird übernommen.
"""
import locale
import re

language = "de"

TEXTS = """
Aus = Off
Objektiv (Tele) = Lens (telephoto)
Weitwinkel = Wide angle
Teleskop = Telescope
Weitwinkel, Vordergrund schützen = Wide angle, protect foreground
Ganzes Bild = Whole image
Automatisch (KI) = Automatic (AI)
Grenzlinie = Horizon line
Selbst gemalt = Hand-painted
🏔  Landschaft + Milchstraße = 🏔  Landscape + Milky Way
Landschaft + Milchstraße = Landscape + Milky Way
Festes Stativ: Sterne ausrichten, Boden bleibt scharf = Fixed tripod: aligns the stars, keeps the ground sharp
✨  Nachgeführt = ✨  Tracked
Nachgeführt = Tracked
🌀  Startrails = 🌀  Star trails
Startrails = Star trails
Montierung oder reiner Himmel: Sterne ausrichten = Tracking mount or sky only: aligns the stars
Sterne ziehen Kreise = Stars draw circles
Projekt öffnen … = Open project …
Projekt speichern … = Save project …
Ergebnis speichern … = Save result …
Anleitung: Maske malen = Guide: painting the mask
Horizont als Linie setzen = Set horizon as a line
Maske zurücksetzen = Reset mask
Grafikkarte (GPU) benutzen = Use graphics card (GPU)
Grafikkarte (GPU): keine nutzbare gefunden = Graphics card (GPU): none usable found
Leistung und Hardware … = Performance and hardware …
Leistung und Hardware = Performance and hardware
Objektivkorrektur (Lensfun, nur RAW) = Lens correction (Lensfun, RAW only)
Nach Updates suchen … = Check for updates …
Unterstützte Kameras … = Supported cameras …
Unterstützte Kameras = Supported cameras
Doppelklick: als Basisbild (★) verwenden = Double-click: use as base image (★)
Dunkelbilder = Dark frames
Vignettierungsbilder = Flat frames
Lichtverschmutzung = Light pollution
Stärke = Strength
Sterne betonen = Enhance stars
KI-Entrauschen = AI denoise
Automatisch aufhellen = Auto brightness
Automatisch als = Automatically as
Legt das fertige Bild nach dem Stapeln neben den Aufnahmen ab = Saves the finished image next to your photos after stacking
Speichern … = Save …
Fertiges Bild speichern = Save the finished image
Erweiterte Einstellungen  ▸ = Advanced settings  ▸
Erweiterte Einstellungen  ▾ = Advanced settings  ▾
Modus = Mode
Verfahren = Method
Verzeichnung = Distortion
Farbraum = Color space
Aus den Bilddaten = From image data
Aus den Bilddaten: {} = From image data: {}
Objektiv = Lens
Sigma-Grenze = Sigma limit
Schlechte verwerfen = Reject poor frames
Übergang am Horizont = Horizon transition
Kometen-Effekt = Comet effect
Zeitraffer: Bilder/Frame = Time-lapse: images/frame
Zeitraffer: Schritt = Time-lapse: step
Video: Bilder/s = Video: frames/s
Stapeln = Stack
Abbrechen = Cancel
Vergleich Vorher = Compare: before
Vergleich Nachher = Compare: after
Zwischen Basisbild und gestapeltem Bild umschalten = Switch between the base image and the stacked image
Sternenbilder hinzufügen oder ins Fenster ziehen. = Add star images or drop them into the window.
Bilder wählen = Choose images
Bilder ({});;Alle Dateien (*) = Images ({});;All files (*)
Rot = Boden. Mit „Maske hinzufügen“ und „Maske löschen“ korrigieren. => Red = ground. Correct it with “Add mask” and “Erase mask”.
Projekt speichern = Save project
Projekt öffnen = Open project
Projekt (*.json) = Project (*.json)
DNG linear 16 Bit (*.dng) = DNG linear 16-bit (*.dng)
TIFF 16 Bit (*.tif) = TIFF 16-bit (*.tif)
TIFF 16 Bit (*.tiff) = TIFF 16-bit (*.tiff)
FITS 32 Bit (*.fits) = FITS 32-bit (*.fits)
PNG 16 Bit (*.png) = PNG 16-bit (*.png)
Ergebnis speichern = Save result
Das letzte Ergebnis ist noch nicht gespeichert. = The last result has not been saved yet.
Verwerfen = Discard
Die Hardware wird noch erkannt, bitte gleich noch einmal versuchen. = The hardware is still being detected, please try again in a moment.
neues KI-Modell = new AI model
Programmversion {} = program version {}
1 · AUFNAHMEN = 1 · PHOTOS
＋  Sternenbilder hinzufügen = ＋  Add star images
Oder Dateien ins Fenster ziehen = Or drop files into the window
Entfernen = Remove
2 · ART DER AUFNAHME = 2 · TYPE OF SHOT
3 · BILDLOOK = 3 · IMAGE LOOK
4 · SPEICHERN = 4 · SAVE
KI für Himmelserkennung = AI sky detection
Helligkeitsverläufe angleichen = Match brightness gradients
Nach Qualität gewichten = Weight by quality
Hotpixel entfernen = Remove hot pixels
Belichtung angleichen = Match exposure
Vignettierung homogenisieren = Homogenize vignetting
HDR-Streckung = HDR stretch
Hintergrund farbneutral = Neutral background
Farbrauschen mindern = Reduce color noise
Pixel zusammenfassen 2×2 = Merge pixels 2×2
Doppelte Auflösung (langsam) = Double resolution (slow)
Lücken in Startrails füllen = Fill gaps in star trails
Zeitraffer als MP4 = Time-lapse as MP4
Darks und Flats leeren = Clear darks and flats
✦ KI-Maske = ✦ AI mask
Himmel automatisch erkennen = Detect the sky automatically
Ansicht = View
Verschieben; Mausrad zoomt = Move; mouse wheel zooms
Maske hinzufügen = Add mask
Boden und alles, was nicht Himmel ist, rot übermalen; rechte Taste löscht = Paint the ground and everything that is not sky red; right button erases
Maske löschen = Erase mask
Rot wieder entfernen, wo Himmel ist = Remove red where there is sky
Pinselgröße = Brush size
Anleitung = Guide
So wird die Maske gemalt = How to paint the mask
Einpassen = Fit
Protokoll = Log
Die Objektivkorrektur wirkt nur bei RAW-Dateien. = Lens correction only works with RAW files.
Objektiv nicht erkannt. Bitte unter „Erweiterte Einstellungen“ auswählen. = Lens not recognized. Please choose it under “Advanced settings”.
Objektiv erkannt: {} = Lens detected: {}
Horizont anklicken: links setzt Punkte, rechts löscht sie. = Click along the horizon: left button sets points, right button removes them.
KI-Modell = AI model
Bitte mindestens zwei Sternenbilder hinzufügen. = Please add at least two star images.
Wohin sollen die Einzelbilder? = Where should the individual images go?
Diese Datei ist eine deiner Aufnahmen und wird nicht überschrieben. = This file is one of your photos and will not be overwritten.
Gespeichert: {} = Saved: {}
Fertig. Jetzt speichern oder an den RAW-Konverter übergeben. = Done. Save it now or hand it over to the RAW converter.
Fertig: {} = Done: {}
Download fehlgeschlagen: {} = Download failed: {}
Speichern fehlgeschlagen: {} = Saving failed: {}
Update verfügbar: {}. Menü ⋯, „Nach Updates suchen …“. = Update available: {}. Menu ⋯, “Check for updates …”.
{} Sternenbilder geladen. = {} star images loaded.
Hell = Light
Dunkel = Dark
Helles Design = Light theme
Dunkles Design = Dark theme
Zwischen hellem und dunklem Design wechseln = Switch between light and dark theme
Farben = Colors
Farbthema wählen = Choose a color theme
Switch to English = Auf Deutsch umschalten
Nachtblau = Midnight blue
Graphit = Graphite
Aurora = Aurora
Nebel = Nebula
Kupfer = Copper
Rotlicht (Nachtsicht) = Red light (night vision)
Tageslicht = Daylight
Schiefer = Slate
Salbei = Sage
Polarstern = Pole star
Türkis = Turquoise
Bernstein = Amber
Magenta = Magenta
Rubin = Ruby
Moos = Moss
Tiefschwarz (OLED) = Pure black (OLED)
Himmelblau = Sky blue
Rosé = Rosé
Mint = Mint
Aprikose = Apricot
Lavendel = Lavender
Sand = Sand
Mit PayPal spenden = Donate with PayPal
Adresse kopieren = Copy address
Adresse kopiert. = Address copied.
Der Browser ließ sich nicht öffnen. Bitte die Adresse in PayPal eingeben. = The browser could not be opened. Please enter the address in PayPal.
Schließen = Close
1 · Aufnahme = 1 · Photo
2 · Boden rot übermalen = 2 · Paint the ground red
3 · Fertig: alles außer Himmel ist rot = 3 · Done: everything except the sky is red
Prozessorkerne = Processor cores
Arbeitsspeicher = Memory
automatisch = automatic
{} (empfohlen) = {} (recommended)
Karte = Card
Grafikkarte testen = Test graphics card
Zwischendateien = Temporary files
neben den Aufnahmen = next to your photos
Ordner … = Folder …
Ordner für Zwischendateien = Folder for temporary files
Empfohlene Werte = Recommended values
Test läuft … = Testing …
GitHub-Projekt = GitHub project
Bei jedem Start nach Updates suchen = Check for updates at every start
Jetzt suchen = Check now
Programm aktualisieren = Update program
KI-Modell aktualisieren = Update AI model
RAW-Entwicklung und Sternsuche laufen immer auf dem Prozessor. = RAW development and star detection always run on the processor.
Benötigt wird ein aktueller Grafiktreiber mit Vulkan (Windows auch DirectX 12). = A current graphics driver with Vulkan is required (DirectX 12 also works on Windows).
Bitte das GitHub-Projekt in der Form name/projekt eintragen. = Please enter the GitHub project as name/project.
Test fehlgeschlagen – bitte beim Prozessor bleiben. {} = Test failed – please stay with the processor. {}
Noch nicht gesucht. = Not checked yet.
Es ist noch keine Update-Adresse hinterlegt. Trage das GitHub-Projekt ein, in dem die neuen Versionen veröffentlicht werden. = No update address has been set yet. Enter the GitHub project where new versions are published.
KI-Modell aktualisiert. = AI model updated.
Alles ist auf dem neuesten Stand. = Everything is up to date.
Installiert: Alignator {}, KI-Modell {} = Installed: Alignator {}, AI model {}
Neue Programmversion: {} = New program version: {}
Neues KI-Modell: {} = New AI model: {}
Ausrichten = aligning
KI = AI
Suchen … = Search …
{} Kameras (LibRaw {}). Dazu kommen alle Kameras, die DNG aufnehmen. = {} cameras (LibRaw {}), plus every camera that records DNG.
Prozessor: {} ({} Kerne/Threads) = Processor: {} ({} cores/threads)
Arbeitsspeicher: {} GB = Memory: {} GB
Grafikkarte: {} = Graphics card: {}
Gefundene Hardware = Detected hardware
keine nutzbare gefunden = none usable found
Version {} ({} Bit) = Version {} ({}-bit)
Ein Projekt von {} = A project by {}
Sterne ausrichten und stapeln = Align and stack stars
Boden einfrieren = Freeze ground
Akkumulieren (Licht addieren) = Accumulate (add light)
Nur ausrichten = Align only
Sigma-Clipping (beste Pixel) = Sigma clipping (best pixels)
Mittelwert = Mean
Basisbild: {} = Base image: {}
{} Sterne im Basisbild. = {} stars in the base image.
Höchstens {} Aufnahmen auf einmal. = At most {} photos at once.
{} Bilder werden gestapelt … = Stacking {} images …
  {}: {} Sterne, Breite {} px, Abweichung {} px =   {}: {} stars, width {} px, deviation {} px
  {}: {} Sterne, Breite {} px =   {}: {} stars, width {} px
Grafikkarte nicht nutzbar ({}) – der Prozessor rechnet. = Graphics card not usable ({}) – using the processor.
Grafikkarte ausgefallen ({}) – weiter mit dem Prozessor. = Graphics card failed ({}) – continuing with the processor.
Objektivkorrektur nicht möglich: {} = Lens correction not possible: {}
Objektivkorrektur: nur für RAW-Dateien, wird übersprungen. = Lens correction: RAW files only, skipped.
Objektivkorrektur: {} = Lens correction: {}
{} (nach Brennweite und Lichtstärke vermutet, bitte prüfen) = {} (guessed from focal length and aperture, please check)
Zeitrafferbild {}/{} = Time-lapse frame {}/{}
  Verworfen (Qualität {}): {} =   Rejected (quality {}): {}
  Streifen (z. B. Flugzeuge, Satelliten) in {} Bild(ern) ausgeblendet. =   Streaks (e.g. aircraft, satellites) removed in {} image(s).
  ÜBERSPRUNGEN (nicht ausrichtbar): {} =   SKIPPED (cannot be aligned): {}
Nachbearbeitung … = Post-processing …
KI-Entrauschen ({}) … = AI denoise ({}) …
Prozessor = processor
Himmelsmaske wird mit der Sternbewegung verfeinert … = Refining the sky mask using star motion …
Himmel wird erkannt … = Detecting the sky …
Aus FITS wird kein Video erzeugt. = No video is made from FITS files.
ffmpeg meldet einen Fehler, eingebauter Ersatz wird benutzt. = ffmpeg reported an error, using the built-in replacement.
Video: {} = Video: {}
Video konnte nicht erzeugt werden – nur Einzelbilder gespeichert. = The video could not be created – only individual frames were saved.
Mindestens zwei Sternaufnahmen auswählen. = Select at least two star images.
Unbekannter Modus oder unbekanntes Verfahren. = Unknown mode or method.
Die Ausgabedatei darf keine Eingabedatei überschreiben. = The output file must not overwrite an input file.
Für die Grenzlinie mindestens zwei Punkte setzen. = Set at least two points for the horizon line.
Keine Maskendatei angegeben bzw. nichts gemalt. = No mask file given or nothing painted.
Abgebrochen. = Cancelled.
Bitte warten, bis das Stapeln fertig ist. = Please wait until stacking has finished.
Zeitraffer geht nicht mit 'Nur ausrichten'. = Time-lapse does not work with 'Align only'.
Zu wenige Sterne im Basisbild. Himmelsmaske oder Aufnahmen prüfen. = Too few stars in the base image. Check the sky mask or the photos.
Weniger als zwei verwendbare Bilder. = Fewer than two usable images.
Weniger als zwei Bilder ließen sich ausrichten. = Fewer than two images could be aligned.
Ausgerichtete Bilder in: {} = Aligned images in: {}
Zeitraffer: Fenster ist größer als die Bildanzahl. = Time-lapse: window is larger than the number of images.
Zeitraffer in: {} = Time-lapse in: {}
Ausgabe muss TIFF, FITS, JPEG, PNG oder DNG sein. = Output must be TIFF, FITS, JPEG, PNG or DNG.
Abweichende Bildgröße: {} = Different image size: {}
Der Update-Server meldet Fehler {}. = The update server reports error {}.
Update installiert. Bitte Alignator neu starten. = Update installed. Please restart Alignator.
Unsichere Update-Adresse abgelehnt. = Insecure update address rejected.
Zu diesem Update fehlt die Prüfsumme – aus Sicherheitsgründen abgebrochen. = This update has no checksum – cancelled for security reasons.
Keine Verbindung zum Update-Server. = No connection to the update server.
Die geladene Datei ist beschädigt (Prüfsumme falsch). = The downloaded file is damaged (wrong checksum).
Das neue KI-Modell lässt sich nicht laden und wurde verworfen. = The new AI model cannot be loaded and was discarded.
Die Installation wurde nicht freigegeben. Die Datei liegt hier: {} = The installation was not authorized. The file is here: {}
Installation fehlgeschlagen: {} = Installation failed: {}
Dieses GitHub-Projekt gibt es nicht oder es ist nicht öffentlich. = This GitHub project does not exist or is not public.
GitHub nimmt gerade keine weiteren Abfragen an. Bitte in einer Stunde noch einmal versuchen. = GitHub is not accepting more requests right now. Please try again in an hour.
In dem GitHub-Projekt ist noch kein Installationspaket veröffentlicht. = The GitHub project has not published an installation package yet.
Für deine Art der Installation liegt dort noch kein Paket. = There is no package for your kind of installation yet.
Alignator läuft hier ohne Installationspaket. Bitte die neue Version von Hand laden. = Alignator is running without an installation package here. Please download the new version by hand.
Die neue Version liegt hier: {}. Zum Einspielen im Terminal: {} = The new version is here: {}. To install it, run in a terminal: {}
Update geladen. Es wird beim Schließen von Alignator eingespielt. = Update downloaded. It will be installed when Alignator closes.
Hier fehlt pkexec für die Freigabe. Bitte im Terminal ausführen: {} = pkexec is missing here. Please run in a terminal: {}
Jetzt aktualisieren = Update now
Alignator neu starten = Restart Alignator
Updates automatisch einspielen = Install updates automatically
AppImage und Windows aktualisieren sich dann von selbst. Bei deb und rpm fragt das System vorher nach deinem Passwort. = AppImage and Windows then update by themselves. With deb and rpm the system asks for your password first.
Quelle auf GitHub = Source on GitHub
Im Browser öffnen = Open in browser
name/projekt = name/project
Alignator {} ist da = Alignator {} is here
Installiert: Alignator {} = Installed: Alignator {}
Installiert ist Version {}. = Version {} is installed.
Neueste Version auf GitHub: {} = Latest version on GitHub: {}
Suche nach Updates … = Checking for updates …
Wird geladen und eingespielt … = Downloading and installing …
Alignator {} ist eingespielt und startet beim nächsten Mal. = Alignator {} is installed and will start next time.
Update abgebrochen. = Update cancelled.
⇩  KI-Inhalte laden und installieren = ⇩  Download and install AI content
✓  KI-Inhalte installiert = ✓  AI content installed
Lädt alle KI-Modelle für bessere Himmelserkennung (176 MB) und hält sie aktuell = Downloads all AI models for better sky detection (176 MB) and keeps them up to date
KI-Inhalte = AI content
Himmelserkennung = Sky detection
Große Himmelserkennung (176 MB) = Large sky detection (176 MB)
Die KI rechnet nur auf deinem Rechner. Es werden keine Bilder übertragen. = The AI runs only on your computer. No images are transferred.
Erneut versuchen = Try again
Laden und installieren = Download and install
Große Himmelserkennung entfernen = Remove large sky detection
✓ installiert (Version {}) = ✓ installed (version {})
✓ installiert = ✓ installed
nicht installiert = not installed
fehlt = missing
wird geladen … = downloading …
KI-Inhalte werden geladen und installiert … = Downloading and installing AI content …
Alle KI-Inhalte sind installiert und werden ab sofort benutzt. = All AI content is installed and in use from now on.
Entfernt. Es wird wieder die mitgelieferte Himmelserkennung benutzt. = Removed. The built-in sky detection is used again.
Download fehlgeschlagen. Bitte die Internetverbindung prüfen. = Download failed. Please check your internet connection.
Grafikkarte (GPU) gemeinsam mit dem Prozessor benutzen = Use the graphics card (GPU) together with the processor
nichts, sie würde nur aufhalten = nothing, it would only slow things down
Ergebnis stimmt. Tempo der Karte allein, verglichen mit dem ganzen Prozessor: Stapeln {}×, Ausrichten {}×, KI-Entrauschen {}×. Gemeinsam mit dem Prozessor arbeitet sie an: {}. = Result is correct. Speed of the card alone compared to the whole processor: stacking {}×, aligning {}×, AI denoise {}×. Together with the processor it works on: {}.
Grafikkarte {}: eingeschaltet, sie arbeitet beim Stapeln mit. = Graphics card {}: switched on, it helps with stacking.
Grafikkarte {}: funktioniert, würde diesen Rechner aber nur aufhalten. = Graphics card {}: works, but would only slow this computer down.
Grafikkarte {}: Test fehlgeschlagen, der Prozessor rechnet allein. {} = Graphics card {}: test failed, the processor works alone. {}
Grafikkarte {}: {} des Stapelns, {} von {} Bildern ausgerichtet, {} des KI-Entrauschens = Graphics card {}: {} of the stacking, {} of {} images aligned, {} of the AI denoising
Grafikkarte {}: {} des Stapelns, {} von {} Bildern ausgerichtet = Graphics card {}: {} of the stacking, {} of {} images aligned
Grafikkarte {}: {} des Stapelns = Graphics card {}: {} of the stacking
Grafikkarte {}: bei dieser Aufnahmeart nicht gebraucht = Graphics card {}: not needed for this type of shot
KI-Entrauschen (Prozessor und {}) … = AI denoise (processor and {}) …
Die Abfrage der Grafikkarte ist abgestürzt. Bitte den Grafiktreiber aktualisieren. = Querying the graphics card crashed. Please update the graphics driver.
Bitte den aktuellen Grafiktreiber von Intel, AMD oder NVIDIA installieren. = Please install the current graphics driver from Intel, AMD or NVIDIA.
Linux meldet keine Grafikkarte von Intel, AMD oder NVIDIA. = Linux reports no Intel, AMD or NVIDIA graphics card.
{} ist da, aber dein Benutzer darf nicht darauf zugreifen. Abhilfe: {}, danach neu anmelden. = {} is present, but your user may not access it. Fix: {}, then log in again.
{} ist da, aber ohne Vulkan-Treiber in der Flatpak-Umgebung. Abhilfe: {} = {} is present, but without a Vulkan driver in the Flatpak environment. Fix: {}
{} ist da, aber Vulkan antwortet nicht. Bitte den NVIDIA-Treiber samt Vulkan-Teil neu installieren. = {} is present, but Vulkan does not respond. Please reinstall the NVIDIA driver including its Vulkan part.
{} ist da, aber Vulkan ist nicht installiert. Abhilfe: {} = {} is present, but Vulkan is not installed. Fix: {}
{} ist da, aber ohne passenden Vulkan-Treiber. Abhilfe: {} = {} is present, but without a matching Vulkan driver. Fix: {}
KI-Maske: höchste Genauigkeit (mehrere KIs) = AI mask: highest precision (several AIs)
KI lernt aus meinen Maskenkorrekturen = AI learns from my mask corrections
Gelerntes vergessen … = Forget what was learned …
Mehrere KIs bestimmen die Maske, das dauert etwas länger. = Several AIs determine the mask, this takes a little longer.
Eine KI bestimmt die Maske: schneller, aber gröber. = One AI determines the mask: faster but coarser.
Die KI hat noch nichts aus deinen Masken gelernt. = The AI has not learned anything from your masks yet.
Die KI hat aus {} deiner Masken gelernt. Alles vergessen? = The AI has learned from {} of your masks. Forget everything?
Vergessen. Es gilt wieder die ursprüngliche KI. = Forgotten. The original AI applies again.
Die KI hat deine Korrektur gelernt (Masken bisher: {}). = The AI has learned your correction (masks so far: {}).
Die KI hat deine Korrektur gelernt (Masken bisher: {}), ändert ihr Urteil aber erst nach weiteren Beispielen. = The AI has learned your correction (masks so far: {}) but will only change its judgement after more examples.
Mehrere KIs verfeinern die Maske … = Several AIs are refining the mask …
KI-Team für genaue Masken = AI team for precise masks
Buy me a Coffee = Buy me a Coffee
Exif-Daten … = Exif data …
Exif-Daten = Exif data
Angezeigtes Bild = Displayed image
Gestapeltes Bild = Stacked image
Datei = File
Kamera = Camera
Brennweite = Focal length
Blende = Aperture
ISO-Wert = ISO
Weißabgleich = White balance
Verschlusszeit = Shutter speed
Aufnahmen = Frames
Gesamte Belichtungszeit = Total exposure time
Gesamte Belichtungszeit: {} = Total exposure time: {}
{} von {} Bildern gestapelt = {} of {} images stacked
Belichtungszeit steht nicht in den Dateien = Exposure time is not stored in the files
Gestapelte Bilder = Stacked images
Bilder anzeigen = Show images
Alignator deinstallieren … = Uninstall Alignator …
Alignator deinstallieren = Uninstall Alignator
Diese Kopie wurde aus dem Quellcode gestartet und ist nicht installiert. Zum Entfernen genügt es, ihren Ordner zu löschen. = This copy was started from the source code and is not installed. To remove it, simply delete its folder.
Alignator ist als Flatpak installiert. Entfernen lässt es sich im Softwaremanager oder mit diesem Befehl im Terminal: = Alignator is installed as a Flatpak. Remove it in your software manager or with this command in a terminal:
Entfernt werden das Programm, der Eintrag im Startmenü und die Verknüpfungen. Deine Fotos und gestapelten Bilder bleiben erhalten. = This removes the program, its menu entry and the shortcuts. Your photos and stacked images are kept.
Auch meine Einstellungen, das Gelernte und geladene KI-Dateien löschen = Also delete my settings, learned corrections and downloaded AI files
Deinstallieren = Uninstall
Alignator wird entfernt … = Removing Alignator …
Alignator wurde entfernt. = Alignator has been removed.
Abgebrochen. Es wurde nichts entfernt. = Cancelled. Nothing was removed.
Deinstallation fehlgeschlagen: {} = Uninstalling failed: {}
Alignator wurde entfernt und wird jetzt beendet. = Alignator has been removed and will now close.
Milchstraße hervorheben: In diesem Himmel ist keine Milchstraße zu erkennen. = Enhance Milky Way: no Milky Way can be recognised in this sky.
Milchstraße hervorheben: Die KI hat sie erkannt, bis zu {} % der Himmelshelligkeit. = Enhance Milky Way: the AI recognised it, up to {} % of the sky brightness.
Zeigt, welche Aufnahmen im fertigen Bild stecken = Shows which frames went into the finished image
nicht verwendet = not used
Warum ein Bild nicht verwendet wurde, steht im Protokoll. = The log explains why an image was not used.
Aufnahmezeit = Date taken
Bildgröße = Image size
Automatisch = Automatic
Manuell = Manual
etwa {} K = about {} K
noch nicht gespeichert = not saved yet
Es ist noch kein Bild gestapelt. Nach dem Stapeln stehen seine Daten rechts. = No image has been stacked yet. After stacking, its data appears on the right.
Noch keine Aufnahmen geladen. = No photos loaded yet.
Kopieren = Copy
RAW-Konverter einrichten … = Set up RAW converters …
RAW-Konverter einrichten = Set up RAW converters
Hier kannst du mehrere Programme eintragen. Bei mehreren fragt „An RAW-Konverter übergeben“, welches das fertige Bild öffnen soll. Das oberste ist dein Standard. = You can enter several programs here. If there are several, “Hand over to RAW converter” asks which one should open the finished image. The top one is your default.
Gefundenes hinzufügen = Add detected program
Als Standard = Make default
Übernehmen = Apply
Milchstraße hervorheben = Enhance Milky Way
An RAW-Konverter übergeben = Hand over to RAW converter
Öffnet das fertige Bild direkt in deinem RAW-Konverter = Opens the finished image directly in your RAW converter
In der Flatpak-Ausgabe fragt dein System beim Übergeben selbst, mit welchem Programm das Bild geöffnet werden soll. = In the Flatpak edition your system asks which program should open the image.
Programmdatei auswählen … = Choose program file …
Programmdatei auswählen = Choose program file
Unter Windows die .exe, unter Linux das Programm, ein AppImage oder eine .desktop-Datei = On Windows the .exe, on Linux the program, an AppImage or a .desktop file
Format = Format
DNG, wie eine RAW-Datei (empfohlen) = DNG, like a RAW file (recommended)
TIFF 16 Bit, falls das Programm kein DNG öffnet = 16-bit TIFF, if the program cannot open DNG
Noch kein Programm ausgewählt. = No program chosen yet.
Programme (*.exe *.bat *.cmd) = Programs (*.exe *.bat *.cmd)
Alle Dateien (*) = All files (*)
Das Programm wurde nicht gefunden: {} = The program was not found: {}
Diese Datei startet kein Programm: {} = This file does not start a program: {}
Diese Datei ist kein ausführbares Programm: {} = This file is not an executable program: {}
Das Programm ließ sich nicht starten: {} = The program could not be started: {}
Übergeben an {}: {} = Handed over to {}: {}
{} wurde gleich wieder beendet (Code {}). Bitte das Programm unter ⋯ prüfen. = {} closed again right away (code {}). Please check the program under ⋯.
Wo soll das Bild für den RAW-Konverter liegen? = Where should the image for the RAW converter go?
Der Ordner der Aufnahmen ist schreibgeschützt. = The folder with your photos is write-protected.
Das Bild ist für DNG zu groß. Bitte als FITS speichern. = The image is too large for DNG. Please save it as FITS.
Diese Ausgabe wird über Flatpak aktualisiert: flatpak update = This edition is updated through Flatpak: flatpak update
Kamera „{}“ ist nicht in der Lensfun-Datenbank. = Camera “{}” is not in the Lensfun database.
unbekannt = unknown
Für „{}“ gibt es keine Verzeichnungsdaten. = There is no distortion data for “{}”.
Lensfun ist auf diesem System nicht verfügbar. = Lensfun is not available on this system.
Das Objektiv steht nicht in den Bilddaten. Bitte in den erweiterten Einstellungen von Hand auswählen. = The image data does not name the lens. Please choose it manually in the advanced settings.
Die Brennweite fehlt in den Bilddaten. = The focal length is missing from the image data.
Darks und Flats sind bei diesem RAW-Format nicht möglich. = Darks and flats are not possible with this RAW format.
Dark-/Flat-Bilder passen nicht zur Größe der Aufnahmen. = Dark/flat frames do not match the size of the photos.
Dark-/Flat-Bilder müssen dasselbe Format (RAW bzw. TIFF/JPEG) wie die Sternaufnahmen haben. = Dark/flat frames must have the same format (RAW or TIFF/JPEG) as the star images.
Kalibrierbilder haben unterschiedliche Größen: {} = Calibration frames differ in size: {}
RAW-Datei nicht lesbar: {} = RAW file not readable: {}
Für RAW-Dateien fehlt die Bibliothek LibRaw. = The LibRaw library needed for RAW files is missing.
Ungültige FITS-Datei: {} = Invalid FITS file: {}
Datei nicht lesbar: {} = File not readable: {}
Unbekanntes Ausgabeformat: {} = Unknown output format: {}
Konnte nicht schreiben: {} = Could not write: {}
keine nutzbare Grafikkarte gefunden = no usable graphics card found
Maske nicht lesbar: {} = Mask not readable: {}
Zu wenig freier Speicherplatz für Zwischendateien ({} GB nötig). Unter „Leistung und Hardware“ lässt sich ein anderer Ordner wählen. = Not enough free disk space for temporary files ({} GB needed). You can choose another folder under “Performance and hardware”.
Zu wenig Speicher beim Stapeln. = Not enough memory while stacking.
Zu viele Bilder. = Too many images.
Alignator einrichten? = Set up Alignator?
Soll Alignator nach „Applications“ in deinem persönlichen Ordner kopiert und im Startmenü, auf dem Desktop und in der Startleiste eingetragen werden? = Copy Alignator to “Applications” in your home folder and add it to the start menu, the desktop and the dock?
Fehler: {} = Error: {}
"""

HOWTO_EN = """
<p><b>Red = everything that is not sky.</b> Ground, mountains, trees, houses and people must be masked
in red. The sky stays clear.</p>
<ol>
<li>Click <b>✦ AI mask</b> at the top: Alignator paints the ground red by itself.</li>
<li>If something is missing, choose <b>Add mask</b> and paint over ground, trees or houses in red.</li>
<li>If sky has turned red, choose <b>Erase mask</b> and wipe it away there.</li>
<li>Change the brush size with the slider. The mouse wheel zooms; zoom in for fine edges.</li>
</ol>
<p>The mask is needed for “Landscape + Milky Way”. A little too much red at the horizon is better than too
little. The right mouse button always does the opposite. To start over: menu ⋯, “Reset mask”.</p>
"""

DONATE_EN = """
<p style='font-size:17px'><b>Thank you for using Alignator!</b></p>
<p>Alignator is a personal project and is developed in my spare time. If you like the program, I would be
very happy if you bought me a coffee: any donation is welcome, no matter how large or small.</p>
<p>All donations go entirely into this project.</p>
<p>Clear skies!<br>Sascha Pape</p>
"""

PARTS_EN = """Contains: Python (PSF), Qt (LGPLv3), OpenCV (Apache 2.0) with FFmpeg (LGPL 2.1), numpy (BSD), LibRaw (LGPL 2.1), \
Lensfun (LGPLv3, data CC BY-SA 3.0), wgpu (MIT/Apache 2.0), tifffile (BSD), Pillow (MIT-CMU), the AI model \
“skyseg” by xiongzhu666 (MIT), “BiSeNet” by CoinCheung (MIT, trained with COCO-Stuff) and networks of its own \
for masks, Milky Way and denoising (trained among others with CC0 panoramas from Poly Haven and ambientCG). Parts of the code were written with AI \
assistance.

Licence: GPL-3.0-or-later (file LICENSE in the program folder). All licences and source code addresses: file QUELLEN \
and folder lizenzen in the program folder."""


def _load():
    exact, patterns = {}, []
    for line in TEXTS.strip("\n").split("\n"):
        de, en = line.split(" => ", 1) if " => " in line else line.split(" = ", 1)
        if "{}" in de:
            rx = "(.*?)".join(re.escape(p) for p in de.split("{}"))
            patterns.append((len(de.replace("{}", "")), re.compile(rx, re.S), en))
        else:
            exact[de] = en
    return exact, [(rx, en) for _, rx, en in sorted(patterns, key=lambda x: -x[0])]


EXACT, PATTERNS = _load()


def system_language():
    try:
        code = locale.getlocale()[0] or ""
    except ValueError:
        code = ""
    return "de" if not code or code in ("C", "POSIX") or code.lower().startswith(("de", "german")) else "en"


def set_language(code):
    global language
    language = code if code in ("de", "en") else system_language()


def tr(text):
    """Deutscher Text -> eingestellte Sprache; Unbekanntes bleibt unverändert."""
    if language == "de" or not text:
        return text
    if text in EXACT:
        return EXACT[text]
    for rx, en in PATTERNS:
        m = rx.fullmatch(text)
        if m:
            parts = en.split("{}")
            values = [tr(v) for v in m.groups()]
            return parts[0] + "".join(v + p for v, p in zip(values, parts[1:]))
    return text


def apply(widget):
    """Übersetzt alle Beschriftungen eines fertig aufgebauten Fensters."""
    if language == "de":
        return
    from .qt import QAbstractButton, QComboBox, QLabel, QLineEdit, QMenu, QSpinBox, QWidget
    for w in [widget] + widget.findChildren(QWidget):
        if w.toolTip():
            w.setToolTip(tr(w.toolTip()))
        if w.windowTitle():
            w.setWindowTitle(tr(w.windowTitle()))
        if isinstance(w, (QLabel, QAbstractButton)) and w.text():
            w.setText(tr(w.text()))
        elif isinstance(w, QComboBox):
            for i in range(w.count()):
                w.setItemText(i, tr(w.itemText(i)))
        elif isinstance(w, QLineEdit) and w.placeholderText():
            w.setPlaceholderText(tr(w.placeholderText()))
        elif isinstance(w, QSpinBox) and w.specialValueText():
            w.setSpecialValueText(tr(w.specialValueText()))
        if isinstance(w, QMenu):
            for action in w.actions():
                if action.text():
                    action.setText(tr(action.text()))

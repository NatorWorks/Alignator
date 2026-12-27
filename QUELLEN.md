# Fremde Bestandteile: Lizenzen und Quellcode

*Third-party components: licences and where to find their source code.*

Alignator steht unter der GPL 3 oder neuer (Datei `LICENSE`, Zusatzerlaubnis unten). Sein Quellcode liegt unter
https://github.com/NatorWorks/Alignator und bei jeder Veröffentlichung neben den Paketen. Die fertigen Pakete enthalten
außerdem die folgenden Bibliotheken, alle unverändert. Ihr Quellcode ist unter den genannten Adressen kostenlos
erhältlich. Die Lizenztexte liegen im Ordner `lizenzen`, die der Python-Pakete zusätzlich in deren `*.dist-info`-Ordnern.

| Bestandteil | Version | Lizenz | Quellcode |
|---|---|---|---|
| Python | 3.13.18 | PSF (`LICENSE.txt` im Python-Ordner) | https://github.com/python/cpython/tree/v3.13.18, gebaut mit https://github.com/astral-sh/python-build-standalone/tree/20261215 |
| Qt (64 Bit) | 6.12.1 | LGPL 3 (`LGPL-3.0.txt`) | https://download.qt.io/official_releases/qt/ oder https://github.com/qt, Stand `v6.12.1` |
| PySide6, Shiboken6 (64 Bit) | 6.12.1 | LGPL 3 (`LGPL-3.0.txt`) | https://github.com/pyside/pyside-setup/tree/v6.12.1 |
| ICU (Linux, für Qt) | 73 | Unicode/ICU (`ICU.txt`) | https://github.com/unicode-org/icu/tree/release-73-2 |
| Qt (32-Bit-Windows) | 5.15.2 | LGPL 3 (`LGPL-3.0.txt`) | https://download.qt.io/archive/qt/5.15/5.15.2/ oder https://github.com/qt, Stand `v5.15.2` |
| PyQt5 (32-Bit-Windows) | 5.15.11 | GPL 3 (`LICENSE`) | https://pypi.org/project/PyQt5/5.15.11/ |
| PyQt5-sip (32-Bit-Windows) | 12.20.2 | BSD 2-Clause | https://pypi.org/project/PyQt5-sip/12.20.2/ |
| xcb-util-cursor 0.1.6, -wm 0.4.1, -image 0.4.0, -keysyms 0.4.0, -renderutil 0.3.9, xcb-util 0.4.0 (Linux) | siehe links | MIT/X11 (`xcb-util.txt`) | https://xcb.freedesktop.org/dist/ |
| OpenCV | 5.1.0.95 | Apache 2.0 (`cv2/LICENSE.txt`, `cv2/LICENSE-3RD-PARTY.txt`) | https://github.com/opencv/opencv-python/tree/95 |
| FFmpeg (Linux, in OpenCV) | 9.0.2 | LGPL 2.1 (`LGPL-2.1.txt`) | https://github.com/FFmpeg/FFmpeg/tree/n9.0.2, Bauanleitung im Ordner `docker` von opencv-python |
| FFmpeg (Windows, in OpenCV) | 5.x | LGPL 2.1 (`LGPL-2.1.txt`) | https://github.com/opencv/opencv_3rdparty/tree/ffmpeg/5.x_20261026_src |
| OpenSSL (Linux, in FFmpeg) | 1.1.1w | OpenSSL/SSLeay (`OpenSSL-1.1.1.txt`) | https://github.com/openssl/openssl/tree/OpenSSL_1_1_1w |
| LibRaw | Stand 2dba476 | LGPL 2.1 (`LibRaw-COPYRIGHT.txt`, `LGPL-2.1.txt`) | https://github.com/LibRaw/LibRaw/tree/2dba476, gebaut mit `native/libraw_bauen.sh` |
| zlib | 1.3.1 | zlib (`zlib.txt`) | https://github.com/madler/zlib/tree/v1.3.1 |
| libjpeg-turbo | 3.2.2 | IJG/BSD (`libjpeg-turbo.txt`, `libjpeg-IJG.txt`) | https://github.com/libjpeg-turbo/libjpeg-turbo/tree/3.2.2 |
| Lensfun (64 Bit) | 0.3.4 | LGPL 3 (`LGPL-3.0.txt`), Objektivdaten CC BY-SA 3.0 (`CC-BY-SA-3.0.txt`) | https://github.com/lensfun/lensfun/tree/v0.3.4 |
| lensfunpy (64 Bit) | 1.18.0 | MIT | https://github.com/letmaik/lensfunpy/tree/v1.18.0 |
| numpy | 2.5.5 | BSD und andere | https://github.com/numpy/numpy/tree/v2.5.5 |
| Pillow | 13.0.0 | MIT-CMU | https://github.com/python-pillow/Pillow/tree/13.0.0 |
| tifffile | 2026.12.12 | BSD | https://pypi.org/project/tifffile/2026.12.12/ |
| certifi | 2026.11.20 | MPL 2.0 | https://pypi.org/project/certifi/2026.11.20/ |
| wgpu | 0.33.0 | BSD 2-Clause | https://pypi.org/project/wgpu/0.33.0/ |
| wgpu-native | 29.0.1.1 | MIT oder Apache 2.0 (`wgpu-native-MIT.txt`, `Apache-2.0.txt`) | https://github.com/gfx-rs/wgpu-native/tree/v29.0.1.1 |
| rendercanvas | 3.1.2 | BSD 2-Clause | https://pypi.org/project/rendercanvas/3.1.2/ |
| cffi | 2.1.1 | MIT-0 | https://pypi.org/project/cffi/2.1.1/ |
| pycparser | 3.12 | BSD 3-Clause | https://pypi.org/project/pycparser/3.12/ |
| MinGW-w64-Laufzeit (Windows) | – | siehe `mingw-w64-runtime.txt` | https://www.mingw-w64.org/ |
| Startprogramm im AppImage | continuous | MIT (`AppImage-runtime.txt`), enthält u. a. libfuse (LGPL 2.1) | https://github.com/AppImage/type2-runtime |

Alle Bibliotheken unter der LGPL liegen als eigene Dateien im Programmordner und lassen sich durch eigene, passende
Fassungen ersetzen.

## KI-Modelle

| Modell | Lizenz | Herkunft |
|---|---|---|
| `skyseg_small.onnx` | MIT (`alignator/models/LICENSE-skyseg.txt`) | xiongzhu666, https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing |
| `himmel_breit.onnx` | MIT (`alignator/models/LICENSE-bisenet.txt`) | CoinCheung, https://github.com/CoinCheung/BiSeNet, trainiert mit COCO-Stuff (Beschriftungen CC BY 4.0) |
| `entrauschen`, `vordergrund.onnx`, `lupe.onnx`, `milchstrasse.onnx` | GPL 3 oder neuer | eigene Netze, trainiert mit den Skripten in `tools` an berechneten Szenen, CC0-Panoramen (Poly Haven, ambientCG) und Fotos von Sascha Pape |
| großes Himmelsmodell (nur auf Wunsch nachgeladen, nicht in den Paketen) | MIT | https://huggingface.co/JianyuanWang/skyseg |

## Zusatzerlaubnis für OpenSSL (GPL 3, Abschnitt 7)

Das in OpenCV enthaltene FFmpeg nutzt unter Linux OpenSSL 1.1.1, dessen Lizenz sich mit der GPL nicht verträgt. Deshalb
gilt für Alignator zusätzlich:

> Additional permission under GNU GPL version 3 section 7: If you modify this Program, or any covered work, by linking
> or combining it with the OpenSSL project's "OpenSSL" library (or a modified version of that library), containing parts
> covered by the terms of the OpenSSL or SSLeay licenses, the licensors of this Program grant you additional permission
> to convey the resulting work.

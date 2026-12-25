"""Erzeugt PNG- und ICO-Symbole aus daten/alignator.svg."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PIL import Image
from PySide6.QtCore import QRectF
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "alignator", "daten")
app = QGuiApplication([])
svg = QSvgRenderer(os.path.join(folder, "alignator.svg"))
img = QImage(256, 256, QImage.Format_ARGB32)
img.fill(0)
painter = QPainter(img)
painter.setRenderHint(QPainter.Antialiasing)
svg.render(painter, QRectF(0, 0, 256, 256))
painter.end()
png = os.path.join(folder, "alignator.png")
img.save(png)
Image.open(png).save(os.path.join(folder, "alignator.ico"),
                     sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])

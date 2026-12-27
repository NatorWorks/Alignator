"""Farbthemen in Hell und Dunkel. Jedes Thema besteht aus wenigen Farben."""
from types import SimpleNamespace


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def mix(a, b, t):
    """Mischt zwei Farben: t=0 ergibt a, t=1 ergibt b."""
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(_hex(a), _hex(b)))


def contrast(a, b):
    """Kontrastverhältnis nach WCAG (ab 4,5 gut lesbar)."""
    def light(c):
        v = [x / 255 for x in _hex(c)]
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    x, y = sorted((light(a), light(b)), reverse=True)
    return (x + 0.05) / (y + 0.05)


def _theme(name, dark, back, side, button, border, text, muted, accent, on_accent="#ffffff"):
    away = "#ffffff" if dark else "#000000"
    return SimpleNamespace(
        name=name, dark=dark, back=back, side=side, button=button, border=border, text=text, muted=muted,
        accent=accent, on_accent=on_accent, hover=mix(button, away, 0.06), accent_hover=mix(accent, away, 0.12),
        selected=mix(button, accent, 0.28), field=mix(side, back, 0.75) if dark else "#ffffff",
        canvas="#08090d" if dark else mix(back, "#000000", 0.10), disabled=mix(muted, side, 0.45),
        check=mix(border, text, 0.25))


THEMES = {
    "nachtblau": _theme("Nachtblau", True, "#0f1117", "#171a23", "#232735", "#2e3344", "#e6e8ee", "#8b93a7", "#4a69e6"),
    "graphit": _theme("Graphit", True, "#121212", "#1b1b1b", "#292929", "#383838", "#ececec", "#9a9a9a", "#5d6b7a"),
    "aurora": _theme("Aurora", True, "#0b1412", "#11201c", "#1b302a", "#28443c", "#e3f1ec", "#87a89e", "#127a5c"),
    "nebel": _theme("Nebel", True, "#120f1a", "#1b1727", "#2a243b", "#3a3350", "#ece8f5", "#9d94b5", "#7a56d8"),
    "kupfer": _theme("Kupfer", True, "#16110d", "#201915", "#31261f", "#45362c", "#f3eae2", "#b09c8b", "#b0581c"),
    "polarstern": _theme("Polarstern", True, "#0a1118", "#101a24", "#1a2937", "#28405a", "#e3eef7", "#86a0b8", "#17739c"),
    "tuerkis": _theme("Türkis", True, "#07130f", "#0c1d1d", "#152f30", "#1f4647", "#def4f3", "#7fabaa", "#0f7a7d"),
    "bernstein": _theme("Bernstein", True, "#14110a", "#1d1910", "#2d2718", "#423921", "#f6eed8", "#b3a57f", "#e0a526", "#1d1607"),
    "magenta": _theme("Magenta", True, "#150c14", "#20131e", "#33202f", "#4a2f45", "#f7e8f3", "#b793ad", "#b8358c"),
    "rubin": _theme("Rubin", True, "#150c0e", "#201316", "#331f24", "#4b2d34", "#f7e7ea", "#b8939a", "#c0344f"),
    "moos": _theme("Moos", True, "#0f120a", "#181c10", "#272d1b", "#3a4328", "#edf1df", "#a0a986", "#546d1a"),
    "schwarz": _theme("Tiefschwarz (OLED)", True, "#000000", "#070707", "#171717", "#2b2b2b", "#f2f2f2", "#9b9b9b", "#3d62e0"),
    "rotlicht": _theme("Rotlicht (Nachtsicht)", True, "#0a0000", "#120202", "#240606", "#3d0c0c", "#ff6b5e", "#cf564a", "#8f1414", "#ffd2cc"),
    "tageslicht": _theme("Tageslicht", False, "#eef1f6", "#fafbfd", "#e6eaf2", "#cbd2df", "#1b2130", "#596378", "#2f56d9"),
    "schiefer": _theme("Schiefer", False, "#ebedef", "#f7f8f9", "#e2e5e8", "#c7ccd1", "#1f2429", "#5a636c", "#44525f"),
    "salbei": _theme("Salbei", False, "#ebf1ec", "#f8fbf8", "#dfe9e1", "#c2d2c6", "#1b2a20", "#52665a", "#2b7048"),
    "lavendel": _theme("Lavendel", False, "#f0edf7", "#fbfafe", "#e6e1f3", "#cec6e3", "#241d36", "#635a7a", "#6844bd"),
    "sand": _theme("Sand", False, "#f4efe6", "#fdfaf4", "#ebe3d4", "#d5c9b3", "#2e2618", "#6b5f4a", "#93501a"),
    "himmelblau": _theme("Himmelblau", False, "#e8f2f9", "#f8fcff", "#dcebf6", "#bdd5e6", "#12263a", "#4c667c", "#0f6ba8"),
    "rose": _theme("Rosé", False, "#f8edf0", "#fffafb", "#f3e0e5", "#e0c4cc", "#33191f", "#775660", "#b23a5b"),
    "mint": _theme("Mint", False, "#e8f5f1", "#f8fdfb", "#d9ede6", "#b9d8cd", "#112b24", "#4a695f", "#0d7262"),
    "aprikose": _theme("Aprikose", False, "#fbf0e7", "#fffbf7", "#f6e3d3", "#e6c9b1", "#33200f", "#775c45", "#b04a12"),
}
DEFAULT_DARK, DEFAULT_LIGHT = "nachtblau", "tageslicht"


def get(name):
    return THEMES.get(name, THEMES[DEFAULT_DARK])


def palette(name):
    """Grundfarben für alles, was die Formatvorlage nicht nennt; sonst gälten dort die Systemfarben."""
    from .qt import QColor, QPalette
    t, p = get(name), QPalette()
    for role, colour in (("Window", t.side), ("WindowText", t.text), ("Base", t.field), ("AlternateBase", t.field),
                         ("Text", t.text), ("Button", t.button), ("ButtonText", t.text), ("BrightText", t.text),
                         ("ToolTipBase", t.button), ("ToolTipText", t.text), ("PlaceholderText", t.muted),
                         ("Highlight", t.selected), ("HighlightedText", t.text), ("Link", t.accent),
                         ("Light", t.hover), ("Midlight", t.hover), ("Mid", t.border), ("Dark", t.border)):
        p.setColor(getattr(QPalette, role), QColor(colour))
    for role in ("WindowText", "Text", "ButtonText"):
        p.setColor(QPalette.Disabled, getattr(QPalette, role), QColor(t.disabled))
    return p


def stylesheet(name):
    t = get(name)
    return f"""
* {{ font-size: 13px; color: {t.text}; }}
QMainWindow, QWidget#root {{ background: {t.back}; }}
QWidget#side, QScrollArea, QWidget#sidebody {{ background: {t.side}; border: none; }}
QLabel {{ background: transparent; }}
QLabel#title {{ font-size: 21px; font-weight: 600; }}
QLabel#step {{ color: {t.muted}; font-size: 11px; font-weight: 700; margin-top: 10px; }}
QLabel#hint {{ color: {t.muted}; }}
QWidget#summary {{ background: {t.side}; border: 1px solid {t.accent}; border-radius: 8px; }}
QLabel#figure {{ font-size: 15px; font-weight: 600; }}
QPushButton, QToolButton {{ background: {t.button}; border: 1px solid {t.border}; border-radius: 8px;
    padding: 7px 10px; }}
QPushButton:hover, QToolButton:hover {{ background: {t.hover}; }}
QPushButton:checked, QToolButton:checked {{ background: {t.selected}; border-color: {t.accent}; }}
QPushButton:disabled {{ color: {t.disabled}; }}
QPushButton#primary {{ background: {t.accent}; color: {t.on_accent}; border: none; font-size: 15px;
    font-weight: 600; padding: 12px; }}
QPushButton#primary:hover {{ background: {t.accent_hover}; }}
QPushButton#primary:disabled {{ background: {t.border}; color: {t.muted}; }}
QPushButton#preset {{ text-align: left; padding: 10px 14px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {t.check}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    height: 0; background: none; }}
QCheckBox {{ background: transparent; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {t.check}; border-radius: 4px;
    background: {t.field}; }}
QCheckBox::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; }}
QListWidget, QPlainTextEdit {{ background: {t.field}; border: 1px solid {t.border}; border-radius: 8px; }}
QTreeView, QListView {{ background: {t.field}; alternate-background-color: {t.field};
    selection-background-color: {t.selected}; selection-color: {t.text}; }}
QHeaderView, QHeaderView::section {{ background: {t.button}; color: {t.text}; border: none; }}
QHeaderView::section {{ border-right: 1px solid {t.border}; padding: 4px 6px; }}
QFileDialog QToolButton {{ padding: 4px; }}
QListWidget::item {{ padding: 3px 6px; }}
QListWidget::item:selected {{ background: {t.selected}; color: {t.text}; }}
QComboBox, QSpinBox, QDoubleSpinBox {{ background: {t.button}; border: 1px solid {t.border};
    border-radius: 6px; padding: 4px 8px; }}
QComboBox QAbstractItemView {{ background: {t.button}; selection-background-color: {t.selected};
    selection-color: {t.text}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QProgressBar {{ background: {t.button}; border: none; border-radius: 4px; max-height: 8px; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: 4px; }}
QSlider {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {t.accent}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QDialog, QMessageBox {{ background: {t.side}; }}
QLineEdit {{ background: {t.field}; border: 1px solid {t.border}; border-radius: 6px; padding: 5px 8px; }}
QGraphicsView {{ background: {t.canvas}; border: none; border-radius: 10px; }}
QMenu {{ background: {t.button}; border: 1px solid {t.border}; }}
QMenu::item {{ padding: 6px 24px 6px 12px; background: transparent; }}
QMenu::item:selected {{ background: {t.selected}; }}
QMenu::item:disabled {{ color: {t.muted}; }}
QMenu::separator {{ height: 1px; background: {t.border}; margin: 4px 8px; }}
QToolTip {{ background: {t.button}; color: {t.text}; border: 1px solid {t.border}; }}
"""

"""Dauerhafte Programmeinstellungen (Hardware, Updates)."""
import json
import os

DEFAULTS = {"cores": 0, "gpu": False, "gpu_name": "", "ram_mb": 0, "update_check": True, "update_auto": True,
            "update_repo": "", "auto_save": False, "save_format": "tif", "language": "", "theme": "nachtblau",
            "theme_dark": "nachtblau", "theme_light": "tageslicht", "temp_dir": "", "gpu_tested": "",
            "gpu_use": {}, "gpu_setup": "", "ai_team": True, "ai_learn": True, "converter": "", "converter_format": "dng",
            "converters": []}


def folder():
    base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") \
        or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "alignator")


def load():
    values = {k: v.copy() if isinstance(v, (dict, list)) else v for k, v in DEFAULTS.items()}
    try:
        with open(os.path.join(folder(), "einstellungen.json"), encoding="utf-8") as f:
            data = json.load(f)
        values.update({k: v for k, v in data.items()
                       if k in DEFAULTS and isinstance(v, type(DEFAULTS[k]))})
    except (OSError, ValueError, AttributeError):
        pass
    return values


def save(values):
    try:
        os.makedirs(folder(), exist_ok=True)
        path = os.path.join(folder(), "einstellungen.json")
        with open(path + ".neu", "w", encoding="utf-8") as f:
            json.dump(values, f, indent=2, ensure_ascii=False)
        os.replace(path + ".neu", path)
    except OSError:
        pass  # Einstellungen gelten dann nur für diese Sitzung

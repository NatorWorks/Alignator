"""Die Angaben in QUELLEN.md müssen zu den gebauten Paketen passen."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = (ROOT / "QUELLEN.md").read_text(encoding="utf-8")


def test_every_library_is_pinned_and_listed():
    for name in ("requirements.txt", "requirements-win32.txt"):
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                package, version = line.split("==")
                assert version in TEXT, line


def test_native_parts_are_listed():
    script = (ROOT / "native/libraw_bauen.sh").read_text(encoding="utf-8")
    for key in ("LIBRAW_STAND", "ZLIB_TAG", "JPEG_TAG"):
        assert re.search(key + r"=([^;\s]+)", script).group(1) in TEXT
    build = (ROOT / "paket/bauen.sh").read_text(encoding="utf-8")
    assert re.search(r"PY=([\d.]+)", build).group(1) in TEXT and re.search(r"PBS_TAG=(\d+)", build).group(1) in TEXT


def test_license_files_exist():
    for name in re.findall(r"`([\w.-]+\.txt)`", TEXT):
        assert name == "LICENSE.txt" or (ROOT / "lizenzen" / name).stat().st_size > 500, name

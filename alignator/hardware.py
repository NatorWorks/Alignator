"""Erkennt Prozessor, Arbeitsspeicher und Grafikkarten und verwaltet die Kernzahl."""
import os
import platform
import sys
from concurrent.futures import ThreadPoolExecutor

_cores = 0


def logical_cores():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return os.cpu_count() or 1


def recommended_cores():
    """Ausgewogen: fast alles nutzen, aber den Rechner bedienbar lassen."""
    n = logical_cores()
    return n if n <= 2 else n - 1 if n <= 8 else n - 2


def cores():
    return _cores or recommended_cores()


def set_cores(n):
    """0 = empfohlene Zahl."""
    global _cores
    _cores = max(0, min(int(n or 0), logical_cores()))


def cpu_name():
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unbekannt"


def total_ram():
    from .store import memory_info
    return memory_info()[0]


def parallel(func, count, block=128):
    """Ruft func(y0, y1) für Zeilenblöcke auf allen eingestellten Kernen auf."""
    n = cores()
    ranges = [(y, min(y + block, count)) for y in range(0, count, block)]
    if n == 1 or len(ranges) == 1:
        return [func(a, b) for a, b in ranges]
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(lambda r: func(*r), ranges))

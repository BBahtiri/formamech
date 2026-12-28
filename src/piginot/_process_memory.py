"""How much memory this process holds: now, and at most while a call runs."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import TracebackType

_STATM = Path("/proc/self/statm")
_MIB = 1024.0 * 1024.0


def _windows_rss_mb() -> float:
    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    # Without the types, ctypes cuts the 64-bit process handle to 32 bits.
    windll = ctypes.windll  # type: ignore[attr-defined,unused-ignore]
    windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    windll.psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_ulong,
    ]
    windll.psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    if not windll.psapi.GetProcessMemoryInfo(
        windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        return 0.0
    return float(counters.WorkingSetSize) / _MIB


def get_process_rss_mb() -> float:
    """Return the memory (resident set size, MiB) that this process holds now.

    Not ``ru_maxrss``, which is the highest value since the process started and never
    falls: a limit on it refuses every later call once one call went over. Returns 0.0
    where the memory cannot be read.
    """
    try:
        if sys.platform == "win32":
            return _windows_rss_mb()
        if _STATM.exists():
            pages = int(_STATM.read_text(encoding="ascii").split()[1])
            return float(pages * os.sysconf("SC_PAGE_SIZE")) / _MIB
        # macOS has no /proc; ps gives KiB.
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True,
            check=True,
            text=True,
            timeout=5.0,
        )
        return float(out.stdout) / 1024.0
    except (
        OSError,
        ValueError,
        IndexError,
        AttributeError,
        subprocess.SubprocessError,
    ):
        return 0.0


class PeakMemory:
    """Follow the memory of this process while a ``with`` block runs.

    ``peak_mb`` is the highest value seen. Memory that is taken and given back between
    two looks (0.05 s apart, 0.5 s where each look starts ``ps``) is not seen.
    """

    def __init__(self) -> None:
        self.peak_mb = 0.0
        self._every_s = 0.05 if sys.platform == "win32" or _STATM.exists() else 0.5
        self._done = threading.Event()
        self._watcher = threading.Thread(
            target=self._watch, name="formamech-peak-memory", daemon=True
        )

    def _look(self) -> None:
        self.peak_mb = max(self.peak_mb, get_process_rss_mb())

    def _watch(self) -> None:
        while not self._done.wait(self._every_s):
            self._look()

    def __enter__(self) -> PeakMemory:
        self._look()
        self._watcher.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._done.set()
        self._watcher.join()
        self._look()


__all__ = ("PeakMemory", "get_process_rss_mb")

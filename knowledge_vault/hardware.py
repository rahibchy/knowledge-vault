"""Pick a local model that fits this computer, and download it through Ollama."""

import ctypes
import json
import os
import sys
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Recommendation:
    model: str
    size_gb: float
    reason: str


# Measured on the sample questions (see eval/): gemma3:4b answered most accurately of the small models tried.
TIERS = [
    (6, Recommendation("gemma3:1b", 0.8, "fits in under 6 GB of memory")),
    (12, Recommendation("gemma3:4b", 3.3, "the most accurate small model in our tests; needs about 6 GB free")),
    (24, Recommendation("gemma3:4b", 3.3, "the most accurate small model in our tests")),
    (10_000, Recommendation("gemma3:12b", 8.1, "a larger, more accurate model for computers with 24 GB or more")),
]


def total_memory_gb() -> float:
    try:
        if sys.platform == "win32":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
                            ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                            ("available_extended", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.total / 1024 ** 3
        if sys.platform == "darwin":
            import subprocess
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1024 ** 3
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    except Exception:
        return 8.0  # unknown: assume a modest laptop


def recommend(memory_gb: float | None = None) -> Recommendation:
    memory_gb = total_memory_gb() if memory_gb is None else memory_gb
    return next(rec for limit, rec in TIERS if memory_gb < limit)


def pull(model: str, base_url: str = "http://localhost:11434") -> Iterator[tuple[str, float]]:
    """Download a model with Ollama, yielding (status, fraction done)."""
    request = urllib.request.Request(f"{base_url.rstrip('/').removesuffix('/v1')}/api/pull",
                                     json.dumps({"model": model}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as response:
        for line in response:
            event = json.loads(line)
            if event.get("error"):
                raise RuntimeError(event["error"])
            total, done = event.get("total"), event.get("completed")
            yield event.get("status", ""), (done / total if total and done else 0.0)


def warm_up(base_url: str, model: str) -> None:
    """Load the model into memory ahead of the first question (the first answer otherwise waits for it)."""
    request = urllib.request.Request(f"{base_url.rstrip('/').removesuffix('/v1')}/api/generate",
                                     json.dumps({"model": model, "keep_alive": "30m"}).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        response.read()

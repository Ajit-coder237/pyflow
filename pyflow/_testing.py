"""Fault-injection helpers (module-level so spawn workers can import them)."""

import os
import time


def _first_time(marker: str) -> bool:
    """True exactly once across processes (atomic create)."""
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        return True
    except FileExistsError:
        return False


def flaky(marker: str, value):
    """Raise on the first call, succeed afterwards."""
    if _first_time(marker):
        raise RuntimeError("injected transient failure")
    return value


def crash_once(marker: str, value):
    """Kill the worker process on the first call (simulates OOM-kill / segfault)."""
    if _first_time(marker):
        os._exit(1)
    return value


def always_fail(_x=None):
    raise ValueError("deterministic failure")


def slow(seconds: float, value):
    time.sleep(seconds)
    return value


def echo(x):
    return x

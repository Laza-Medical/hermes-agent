"""Coordinate temporary changes to the interpreter-wide thread switch interval."""

import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager

_lock = threading.Lock()
_users = 0
_previous: float


@contextmanager
def short_switch_interval() -> Iterator[None]:
    """Only the last user can restore the interval, since threads can exit in any order."""
    global _users, _previous
    with _lock:
        if not _users:
            _previous = sys.getswitchinterval()
            sys.setswitchinterval(0.0005)
        _users += 1
    try:
        yield
    finally:
        with _lock:
            _users -= 1
            if not _users:
                sys.setswitchinterval(_previous)

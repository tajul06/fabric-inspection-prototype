"""Thread-safe per-roll fabric/pattern lock cache."""

from __future__ import annotations

import threading


class RollLockStore:
    """Stores cached (fabric_type, pattern_type) classifications keyed by roll_id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._locks: dict[str, tuple[str, str]] = {}

    def get(self, roll_id: str) -> tuple[str, str] | None:
        key = (roll_id or "").strip()
        if not key:
            return None
        with self._lock:
            return self._locks.get(key)

    def set(self, roll_id: str, fabric_type: str, pattern_type: str) -> None:
        key = (roll_id or "").strip()
        if not key:
            return
        with self._lock:
            self._locks[key] = (fabric_type, pattern_type)

    def clear(self, roll_id: str | None = None) -> None:
        with self._lock:
            if roll_id is None:
                self._locks.clear()
            else:
                self._locks.pop((roll_id or "").strip(), None)

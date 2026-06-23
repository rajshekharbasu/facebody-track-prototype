"""Session logging: append timestamped readings to a JSONL file (Phase 5).

When recording, each frame's fused read (emotion, valence/arousal/engagement,
posture) is written as one JSON line. JSONL is append-only and trivial to load
later (pandas `read_json(lines=True)`), which suits a continuous stream.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Optional


class SessionLogger:
    """Thread-safe append-only JSONL logger with a simple record toggle."""

    def __init__(self, log_dir: str = "logs") -> None:
        self.log_dir = log_dir
        self._lock = threading.Lock()
        self._fh = None
        self._path: Optional[str] = None
        self._count = 0

    @property
    def recording(self) -> bool:
        return self._fh is not None

    def start(self) -> str:
        """Begin a new session file; returns its path."""
        with self._lock:
            if self._fh is not None:
                return self._path
            os.makedirs(self.log_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self._path = os.path.join(self.log_dir, f"session-{stamp}.jsonl")
            self._fh = open(self._path, "a", encoding="utf-8")
            self._count = 0
            return self._path

    def stop(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def toggle(self) -> bool:
        """Start if stopped, stop if recording. Returns the new recording state."""
        if self.recording:
            self.stop()
            return False
        self.start()
        return True

    def log(self, record: dict) -> None:
        """Append one record if recording; silently ignored otherwise."""
        with self._lock:
            if self._fh is None:
                return
            record = {"t": round(time.time(), 3), **record}
            self._fh.write(json.dumps(record) + "\n")
            self._fh.flush()
            self._count += 1

    def state(self) -> dict:
        return {
            "recording": self.recording,
            "path": os.path.basename(self._path) if self._path else None,
            "count": self._count,
        }

"""Limits that stop one visitor, or a crowd, from using up the free quotas or the server's memory."""

import hashlib
import secrets
import threading
import time
from collections import defaultdict, deque

from . import config

HOUR = 3600


class Limits:
    """Shared by every visitor. Addresses are kept only as salted hashes, in memory, for an hour."""

    def __init__(self):
        self._lock = threading.Lock()
        self._salt = secrets.token_bytes(16)
        self._everyone: deque[float] = deque()
        self._visitors: dict[str, deque[float]] = defaultdict(deque)
        self._sessions: dict[str, float] = {}
        self.slots = threading.BoundedSemaphore(config.MAX_PARALLEL_RUNS)

    def start(self, visitor: str) -> int:
        """Count a new run. Returns 0 if it may go ahead, or the minutes to wait."""
        key = hashlib.sha256(self._salt + visitor.encode()).hexdigest()
        now = time.time()
        with self._lock:
            for name in list(self._visitors):
                self._expire(self._visitors[name], now)
                if not self._visitors[name]:
                    del self._visitors[name]
            self._expire(self._everyone, now)
            for runs, most in ((self._visitors[key], config.MAX_RUNS_PER_VISITOR), (self._everyone, config.MAX_RUNS_PER_HOUR)):
                if len(runs) >= most:
                    return int((runs[0] + HOUR - now) // 60) + 1
            self._visitors[key].append(now)
            self._everyone.append(now)
            return 0

    @staticmethod
    def _expire(runs: deque[float], now: float) -> None:
        while runs and runs[0] < now - HOUR:
            runs.popleft()

    def forget_old(self, thread: str, delete) -> None:
        """Remember this session, and delete the ones people left unfinished over an hour ago."""
        now = time.time()
        with self._lock:
            old = [t for t, started in self._sessions.items() if started < now - HOUR]
            for t in old:
                del self._sessions[t]
            self._sessions[thread] = now
        for t in old:
            delete(t)

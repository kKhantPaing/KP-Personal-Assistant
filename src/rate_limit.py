"""Thread-safe in-process sliding-window rate limiter."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import threading
import time


class SlidingWindowRateLimiter:
    """Limits total requests across sessions within a single app process."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        """Return True and record a request if under the limit, else False."""
        now = float(self._clock())
        with self._lock:
            while self._timestamps and (now - self._timestamps[0]) >= self.window_seconds:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.max_requests:
                return False
            self._timestamps.append(now)
            return True

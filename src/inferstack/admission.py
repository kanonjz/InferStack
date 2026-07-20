import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic

from .metrics import IN_FLIGHT, QUEUE_WAIT, QUEUED, REJECTIONS


class QueueFullError(Exception):
    """Raised when the bounded waiting room is full."""


class QueueTimeoutError(Exception):
    """Raised when a request waits too long for capacity."""


@dataclass
class AdmissionController:
    max_concurrent: int
    max_queue_size: int
    queue_timeout: float

    def __post_init__(self) -> None:
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._waiting = 0
        self._lock = asyncio.Lock()

    @property
    def waiting(self) -> int:
        return self._waiting

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        queued = False
        started = monotonic()
        async with self._lock:
            # Semaphore internals are deliberately avoided: this admission counter is authoritative.
            if self._waiting >= self.max_queue_size and self._semaphore.locked():
                REJECTIONS.labels(reason="queue_full").inc()
                raise QueueFullError
            if self._semaphore.locked():
                self._waiting += 1
                queued = True
                QUEUED.inc()

        try:
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=self.queue_timeout)
            except TimeoutError as exc:
                REJECTIONS.labels(reason="queue_timeout").inc()
                raise QueueTimeoutError from exc
        finally:
            if queued:
                async with self._lock:
                    self._waiting -= 1
                    QUEUED.dec()

        QUEUE_WAIT.observe(monotonic() - started)
        IN_FLIGHT.inc()
        try:
            yield
        finally:
            IN_FLIGHT.dec()
            self._semaphore.release()

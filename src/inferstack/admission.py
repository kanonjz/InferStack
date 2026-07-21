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
    """Coordinate a fixed number of active requests and a bounded waiting room.

    The controller is intentionally process-local. Running multiple gateway workers
    creates one controller per worker and multiplies these limits; a distributed
    deployment should instead put admission control in a shared component.

    Attributes:
        max_concurrent: Maximum requests allowed to hold an upstream slot.
        max_queue_size: Maximum callers allowed to wait when every slot is occupied.
        queue_timeout: Maximum seconds a queued caller waits before failing.
    """

    max_concurrent: int
    max_queue_size: int
    queue_timeout: float

    def __post_init__(self) -> None:
        # A semaphore represents upstream capacity. The separate waiting count is
        # protected by a lock because checking and incrementing must be atomic.
        self._semaphore = asyncio.Semaphore(self.max_concurrent)
        self._waiting = 0
        self._lock = asyncio.Lock()

    @property
    def waiting(self) -> int:
        return self._waiting

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        """Acquire an upstream slot and release it when the caller leaves the context.

        Queue accounting is removed in a ``finally`` block so cancellation and
        timeout cannot leak a waiting entry. Once admitted, the outer ``finally``
        similarly guarantees release of the semaphore and in-flight gauge.

        Raises:
            QueueFullError: The waiting room was already at its configured limit.
            QueueTimeoutError: Capacity did not become available before the deadline.
        """
        queued = False
        started = monotonic()
        async with self._lock:
            # Semaphore internals are deliberately avoided because they are private
            # implementation details. This waiting counter is our authoritative state.
            if self._waiting >= self.max_queue_size and self._semaphore.locked():
                REJECTIONS.labels(reason="queue_full").inc()
                raise QueueFullError
            if self._semaphore.locked():
                self._waiting += 1
                queued = True
                QUEUED.inc()

        try:
            try:
                # wait_for also makes task cancellation propagate correctly while the
                # finally block below repairs the queue gauge and counter.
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


"""Bounded, cancellation-safe admission control for expensive model requests.

vLLM already performs continuous batching, so this module does not batch prompts.
It limits how much work may enter vLLM and how many callers may wait, preventing an
overloaded gateway from accepting an unbounded number of sockets and request bodies.
"""

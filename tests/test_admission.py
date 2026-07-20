import asyncio

import pytest

from inferstack.admission import AdmissionController, QueueFullError, QueueTimeoutError


async def test_rejects_when_queue_is_full() -> None:
    controller = AdmissionController(max_concurrent=1, max_queue_size=0, queue_timeout=1)
    async with controller.slot():
        with pytest.raises(QueueFullError):
            async with controller.slot():
                pass


async def test_times_out_waiting_for_slot() -> None:
    controller = AdmissionController(max_concurrent=1, max_queue_size=1, queue_timeout=0.01)
    async with controller.slot():
        with pytest.raises(QueueTimeoutError):
            async with controller.slot():
                pass
    assert controller.waiting == 0


async def test_waiter_is_admitted_after_release() -> None:
    controller = AdmissionController(max_concurrent=1, max_queue_size=1, queue_timeout=1)
    entered = asyncio.Event()

    async def waiter() -> None:
        async with controller.slot():
            entered.set()

    async with controller.slot():
        task = asyncio.create_task(waiter())
        await asyncio.sleep(0)
        assert controller.waiting == 1
        assert not entered.is_set()
    await task
    assert entered.is_set()

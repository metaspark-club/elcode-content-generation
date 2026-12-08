"""Ordered fan-out for small batches of independent pipeline calls."""

import asyncio
from collections.abc import Awaitable


async def gather_ordered[T](*calls: Awaitable[T]) -> list[T]:
    if len(calls) == 1:
        return [await calls[0]]
    tasks = [asyncio.ensure_future(call) for call in calls]
    try:
        return await asyncio.gather(*tasks)
    finally:
        # Let each call settle its provenance or cancel its image job before leaving.
        for task in tasks:
            # Parent cancellation through gather already cancelled the children.
            if not task.done() and not (isinstance(task, asyncio.Task) and task.cancelling()):
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

"""Bound local inference separately from browser and network waits."""
import asyncio
import time


async def infer_with_timing(slots, function, *arguments):
    queued = time.perf_counter()
    async with slots:
        started = time.perf_counter()
        result = await asyncio.to_thread(function, *arguments)
        finished = time.perf_counter()
    return result, {'queue_seconds': started-queued, 'compute_seconds': finished-started,
                    'total_seconds': finished-queued}

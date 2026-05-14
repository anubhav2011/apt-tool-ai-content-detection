"""
Async utilities.
"""

import asyncio
from typing import Callable, Any, List, Optional


async def run_with_timeout(
    coro,
    timeout: int = 30,
    default: Any = None,
) -> Any:
    """Run coroutine with timeout."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        return default


async def gather_with_timeout(
    *coros,
    timeout: int = 30,
    return_exceptions: bool = True,
) -> List[Any]:
    """
    Gather multiple coroutines with timeout.

    Similar to asyncio.gather but with per-task timeout.
    """

    tasks = [
        run_with_timeout(coro, timeout=timeout)
        for coro in coros
    ]

    return await asyncio.gather(*tasks, return_exceptions=return_exceptions)

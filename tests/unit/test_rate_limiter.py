import asyncio
import time

import pytest

from src.skills.rate_limiter import RateLimiter


@pytest.mark.asyncio
async def test_rate_limiter_basic():
    limiter = RateLimiter(qps=10)
    start = time.monotonic()
    for _ in range(5):
        await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed < 1.0  # 5 requests at 10 QPS should be fast


@pytest.mark.asyncio
async def test_rate_limiter_throttle():
    limiter = RateLimiter(qps=2)
    start = time.monotonic()
    for _ in range(3):
        await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.5  # 3 requests at 2 QPS needs at least 1s but semaphore allows 2 concurrent

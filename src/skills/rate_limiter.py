"""多源限流器 — 支持高德 / Jina / Scrapling 等不同 QPS"""

import asyncio
import time

import structlog

logger = structlog.get_logger()


class RateLimiter:
    """令牌桶限流器"""

    def __init__(self, qps: int = 3, name: str = "default"):
        self._qps = qps
        self._name = name
        self._min_interval = 1.0 / qps
        self._last_request_time = 0.0
        self._semaphore = asyncio.Semaphore(qps)
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._semaphore:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_request_time
                if elapsed < self._min_interval:
                    wait = self._min_interval - elapsed
                    await asyncio.sleep(wait)
                self._last_request_time = time.monotonic()

    async def execute(self, func, *args, **kwargs):
        await self.acquire()
        return await func(*args, **kwargs)


# 全局限流器注册表
_limiters: dict[str, RateLimiter] = {}


def get_limiter(name: str, qps: int = 3) -> RateLimiter:
    if name not in _limiters:
        _limiters[name] = RateLimiter(qps=qps, name=name)
    return _limiters[name]

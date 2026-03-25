"""Scrapling 网页爬取 — 主力爬虫（反爬能力强）"""

import structlog

from src.config.constants import SCRAPLING
from src.skills.rate_limiter import get_limiter

logger = structlog.get_logger()


class ScraplingReader:
    """基于 Scrapling 的网页内容提取"""

    def __init__(self):
        self._limiter = get_limiter("scrapling", qps=SCRAPLING.MAX_CONCURRENT)

    async def read(self, url: str) -> str:
        """提取网页内容"""
        await self._limiter.acquire()
        try:
            from scrapling import AsyncFetcher

            fetcher = AsyncFetcher()
            response = await fetcher.get(url, timeout=SCRAPLING.TIMEOUT)
            # 提取正文文本
            body = response.css("article, .article, .content, main, #content")
            if body:
                return body[0].text
            return response.css("body")[0].text if response.css("body") else ""
        except Exception as e:
            logger.warning("Scrapling read failed", url=url, error=str(e))
            return ""

    async def read_with_stealth(self, url: str) -> str:
        """使用隐身模式爬取（反爬较强的站点）"""
        await self._limiter.acquire()
        try:
            from scrapling import StealthyFetcher

            fetcher = StealthyFetcher()
            response = await fetcher.async_fetch(url, timeout=SCRAPLING.TIMEOUT)
            body = response.css("article, .article, .content, main, #content")
            if body:
                return body[0].text
            return response.css("body")[0].text if response.css("body") else ""
        except Exception as e:
            logger.warning("Scrapling stealth read failed", url=url, error=str(e))
            return ""

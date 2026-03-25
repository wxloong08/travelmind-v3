"""r.jina.ai Reader API — 网页内容提取（fallback）"""

import httpx
import structlog

from src.config.constants import JINA
from src.skills.rate_limiter import get_limiter

logger = structlog.get_logger()


class JinaReader:
    def __init__(self, api_key: str = ""):
        self._api_key = api_key
        self._limiter = get_limiter("jina", qps=JINA.MAX_CONCURRENT)
        self._client = httpx.AsyncClient(timeout=JINA.TIMEOUT)

    def _build_reader_url(self, target_url: str) -> str:
        return f"{JINA.BASE_URL}/{target_url}"

    async def read(self, url: str) -> str:
        """提取网页内容为 Markdown"""
        await self._limiter.acquire()
        headers = {"Accept": "text/markdown"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            resp = await self._client.get(
                self._build_reader_url(url), headers=headers,
            )
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as e:
            logger.warning("Jina read failed", url=url, error=str(e))
            return ""

    async def search(self, query: str) -> str:
        """通过 jina 搜索"""
        await self._limiter.acquire()
        headers = {"Accept": "text/markdown"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            resp = await self._client.get(
                f"https://s.jina.ai/{query}", headers=headers,
            )
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as e:
            logger.warning("Jina search failed", query=query, error=str(e))
            return ""

    async def close(self):
        await self._client.aclose()

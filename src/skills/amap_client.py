"""高德地图 WebService API 客户端"""

from typing import Any

import httpx
import structlog

from src.config.constants import AMAP
from src.skills.rate_limiter import get_limiter

logger = structlog.get_logger()


class AmapClient:
    """高德 API 异步客户端"""

    def __init__(self, api_key: str):
        self._api_key = api_key
        self._limiter = get_limiter("amap", qps=AMAP.QPS)
        self._client = httpx.AsyncClient(timeout=10.0)

    def _build_url(self, path: str) -> str:
        return f"{AMAP.BASE_URL}{path}"

    async def _request(self, path: str, params: dict[str, Any] | None = None) -> dict:
        await self._limiter.acquire()
        params = params or {}
        params["key"] = self._api_key
        params["output"] = "json"
        url = self._build_url(path)
        resp = await self._client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            logger.warning("Amap API error", info=data.get("info"), path=path)
        return data

    async def search_poi(
        self, keywords: str, city: str, types: str = "", page: int = 1, page_size: int = 20,
    ) -> list[dict]:
        data = await self._request("/place/text", {
            "keywords": keywords, "city": city, "types": types,
            "page": page, "offset": page_size, "extensions": "all",
        })
        return data.get("pois", [])

    async def search_nearby(
        self, location: str, keywords: str = "", radius: int = 3000, types: str = "",
    ) -> list[dict]:
        data = await self._request("/place/around", {
            "location": location, "keywords": keywords,
            "radius": radius, "types": types, "extensions": "all",
        })
        return data.get("pois", [])

    async def route_plan(
        self, origin: str, destination: str, mode: str = "transit",
    ) -> dict:
        path = f"/direction/{mode}"
        if mode == "transit":
            path = "/direction/transit/integrated"
        data = await self._request(path, {
            "origin": origin, "destination": destination, "city": "auto",
        })
        return data.get("route", {})

    async def weather(self, city: str, extensions: str = "all") -> dict:
        data = await self._request("/weather/weatherInfo", {
            "city": city, "extensions": extensions,
        })
        return data

    async def geocode(self, address: str, city: str = "") -> dict:
        data = await self._request("/geocode/geo", {"address": address, "city": city})
        geocodes = data.get("geocodes", [])
        return geocodes[0] if geocodes else {}

    async def close(self):
        await self._client.aclose()

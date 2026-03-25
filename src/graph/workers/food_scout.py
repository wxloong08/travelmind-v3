"""Worker: 美食侦探 — 高德 POI 搜索 + Jina 爬取"""

import structlog

from src.config import settings
from src.graph.state import RestaurantInfo, WorkerError
from src.skills.amap_client import AmapClient

logger = structlog.get_logger()


async def food_scout_node(state: dict) -> dict:
    """美食侦探 Worker"""
    destination = state.get("destination", "")
    dietary = state.get("dietary", [])
    logger.info("Worker: food_scout", destination=destination, dietary=dietary)

    if not settings.amap_api_key:
        logger.warning("Food scout: no AMAP API key")
        return {
            "restaurants": [],
            "worker_errors": [WorkerError(worker="food_scout", error="AMAP API key not configured", recoverable=True)],
            "progress_messages": [{"type": "worker_progress", "agent": "food_scout", "status": "error", "summary": "高德 API 未配置"}],
        }

    try:
        client = AmapClient(api_key=settings.amap_api_key)
        try:
            all_restaurants: list[RestaurantInfo] = []
            seen_ids: set[str] = set()

            # 搜索多种餐饮类型
            keywords_list = ["特色美食", "本地菜", "小吃"]
            if dietary:
                keywords_list.extend(dietary)

            for keywords in keywords_list[:3]:  # 限制搜索次数
                raw_pois = await client.search_poi(
                    keywords=keywords,
                    city=destination,
                    types="050000",  # 餐饮
                    page_size=10,
                )
                for p in raw_pois:
                    pid = p.get("id", "")
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)

                    location = p.get("location", "0,0")
                    parts = location.split(",")
                    lng = float(parts[0]) if len(parts) > 0 else 0.0
                    lat = float(parts[1]) if len(parts) > 1 else 0.0

                    biz_ext = p.get("biz_ext", {}) or {}

                    all_restaurants.append(RestaurantInfo(
                        id=pid,
                        name=p.get("name", ""),
                        lat=lat,
                        lng=lng,
                        address=p.get("address", "") if isinstance(p.get("address"), str) else "",
                        cuisine=p.get("type", "").split(";")[0] if p.get("type") else "",
                        avg_price=int(biz_ext["cost"]) if biz_ext.get("cost") else None,
                        rating=float(biz_ext["rating"]) if biz_ext.get("rating") else None,
                        tags=p.get("type", "").split(";") if p.get("type") else [],
                    ))

            summary = f"找到 {len(all_restaurants)} 家餐厅"
            logger.info("Food scout done", count=len(all_restaurants))

            return {
                "restaurants": all_restaurants,
                "progress_messages": [{"type": "worker_progress", "agent": "food_scout", "status": "done", "summary": summary}],
            }
        finally:
            await client.close()

    except Exception as e:
        logger.warning("Food scout failed", error=str(e))
        return {
            "restaurants": [],
            "worker_errors": [WorkerError(worker="food_scout", error=str(e), recoverable=True)],
            "progress_messages": [{"type": "worker_progress", "agent": "food_scout", "status": "error", "summary": f"美食搜索失败: {e}"}],
        }

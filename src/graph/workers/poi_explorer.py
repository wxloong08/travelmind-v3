"""Worker: 景点探索员 — 高德 POI 搜索"""

import structlog

from src.config import settings
from src.graph.state import POIInfo, WorkerError
from src.skills.amap_client import AmapClient

logger = structlog.get_logger()

# 兴趣标签到高德 POI 类型的映射
_INTEREST_TO_TYPES = {
    "自然": "110000",     # 风景名胜
    "历史": "140000",     # 科教文化
    "文化": "140000",
    "博物馆": "140000",
    "购物": "060000",     # 购物
    "公园": "110101",     # 公园
    "寺庙": "140300",     # 宗教
    "古迹": "140700",     # 古迹
}


async def poi_explorer_node(state: dict) -> dict:
    """景点探索 Worker"""
    destination = state.get("destination", "")
    interests = state.get("interests", [])
    logger.info("Worker: poi_explorer", destination=destination, interests=interests)

    if not settings.amap_api_key:
        logger.warning("POI explorer: no AMAP API key")
        return {
            "pois": [],
            "worker_errors": [WorkerError(worker="poi_explorer", error="AMAP API key not configured", recoverable=True)],
            "progress_messages": [{"type": "worker_progress", "agent": "poi_explorer", "status": "error", "summary": "高德 API 未配置"}],
        }

    try:
        client = AmapClient(api_key=settings.amap_api_key)
        try:
            all_pois: list[POIInfo] = []
            seen_ids: set[str] = set()

            # 按兴趣搜索
            search_types = set()
            for interest in interests:
                if interest in _INTEREST_TO_TYPES:
                    search_types.add(_INTEREST_TO_TYPES[interest])

            # 默认搜景点
            if not search_types:
                search_types = {"110000", "140000"}

            for poi_type in search_types:
                raw_pois = await client.search_poi(
                    keywords="景点",
                    city=destination,
                    types=poi_type,
                    page_size=10,
                )
                for p in raw_pois:
                    pid = p.get("id", "")
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)

                    # 解析坐标
                    location = p.get("location", "0,0")
                    parts = location.split(",")
                    lng = float(parts[0]) if len(parts) > 0 else 0.0
                    lat = float(parts[1]) if len(parts) > 1 else 0.0

                    biz_ext = p.get("biz_ext", {}) or {}

                    all_pois.append(POIInfo(
                        id=pid,
                        name=p.get("name", ""),
                        category=p.get("typecode", ""),
                        lat=lat,
                        lng=lng,
                        address=p.get("address", "") if isinstance(p.get("address"), str) else "",
                        district=p.get("adname", ""),
                        rating=float(biz_ext["rating"]) if biz_ext.get("rating") else None,
                        cost=int(biz_ext["cost"]) if biz_ext.get("cost") else None,
                        tags=p.get("type", "").split(";") if p.get("type") else [],
                    ))

            summary = f"找到 {len(all_pois)} 个景点"
            logger.info("POI explorer done", count=len(all_pois))

            return {
                "pois": all_pois,
                "progress_messages": [{"type": "worker_progress", "agent": "poi_explorer", "status": "done", "summary": summary}],
            }
        finally:
            await client.close()

    except Exception as e:
        logger.warning("POI explorer failed", error=str(e))
        return {
            "pois": [],
            "worker_errors": [WorkerError(worker="poi_explorer", error=str(e), recoverable=True)],
            "progress_messages": [{"type": "worker_progress", "agent": "poi_explorer", "status": "error", "summary": f"景点搜索失败: {e}"}],
        }

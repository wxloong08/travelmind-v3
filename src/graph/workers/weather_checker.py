"""Worker: 天气预报员 — 高德天气 API"""

import structlog

from src.config import settings
from src.graph.state import DayWeather, WeatherForecast, WorkerError
from src.skills.amap_client import AmapClient

logger = structlog.get_logger()


async def weather_checker_node(state: dict) -> dict:
    """天气预报 Worker"""
    destination = state.get("destination", "")
    logger.info("Worker: weather_checker", destination=destination)

    if not settings.amap_api_key:
        logger.warning("Weather checker: no AMAP API key")
        return {
            "weather": None,
            "worker_errors": [WorkerError(
                worker="weather_checker",
                error="AMAP API key not configured",
                recoverable=True,
            )],
            "progress_messages": [{"type": "worker_progress", "agent": "weather_checker", "status": "error", "summary": "天气 API 未配置"}],
        }

    try:
        client = AmapClient(api_key=settings.amap_api_key)
        try:
            data = await client.weather(city=destination, extensions="all")
            forecasts_raw = data.get("forecasts", [])

            if not forecasts_raw:
                return {
                    "weather": None,
                    "worker_errors": [WorkerError(worker="weather_checker", error="No forecast data", recoverable=True)],
                    "progress_messages": [{"type": "worker_progress", "agent": "weather_checker", "status": "done", "summary": "未获取到天气数据"}],
                }

            casts = forecasts_raw[0].get("casts", [])
            day_forecasts = []
            for cast in casts:
                day_forecasts.append(DayWeather(
                    date=cast.get("date", ""),
                    day_weather=cast.get("dayweather", ""),
                    night_weather=cast.get("nightweather", ""),
                    day_temp=int(cast.get("daytemp", 0)),
                    night_temp=int(cast.get("nighttemp", 0)),
                    day_wind=cast.get("daywind", ""),
                    tips=_weather_tips(cast.get("dayweather", "")),
                ))

            weather = WeatherForecast(
                city=destination,
                forecasts=day_forecasts,
            )

            summary = f"未来{len(day_forecasts)}天：" + "、".join(
                f"{f.date} {f.day_weather} {f.night_temp}-{f.day_temp}°C" for f in day_forecasts
            )

            return {
                "weather": weather,
                "progress_messages": [{"type": "worker_progress", "agent": "weather_checker", "status": "done", "summary": summary}],
            }
        finally:
            await client.close()

    except Exception as e:
        logger.warning("Weather checker failed", error=str(e))
        return {
            "weather": None,
            "worker_errors": [WorkerError(worker="weather_checker", error=str(e), recoverable=True)],
            "progress_messages": [{"type": "worker_progress", "agent": "weather_checker", "status": "error", "summary": f"天气查询失败: {e}"}],
        }


def _weather_tips(weather: str) -> str:
    """根据天气生成简短提示"""
    if "雨" in weather:
        return "建议带伞"
    if "雪" in weather:
        return "注意保暖防滑"
    if "晴" in weather:
        return "适合户外活动"
    return ""

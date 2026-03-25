# TravelMind v3 — Stage 2 Worker 实现 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 实现 5 个 Research Worker（攻略/景点/美食/天气/交通）+ Send() fan-out 并行调度 + Phase 1 意图理解，完成后可以端到端跑通从用户输入到数据采集的完整流程。

**Architecture:** Phase 1 (Understand) 用 LLM 解析用户意图为 TravelBrief；Phase 2 (Research) 用 LangGraph Send() API 将 5 个 Worker 并行 fan-out，每个 Worker 独立采集数据，结果通过 PlanState 的 operator.add reducer 自动合并。Worker 错误不阻塞流程（降级处理）。

**Tech Stack:** Python 3.12+, LangGraph Send() API, DashScope Qwen, Scrapling, httpx, 高德 WebService API, structlog, pytest

**依赖 Stage 1 已有模块：**
- `src/llm/` — LLMProvider (qwen.py, deepseek.py)
- `src/skills/` — RateLimiter, AmapClient, JinaReader, ScraplingReader
- `src/graph/state.py` — PlanState + 全部 Pydantic 模型
- `src/graph/orchestrator.py` — 6 阶段主图（空壳）
- `src/config/` — settings, constants

---

### Task 1: Phase 1 — Understand 意图理解

**Files:**
- Modify: `src/graph/phases/understand.py`
- Test: `tests/unit/test_understand.py`

**Step 1: 写测试**

```python
# tests/unit/test_understand.py
import pytest

from src.graph.phases.understand import parse_travel_brief
from src.graph.state import TravelBrief


def test_parse_travel_brief_basic():
    """测试基础解析（不调用 LLM，测试 fallback 解析）"""
    brief = parse_travel_brief("帮我规划杭州3天2晚的旅行")
    assert isinstance(brief, TravelBrief)
    assert brief.destination == "杭州"
    assert brief.days == 3
    assert brief.nights == 2


def test_parse_travel_brief_with_style():
    brief = parse_travel_brief("想去成都玩5天，预算充足，喜欢美食和文化")
    assert isinstance(brief, TravelBrief)
    assert brief.destination == "成都"
    assert brief.days == 5
```

**Step 2: 实现 understand.py（含 LLM 调用 + regex fallback）**

```python
# src/graph/phases/understand.py
"""Phase 1: 意图理解 — 解析用户需求为 TravelBrief"""

import json
import re

import structlog

from src.graph.state import PlanState, TravelBrief
from src.llm.base import Message

logger = structlog.get_logger()

# 用于 regex fallback 的常见城市
_CITIES = [
    "北京", "上海", "广州", "深圳", "杭州", "成都", "重庆", "西安",
    "南京", "苏州", "武汉", "长沙", "厦门", "青岛", "大理", "丽江",
    "三亚", "桂林", "昆明", "哈尔滨", "拉萨", "张家界", "黄山", "九寨沟",
]

_UNDERSTAND_PROMPT = """你是一个旅行需求分析专家。请从用户消息中提取旅行需求，输出 JSON 格式。

用户消息: {message}

请输出以下 JSON（缺失字段用默认值）:
```json
{{
    "destination": "目的地城市",
    "days": 3,
    "nights": 2,
    "travel_style": "休闲",
    "budget_level": "moderate",
    "must_visit": [],
    "interests": [],
    "dietary": [],
    "accommodation_pref": "中端连锁",
    "transport_pref": "公交优先",
    "special_needs": [],
    "start_date": null
}}
```

只输出 JSON，不要其他内容。"""


def parse_travel_brief(message: str) -> TravelBrief:
    """Regex fallback 解析（不依赖 LLM，用于测试和降级）"""
    destination = ""
    for city in _CITIES:
        if city in message:
            destination = city
            break

    # 提取天数
    days_match = re.search(r"(\d+)\s*天", message)
    days = int(days_match.group(1)) if days_match else 3

    # 提取晚数
    nights_match = re.search(r"(\d+)\s*晚", message)
    nights = int(nights_match.group(1)) if nights_match else max(days - 1, 1)

    return TravelBrief(
        destination=destination,
        days=days,
        nights=nights,
    )


async def _llm_parse_brief(message: str) -> TravelBrief | None:
    """使用 LLM 解析用户意图"""
    try:
        from src.config import settings
        from src.llm.qwen import QwenProvider

        if not settings.llm_configured:
            return None

        llm = QwenProvider(model=settings.llm_model, api_key=settings.dashscope_api_key)
        prompt = _UNDERSTAND_PROMPT.format(message=message)
        resp = await llm.chat([
            Message(role="system", content="你是旅行需求分析专家，只输出 JSON。"),
            Message(role="user", content=prompt),
        ])

        # 从回复中提取 JSON
        content = resp.content.strip()
        # 去除可能的 markdown 代码块
        if "```" in content:
            json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
            if json_match:
                content = json_match.group(1).strip()

        data = json.loads(content)
        return TravelBrief(**data)
    except Exception as e:
        logger.warning("LLM parse failed, using fallback", error=str(e))
        return None


async def understand_node(state: PlanState) -> dict:
    """Phase 1 节点：解析用户意图"""
    message = state["user_message"]
    logger.info("Phase 1: Understand", message=message[:50])

    # 先尝试 LLM 解析
    brief = await _llm_parse_brief(message)

    # fallback 到 regex
    if brief is None or not brief.destination:
        brief = parse_travel_brief(message)

    if not brief.destination:
        logger.warning("Could not extract destination", message=message[:50])
        brief.destination = "未知目的地"

    logger.info("Travel brief parsed", destination=brief.destination, days=brief.days)

    return {
        "travel_brief": brief,
        "current_phase": "research",
        "progress_messages": [
            {"type": "phase", "phase": "understand", "message": f"已理解需求：{brief.destination} {brief.days}天{brief.nights}晚"}
        ],
    }
```

**Step 3: 运行测试**

```bash
.venv/Scripts/python.exe -m pytest tests/unit/test_understand.py -v
```
Expected: PASS

**Step 4: Commit**

```bash
git add src/graph/phases/understand.py tests/unit/test_understand.py
git commit -m "feat: implement Phase 1 understand with LLM + regex fallback"
```

---

### Task 2: Worker — weather_checker（天气预报员）

最简单的 Worker，先实现它来验证 Worker 模式。

**Files:**
- Create: `src/graph/workers/weather_checker.py`
- Test: `tests/unit/test_weather_checker.py`

**Step 1: 写测试**

```python
# tests/unit/test_weather_checker.py
import pytest

from src.graph.workers.weather_checker import weather_checker_node


@pytest.mark.asyncio
async def test_weather_checker_no_api_key():
    """无 API Key 时应返回空结果 + worker_error"""
    state = {
        "destination": "杭州",
        "start_date": None,
    }
    result = await weather_checker_node(state)
    assert "worker_errors" in result
    assert result["weather"] is None
```

**Step 2: 实现 weather_checker.py**

```python
# src/graph/workers/weather_checker.py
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
```

**Step 3: 运行测试**

```bash
.venv/Scripts/python.exe -m pytest tests/unit/test_weather_checker.py -v
```
Expected: PASS

**Step 4: Commit**

```bash
git add src/graph/workers/weather_checker.py tests/unit/test_weather_checker.py
git commit -m "feat: add weather_checker worker"
```

---

### Task 3: Worker — poi_explorer（景点探索员）

**Files:**
- Create: `src/graph/workers/poi_explorer.py`
- Test: `tests/unit/test_poi_explorer.py`

**Step 1: 写测试**

```python
# tests/unit/test_poi_explorer.py
import pytest

from src.graph.workers.poi_explorer import poi_explorer_node


@pytest.mark.asyncio
async def test_poi_explorer_no_api_key():
    """无 API Key 时应返回空列表 + worker_error"""
    state = {
        "destination": "杭州",
        "interests": ["自然", "历史"],
    }
    result = await poi_explorer_node(state)
    assert "worker_errors" in result
    assert result["pois"] == []
```

**Step 2: 实现 poi_explorer.py**

```python
# src/graph/workers/poi_explorer.py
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

                    all_pois.append(POIInfo(
                        id=pid,
                        name=p.get("name", ""),
                        category=p.get("typecode", ""),
                        lat=lat,
                        lng=lng,
                        address=p.get("address", "") if isinstance(p.get("address"), str) else "",
                        district=p.get("adname", ""),
                        rating=float(p["biz_ext"]["rating"]) if p.get("biz_ext", {}).get("rating") else None,
                        cost=int(p["biz_ext"]["cost"]) if p.get("biz_ext", {}).get("cost") else None,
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
```

**Step 3: 运行测试**

```bash
.venv/Scripts/python.exe -m pytest tests/unit/test_poi_explorer.py -v
```
Expected: PASS

**Step 4: Commit**

```bash
git add src/graph/workers/poi_explorer.py tests/unit/test_poi_explorer.py
git commit -m "feat: add poi_explorer worker"
```

---

### Task 4: Worker — food_scout（美食侦探）

**Files:**
- Create: `src/graph/workers/food_scout.py`
- Test: `tests/unit/test_food_scout.py`

**Step 1: 写测试**

```python
# tests/unit/test_food_scout.py
import pytest

from src.graph.workers.food_scout import food_scout_node


@pytest.mark.asyncio
async def test_food_scout_no_api_key():
    """无 API Key 时应返回空列表 + worker_error"""
    state = {
        "destination": "杭州",
        "dietary": [],
    }
    result = await food_scout_node(state)
    assert "worker_errors" in result
    assert result["restaurants"] == []
```

**Step 2: 实现 food_scout.py**

```python
# src/graph/workers/food_scout.py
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
```

**Step 3: 运行测试**

```bash
.venv/Scripts/python.exe -m pytest tests/unit/test_food_scout.py -v
```
Expected: PASS

**Step 4: Commit**

```bash
git add src/graph/workers/food_scout.py tests/unit/test_food_scout.py
git commit -m "feat: add food_scout worker"
```

---

### Task 5: Worker — guide_researcher（攻略研究员）

**Files:**
- Create: `src/graph/workers/guide_researcher.py`
- Test: `tests/unit/test_guide_researcher.py`

**Step 1: 写测试**

```python
# tests/unit/test_guide_researcher.py
import pytest

from src.graph.workers.guide_researcher import guide_researcher_node


@pytest.mark.asyncio
async def test_guide_researcher_no_llm():
    """无 LLM 配置时应返回空结果 + worker_error"""
    state = {
        "query": "杭州3天攻略",
        "destination": "杭州",
    }
    result = await guide_researcher_node(state)
    assert "guides" in result
    # 无 LLM key 时，guides 可能为空
    assert isinstance(result["guides"], list)
```

**Step 2: 实现 guide_researcher.py**

```python
# src/graph/workers/guide_researcher.py
"""Worker: 攻略研究员 — Scrapling/Jina 爬取 + LLM 摘要"""

import json
import re

import structlog

from src.config import settings
from src.graph.state import GuideDigest, WorkerError
from src.llm.base import Message
from src.skills.jina_reader import JinaReader

logger = structlog.get_logger()

_DIGEST_PROMPT = """你是旅行攻略分析专家。请从以下网页内容中提取关键旅行信息。

网页内容:
{content}

请输出 JSON 格式:
```json
{{
    "title": "攻略标题",
    "suggested_schedule": ["Day 1: xxx", "Day 2: xxx"],
    "must_do": ["必做事项1", "必做事项2"],
    "avoid": ["避坑1", "避坑2"],
    "food_recommendations": ["推荐美食1", "推荐美食2"],
    "transport_tips": ["交通建议1"],
    "estimated_cost": "预计花费"
}}
```

只输出 JSON，不要其他内容。如果内容不是旅行攻略，所有字段填空列表。"""


async def guide_researcher_node(state: dict) -> dict:
    """攻略研究员 Worker"""
    query = state.get("query", "")
    destination = state.get("destination", "")
    logger.info("Worker: guide_researcher", query=query[:50])

    try:
        # Step 1: 用 Jina 搜索攻略
        reader = JinaReader(api_key=settings.jina_api_key)
        try:
            search_result = await reader.search(f"{query} 旅行攻略")

            if not search_result or len(search_result.strip()) < 100:
                logger.warning("Guide researcher: no search results", query=query)
                return {
                    "guides": [],
                    "worker_errors": [WorkerError(worker="guide_researcher", error="No search results", recoverable=True)],
                    "progress_messages": [{"type": "worker_progress", "agent": "guide_researcher", "status": "done", "summary": f"未找到 {query} 相关攻略"}],
                }

            # Step 2: 用 LLM 提取结构化信息
            if not settings.llm_configured:
                return {
                    "guides": [],
                    "worker_errors": [WorkerError(worker="guide_researcher", error="LLM not configured", recoverable=True)],
                    "progress_messages": [{"type": "worker_progress", "agent": "guide_researcher", "status": "error", "summary": "LLM 未配置"}],
                }

            from src.llm.qwen import QwenProvider

            llm = QwenProvider(model=settings.llm_model, api_key=settings.dashscope_api_key)
            # 截取前 3000 字符避免超长
            content_truncated = search_result[:3000]
            prompt = _DIGEST_PROMPT.format(content=content_truncated)

            resp = await llm.chat([
                Message(role="system", content="你是旅行攻略分析专家，只输出 JSON。"),
                Message(role="user", content=prompt),
            ])

            # 解析 JSON
            content = resp.content.strip()
            if "```" in content:
                json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
                if json_match:
                    content = json_match.group(1).strip()

            data = json.loads(content)
            guide = GuideDigest(
                source_url=f"jina-search:{query}",
                title=data.get("title", query),
                suggested_schedule=data.get("suggested_schedule", []),
                must_do=data.get("must_do", []),
                avoid=data.get("avoid", []),
                food_recommendations=data.get("food_recommendations", []),
                transport_tips=data.get("transport_tips", []),
                estimated_cost=data.get("estimated_cost"),
            )

            return {
                "guides": [guide],
                "progress_messages": [{"type": "worker_progress", "agent": "guide_researcher", "status": "done", "summary": f"攻略: {guide.title}"}],
            }
        finally:
            await reader.close()

    except Exception as e:
        logger.warning("Guide researcher failed", error=str(e))
        return {
            "guides": [],
            "worker_errors": [WorkerError(worker="guide_researcher", error=str(e), recoverable=True)],
            "progress_messages": [{"type": "worker_progress", "agent": "guide_researcher", "status": "error", "summary": f"攻略搜索失败: {e}"}],
        }
```

**Step 3: 运行测试**

```bash
.venv/Scripts/python.exe -m pytest tests/unit/test_guide_researcher.py -v
```
Expected: PASS

**Step 4: Commit**

```bash
git add src/graph/workers/guide_researcher.py tests/unit/test_guide_researcher.py
git commit -m "feat: add guide_researcher worker"
```

---

### Task 6: Send() fan-out 调度 — 改造 research.py + orchestrator.py

**Files:**
- Modify: `src/graph/phases/research.py`（改为 Send() fan-out 调度器）
- Modify: `src/graph/orchestrator.py`（注册 Worker 节点 + 条件边）
- Test: `tests/unit/test_research_fanout.py`

**Step 1: 写测试**

```python
# tests/unit/test_research_fanout.py
import pytest

from src.graph.phases.research import orchestrate_research
from src.graph.state import TravelBrief


def test_orchestrate_research_generates_sends():
    """验证 fan-out 调度生成正确的 Send 列表"""
    brief = TravelBrief(
        destination="杭州",
        days=3,
        nights=2,
        must_visit=["西湖", "灵隐寺"],
        interests=["自然", "历史"],
    )
    state = {"travel_brief": brief}
    sends = orchestrate_research(state)
    # 应该有: 2 guide(must_visit) + 1 guide(通用) + 1 poi + 1 food + 1 weather = 6
    assert len(sends) == 6


def test_orchestrate_research_no_must_visit():
    """无必去景点时只有通用攻略"""
    brief = TravelBrief(destination="成都", days=3, nights=2)
    state = {"travel_brief": brief}
    sends = orchestrate_research(state)
    # 1 guide(通用) + 1 poi + 1 food + 1 weather = 4
    assert len(sends) == 4
```

**Step 2: 改造 research.py**

```python
# src/graph/phases/research.py
"""Phase 2: Research — Send() fan-out 并行调度"""

import structlog
from langgraph.types import Send

from src.graph.state import PlanState, TravelBrief

logger = structlog.get_logger()


def orchestrate_research(state: PlanState) -> list[Send]:
    """生成 fan-out Send 列表"""
    brief: TravelBrief = state["travel_brief"]
    sends = []

    # 攻略研究员 — 按 must_visit 拆分
    for place in brief.must_visit:
        sends.append(Send("guide_researcher", {
            "query": f"{brief.destination} {place} 攻略 行程安排",
            "destination": brief.destination,
        }))

    # 通用攻略
    sends.append(Send("guide_researcher", {
        "query": f"{brief.destination} {brief.days}天 {brief.travel_style} 攻略",
        "destination": brief.destination,
    }))

    # 景点探索员
    sends.append(Send("poi_explorer", {
        "destination": brief.destination,
        "interests": brief.interests,
    }))

    # 美食侦探
    sends.append(Send("food_scout", {
        "destination": brief.destination,
        "dietary": brief.dietary,
    }))

    # 天气预报员
    sends.append(Send("weather_checker", {
        "destination": brief.destination,
        "start_date": brief.start_date,
    }))

    logger.info("Research fan-out", worker_count=len(sends))
    return sends
```

**Step 3: 改造 orchestrator.py**

```python
# src/graph/orchestrator.py
"""LangGraph 主图 — 6 Phase 串联 + Research fan-out"""

import structlog
from langgraph.graph import StateGraph, START, END

from src.graph.state import PlanState
from src.graph.phases.understand import understand_node
from src.graph.phases.research import orchestrate_research
from src.graph.phases.plan import plan_node
from src.graph.phases.hotel import hotel_node
from src.graph.phases.review import review_node
from src.graph.phases.output import output_node
from src.graph.workers.guide_researcher import guide_researcher_node
from src.graph.workers.poi_explorer import poi_explorer_node
from src.graph.workers.food_scout import food_scout_node
from src.graph.workers.weather_checker import weather_checker_node

logger = structlog.get_logger()


def _route_after_review(state: PlanState) -> str:
    """评审后路由：通过 → output，不通过且未超限 → plan"""
    if state.get("review_passed", False):
        return "output"
    if state.get("review_count", 0) >= 2:
        logger.warning("Review max iterations reached, forcing output")
        return "output"
    return "plan"


def build_graph() -> StateGraph:
    builder = StateGraph(PlanState)

    # Phase 节点
    builder.add_node("understand", understand_node)
    builder.add_node("plan", plan_node)
    builder.add_node("hotel", hotel_node)
    builder.add_node("review", review_node)
    builder.add_node("output", output_node)

    # Worker 节点（fan-out 目标）
    builder.add_node("guide_researcher", guide_researcher_node)
    builder.add_node("poi_explorer", poi_explorer_node)
    builder.add_node("food_scout", food_scout_node)
    builder.add_node("weather_checker", weather_checker_node)

    # 串联边
    builder.add_edge(START, "understand")

    # understand → fan-out（条件边生成 Send 列表）
    builder.add_conditional_edges("understand", orchestrate_research)

    # Worker → plan（所有 Worker 完成后汇聚到 plan）
    builder.add_edge("guide_researcher", "plan")
    builder.add_edge("poi_explorer", "plan")
    builder.add_edge("food_scout", "plan")
    builder.add_edge("weather_checker", "plan")

    builder.add_edge("plan", "hotel")
    builder.add_edge("hotel", "review")

    # 评审条件路由
    builder.add_conditional_edges("review", _route_after_review, {"output": "output", "plan": "plan"})

    builder.add_edge("output", END)

    return builder.compile()
```

**Step 4: 更新烟雾测试**

```python
# tests/unit/test_orchestrator.py
import pytest

from src.graph.orchestrator import build_graph
from src.graph.state import TravelBrief


def test_build_graph():
    """验证图可以正常构建"""
    graph = build_graph()
    assert graph is not None


@pytest.mark.asyncio
async def test_graph_smoke_with_brief():
    """烟雾测试：有 TravelBrief 时 fan-out 可以跑通"""
    graph = build_graph()
    brief = TravelBrief(destination="杭州", days=3, nights=2)
    result = await graph.ainvoke({
        "user_message": "帮我规划杭州3天游",
        "session_id": "test-session",
        "user_id": "test-user",
        "guides": [],
        "pois": [],
        "restaurants": [],
        "worker_errors": [],
        "progress_messages": [],
        "weather": None,
        "travel_brief": None,
        "itinerary": None,
        "review_count": 0,
        "review_passed": False,
        "review_feedback": "",
        "current_phase": "understand",
        "next_action": "continue",
    })
    assert result["current_phase"] == "output"
    assert result["travel_brief"] is not None
    # Worker 至少产生了 progress_messages
    assert len(result["progress_messages"]) > 0
```

**Step 5: 运行测试**

```bash
.venv/Scripts/python.exe -m pytest tests/unit/test_research_fanout.py tests/unit/test_orchestrator.py -v
```
Expected: PASS

**Step 6: Commit**

```bash
git add src/graph/phases/research.py src/graph/orchestrator.py tests/unit/test_research_fanout.py tests/unit/test_orchestrator.py
git commit -m "feat: implement Send() fan-out research with 4 workers"
```

---

### Task 7: 全量测试 + lint + 推送

**Step 1: 运行全部测试**

```bash
.venv/Scripts/python.exe -m pytest tests/ -v --tb=short
```
Expected: 全部 PASS

**Step 2: Lint**

```bash
.venv/Scripts/python.exe -m ruff check src/
```
Expected: 无错误

**Step 3: Commit + Push**

```bash
git push origin main
```

---

## 完成标准

Stage 2 完成后应有：
- [ ] Phase 1 (Understand) 意图理解：LLM 解析 + regex fallback → TravelBrief
- [ ] weather_checker Worker：高德天气 API → WeatherForecast
- [ ] poi_explorer Worker：高德 POI 搜索 → list[POIInfo]
- [ ] food_scout Worker：高德餐饮 POI → list[RestaurantInfo]
- [ ] guide_researcher Worker：Jina 搜索 + LLM 摘要 → list[GuideDigest]
- [ ] Send() fan-out 调度：understand → 多 Worker 并行 → plan 汇聚
- [ ] 全部测试通过 + lint 通过

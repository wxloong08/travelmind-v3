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

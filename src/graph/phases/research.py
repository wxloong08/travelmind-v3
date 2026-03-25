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

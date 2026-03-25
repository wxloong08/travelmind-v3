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

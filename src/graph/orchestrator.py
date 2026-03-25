"""LangGraph 主图 — 6 Phase 串联"""

import structlog
from langgraph.graph import StateGraph, START, END

from src.graph.state import PlanState
from src.graph.phases.understand import understand_node
from src.graph.phases.research import research_node
from src.graph.phases.plan import plan_node
from src.graph.phases.hotel import hotel_node
from src.graph.phases.review import review_node
from src.graph.phases.output import output_node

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

    # 添加节点
    builder.add_node("understand", understand_node)
    builder.add_node("research", research_node)
    builder.add_node("plan", plan_node)
    builder.add_node("hotel", hotel_node)
    builder.add_node("review", review_node)
    builder.add_node("output", output_node)

    # 串联边
    builder.add_edge(START, "understand")
    builder.add_edge("understand", "research")
    builder.add_edge("research", "plan")
    builder.add_edge("plan", "hotel")
    builder.add_edge("hotel", "review")

    # 评审条件路由
    builder.add_conditional_edges("review", _route_after_review, {"output": "output", "plan": "plan"})

    builder.add_edge("output", END)

    return builder.compile()

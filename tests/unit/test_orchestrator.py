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

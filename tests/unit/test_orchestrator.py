import pytest

from src.graph.orchestrator import build_graph


def test_build_graph():
    """验证图可以正常构建"""
    graph = build_graph()
    assert graph is not None


@pytest.mark.asyncio
async def test_graph_smoke():
    """烟雾测试：空壳流程可以跑通"""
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

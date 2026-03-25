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

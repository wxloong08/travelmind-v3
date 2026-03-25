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

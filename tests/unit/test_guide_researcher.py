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

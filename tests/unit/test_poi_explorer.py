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

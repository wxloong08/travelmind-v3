import pytest

from src.graph.workers.food_scout import food_scout_node


@pytest.mark.asyncio
async def test_food_scout_no_api_key():
    """无 API Key 时应返回空列表 + worker_error"""
    state = {
        "destination": "杭州",
        "dietary": [],
    }
    result = await food_scout_node(state)
    assert "worker_errors" in result
    assert result["restaurants"] == []

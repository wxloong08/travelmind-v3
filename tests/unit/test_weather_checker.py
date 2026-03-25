import pytest

from src.graph.workers.weather_checker import weather_checker_node


@pytest.mark.asyncio
async def test_weather_checker_no_api_key():
    """无 API Key 时应返回空结果 + worker_error"""
    state = {
        "destination": "杭州",
        "start_date": None,
    }
    result = await weather_checker_node(state)
    assert "worker_errors" in result
    assert result["weather"] is None

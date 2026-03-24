from src.config.settings import Settings


def test_settings_defaults():
    """验证默认配置值"""
    s = Settings(dashscope_api_key="test-key")
    assert s.environment == "development"
    assert s.api_port == 8000
    assert s.llm_model == "qwen-max"


def test_settings_llm_configured():
    s = Settings(dashscope_api_key="test-key")
    assert s.llm_configured is True

    s2 = Settings(dashscope_api_key="")
    assert s2.llm_configured is False

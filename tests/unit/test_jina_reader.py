from src.skills.jina_reader import JinaReader


def test_jina_reader_init():
    reader = JinaReader(api_key="test")
    assert reader._api_key == "test"


def test_jina_build_url():
    reader = JinaReader()
    url = reader._build_reader_url("https://example.com")
    assert url == "https://r.jina.ai/https://example.com"

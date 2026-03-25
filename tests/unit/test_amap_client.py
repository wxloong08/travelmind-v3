from src.skills.amap_client import AmapClient


def test_amap_client_init():
    client = AmapClient(api_key="test-key")
    assert client._api_key == "test-key"


def test_build_url():
    client = AmapClient(api_key="test-key")
    url = client._build_url("/place/text")
    assert "restapi.amap.com" in url
    assert "/place/text" in url

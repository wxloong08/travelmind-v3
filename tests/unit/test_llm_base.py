from src.llm.base import Message, LLMResponse, ToolCall, LLMProviderFactory


def test_message_creation():
    msg = Message(role="user", content="hello")
    assert msg.role == "user"
    assert msg.content == "hello"
    assert msg.name is None


def test_llm_response_creation():
    resp = LLMResponse(content="world")
    assert resp.content == "world"
    assert resp.tool_calls is None


def test_tool_call_creation():
    tc = ToolCall(id="1", name="search", arguments={"q": "test"})
    assert tc.name == "search"


def test_factory_list_providers():
    providers = LLMProviderFactory.list_providers()
    assert isinstance(providers, list)

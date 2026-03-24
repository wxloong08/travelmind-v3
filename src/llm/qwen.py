"""
通义千问 (Qwen) LLM Provider

基于阿里云百炼平台 DashScope SDK
文档: https://help.aliyun.com/zh/dashscope/
"""

import asyncio
import json
import time
from typing import Any

import structlog
from dashscope import Generation, TextEmbedding
from dashscope.api_entities.dashscope_response import GenerationResponse

from src.config import settings
from src.config.constants import LLM
from src.llm.base import (
    LLMProvider,
    LLMProviderFactory,
    LLMResponse,
    Message,
    ToolCall,
)

logger = structlog.get_logger()


def _log_to_langfuse(
    model: str,
    messages: list[dict],
    output: str,
    usage: dict | None,
    duration_ms: float,
    session_id: str | None = None,
    tool_calls: list | None = None,
):
    """记录到 Langfuse（如果已配置）"""
    try:
        from src.core.observability import log_llm_call
        log_llm_call(
            model=model,
            input_messages=messages,
            output=output,
            usage=usage,
            duration_ms=duration_ms,
            session_id=session_id,
        )
    except Exception as e:
        logger.debug("Langfuse logging failed", error=str(e))


@LLMProviderFactory.register("qwen")
class QwenProvider(LLMProvider):
    """通义千问 Provider 实现"""

    def __init__(
        self,
        model: str = "qwen-turbo",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        api_key: str | None = None,
    ):
        super().__init__(model, temperature, max_tokens)
        self.api_key = api_key or settings.dashscope_api_key

        if not self.api_key:
            raise ValueError(
                "DashScope API key is required. "
                "Set DASHSCOPE_API_KEY environment variable."
            )

    def _convert_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        """转换消息格式为 DashScope 格式"""
        converted = []
        for msg in messages:
            converted_msg: dict[str, Any] = {
                "role": msg.role,
                "content": msg.content,
            }
            if msg.name:
                converted_msg["name"] = msg.name
            if msg.tool_call_id:
                converted_msg["tool_call_id"] = msg.tool_call_id
            converted.append(converted_msg)
        return converted

    def _convert_tools(
        self, tools: list[dict[str, Any]] | None
    ) -> list[dict[str, Any]] | None:
        """转换工具定义格式"""
        if not tools:
            return None

        # DashScope 使用与 OpenAI 兼容的工具格式
        converted = []
        for tool in tools:
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.get("name", tool.get("function", {}).get("name")),
                        "description": tool.get(
                            "description", tool.get("function", {}).get("description")
                        ),
                        "parameters": tool.get(
                            "parameters", tool.get("function", {}).get("parameters", {})
                        ),
                    },
                }
            )
        return converted

    @staticmethod
    def _get_attr_safe(obj: Any, key: str, default: Any = None) -> Any:
        """安全获取属性，兼容 dict 和 DashScope SDK 对象"""
        if isinstance(obj, dict):
            return obj.get(key, default)
        try:
            return getattr(obj, key, default)
        except (KeyError, AttributeError):
            # DashScope SDK 可能在 __getattr__ 中抛出 KeyError
            return default

    @staticmethod
    def _parse_single_tool_call(tc: Any, index: int) -> ToolCall:
        """解析单个 tool_call（兼容 dict 和对象）"""
        if isinstance(tc, dict):
            func = tc.get("function", {})
            call_id = tc.get("id", f"call_{index}")
            name = func.get("name", "unknown") if isinstance(func, dict) else "unknown"
            args_raw = func.get("arguments", "{}") if isinstance(func, dict) else "{}"
        else:
            call_id = getattr(tc, "id", f"call_{index}")
            func = getattr(tc, "function", None)
            name = "unknown"
            args_raw = "{}"
            if func:
                if isinstance(func, dict):
                    name = func.get("name", "unknown")
                    args_raw = func.get("arguments", "{}")
                else:
                    name = getattr(func, "name", "unknown")
                    args_raw = getattr(func, "arguments", "{}")

        # 解析 arguments
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw)
            except json.JSONDecodeError:
                args = {}
        elif isinstance(args_raw, dict):
            args = args_raw
        else:
            args = {}

        return ToolCall(id=call_id, name=name, arguments=args)

    def _parse_tool_calls(self, message: Any) -> list[ToolCall] | None:
        """从响应 message 中解析 tool_calls 列表"""
        try:
            raw_tool_calls = self._get_attr_safe(message, "tool_calls")

            # 对象模式下 __getattr__ 可能返回 None，再尝试 __dict__
            if raw_tool_calls is None and not isinstance(message, dict):
                try:
                    msg_dict = vars(message) if hasattr(message, "__dict__") else {}
                    raw_tool_calls = msg_dict.get("tool_calls")
                except Exception:
                    pass

            if not raw_tool_calls:
                return None

            tool_calls = [
                self._parse_single_tool_call(tc, i)
                for i, tc in enumerate(raw_tool_calls)
            ]
            logger.debug("Parsed tool calls", count=len(tool_calls))
            return tool_calls

        except Exception as e:
            logger.warning("Failed to parse tool_calls", error=str(e), error_type=type(e).__name__)
            return None

    def _parse_response(self, response: GenerationResponse) -> LLMResponse:
        """解析 DashScope 响应"""
        if response.status_code != 200:
            logger.error(
                "Qwen API error",
                status_code=response.status_code,
                message=response.message,
            )
            raise Exception(f"Qwen API error: {response.message}")

        output = response.output
        
        # 处理 output 可能是字典或对象的情况
        if isinstance(output, dict):
            choices = output.get("choices", [])
        else:
            choices = getattr(output, "choices", []) or []

        if not choices:
            return LLMResponse(content="")

        choice = choices[0]
        
        # 处理 choice 可能是字典或对象的情况
        if isinstance(choice, dict):
            message = choice.get("message", {})
            finish_reason = choice.get("finish_reason")
        else:
            message = getattr(choice, "message", {}) or {}
            finish_reason = getattr(choice, "finish_reason", None)

        # 获取 content
        if isinstance(message, dict):
            content = message.get("content", "") or ""
        else:
            content = getattr(message, "content", "") or ""

        # 解析工具调用
        tool_calls = self._parse_tool_calls(message)

        # 使用量统计
        usage = None
        try:
            resp_usage = response.usage
            if resp_usage:
                if isinstance(resp_usage, dict):
                    usage = {
                        "prompt_tokens": resp_usage.get("input_tokens", 0),
                        "completion_tokens": resp_usage.get("output_tokens", 0),
                        "total_tokens": resp_usage.get("total_tokens", 0),
                    }
                else:
                    usage = {
                        "prompt_tokens": getattr(resp_usage, "input_tokens", 0),
                        "completion_tokens": getattr(resp_usage, "output_tokens", 0),
                        "total_tokens": getattr(resp_usage, "total_tokens", 0),
                    }
        except Exception:
            pass

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            model=self.model,
            finish_reason=finish_reason,
        )

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> LLMResponse:
        """发送聊天请求"""
        logger.debug(
            "Qwen chat request",
            model=self.model,
            message_count=len(messages),
            has_tools=bool(tools),
        )

        # 记录开始时间
        start_time = time.time()

        # 构建请求参数
        converted_messages = self._convert_messages(messages)
        request_params: dict[str, Any] = {
            "model": self.model,
            "messages": converted_messages,
            "api_key": self.api_key,
            "result_format": "message",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        # 添加工具
        if tools:
            request_params["tools"] = self._convert_tools(tools)
            if tool_choice:
                request_params["tool_choice"] = tool_choice

        # 调用 API（Generation.call 是同步阻塞的，用 to_thread 避免阻塞事件循环）
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(Generation.call, **request_params),
                timeout=LLM.CHAT_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.error("Qwen API timeout", model=self.model, timeout=LLM.CHAT_TIMEOUT)
            raise TimeoutError(f"Qwen API call timed out after {LLM.CHAT_TIMEOUT}s")

        # 计算耗时
        duration_ms = (time.time() - start_time) * 1000

        # 调试日志：查看原始响应结构
        logger.debug(
            "Qwen raw response",
            status_code=response.status_code,
            output_type=type(response.output).__name__,
            output_keys=list(response.output.keys()) if isinstance(response.output, dict) else dir(response.output),
        )

        result = self._parse_response(response)

        # 记录到 Langfuse
        _log_to_langfuse(
            model=self.model,
            messages=converted_messages,
            output=result.content,
            usage=result.usage,
            duration_ms=duration_ms,
            session_id=session_id,
            tool_calls=[{"name": tc.name, "args": tc.arguments} for tc in result.tool_calls] if result.tool_calls else None,
        )

        logger.info(
            "Qwen chat response",
            model=self.model,
            has_content=bool(result.content),
            tool_calls_count=len(result.tool_calls) if result.tool_calls else 0,
            usage=result.usage,
            duration_ms=round(duration_ms, 2),
        )

        return result

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """生成文本嵌入向量"""
        logger.debug("Qwen embedding request", text_count=len(texts))

        # DashScope Embedding API（同步阻塞，用 to_thread 避免阻塞事件循环）
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    TextEmbedding.call,
                    model=settings.embedding_model,
                    input=texts,
                    api_key=self.api_key,
                ),
                timeout=LLM.EMBEDDING_TIMEOUT,
            )
        except asyncio.TimeoutError:
            logger.error("Qwen embedding timeout", timeout=LLM.EMBEDDING_TIMEOUT)
            raise TimeoutError(f"Qwen embedding call timed out after {LLM.EMBEDDING_TIMEOUT}s")

        if response.status_code != 200:
            logger.error(
                "Qwen embedding error",
                status_code=response.status_code,
                message=response.message,
            )
            raise Exception(f"Qwen embedding error: {response.message}")

        embeddings = [item["embedding"] for item in response.output["embeddings"]]

        logger.info(
            "Qwen embedding response",
            text_count=len(texts),
            dimension=len(embeddings[0]) if embeddings else 0,
        )

        return embeddings


def get_llm(
    model: str | None = None,
    temperature: float | None = None,
) -> QwenProvider:
    """
    获取 LLM Provider 实例

    便捷函数，使用默认配置创建 QwenProvider
    """
    return QwenProvider(
        model=model or settings.llm_model,
        temperature=temperature or settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )

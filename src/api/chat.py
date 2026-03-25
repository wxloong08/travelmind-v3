"""Chat SSE 端点"""

import json
from typing import AsyncGenerator

import structlog
from fastapi import APIRouter, Request
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from src.graph.orchestrator import build_graph

logger = structlog.get_logger()
router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


@router.post("/stream")
async def chat_stream(request: Request, body: ChatRequest):
    """流式聊天端点 — SSE 推送进度和结果"""

    async def event_generator() -> AsyncGenerator[dict, None]:
        graph = build_graph()

        # 初始化 state
        initial_state = {
            "user_message": body.message,
            "session_id": body.session_id or "anonymous",
            "user_id": "anonymous",
            "guides": [],
            "pois": [],
            "restaurants": [],
            "worker_errors": [],
            "progress_messages": [],
            "weather": None,
            "travel_brief": None,
            "itinerary": None,
            "review_count": 0,
            "review_passed": False,
            "review_feedback": "",
            "current_phase": "understand",
            "next_action": "continue",
        }

        yield {"event": "start", "data": json.dumps({"session_id": body.session_id})}

        # 流式执行图
        async for event in graph.astream(initial_state, stream_mode="updates"):
            for node_name, updates in event.items():
                # 推送进度消息
                for msg in updates.get("progress_messages", []):
                    yield {"event": "progress", "data": json.dumps(msg, ensure_ascii=False)}

                # 如果到了 output 阶段，推送最终结果
                if node_name == "output":
                    yield {
                        "event": "done",
                        "data": json.dumps({
                            "phase": "output",
                            "message": "行程规划完成",
                        }, ensure_ascii=False),
                    }

                # 检查客户端断开
                if await request.is_disconnected():
                    logger.info("Client disconnected")
                    return

    return EventSourceResponse(event_generator())

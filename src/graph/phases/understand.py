"""Phase 1: 意图理解"""

import structlog
from src.graph.state import PlanState

logger = structlog.get_logger()


async def understand_node(state: PlanState) -> dict:
    logger.info("Phase 1: Understand", message=state["user_message"][:50])
    return {
        "current_phase": "research",
        "progress_messages": [{"type": "phase", "phase": "understand", "message": "正在理解您的需求..."}],
    }

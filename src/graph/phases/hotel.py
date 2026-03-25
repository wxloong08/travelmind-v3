"""Phase 4: 酒店选址"""

import structlog
from src.graph.state import PlanState

logger = structlog.get_logger()


async def hotel_node(state: PlanState) -> dict:
    logger.info("Phase 4: Hotel (stub)")
    return {
        "current_phase": "review",
        "progress_messages": [{"type": "phase", "phase": "hotel", "message": "正在推荐酒店..."}],
    }

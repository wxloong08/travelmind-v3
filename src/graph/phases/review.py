"""Phase 5: 评审"""

import structlog
from src.graph.state import PlanState

logger = structlog.get_logger()


async def review_node(state: PlanState) -> dict:
    logger.info("Phase 5: Review (stub)")
    return {
        "current_phase": "output",
        "review_passed": True,
        "review_count": state.get("review_count", 0) + 1,
        "progress_messages": [{"type": "phase", "phase": "review", "message": "正在评审行程..."}],
    }

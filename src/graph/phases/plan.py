"""Phase 3: 行程规划"""

import structlog
from src.graph.state import PlanState

logger = structlog.get_logger()


async def plan_node(state: PlanState) -> dict:
    logger.info("Phase 3: Plan (stub)")
    return {
        "current_phase": "hotel",
        "progress_messages": [{"type": "phase", "phase": "plan", "message": "正在规划行程..."}],
    }

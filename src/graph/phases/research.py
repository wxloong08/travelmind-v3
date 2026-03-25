"""Phase 2: 并行研究（空壳 — Stage 2 实现 fan-out）"""

import structlog
from src.graph.state import PlanState

logger = structlog.get_logger()


async def research_node(state: PlanState) -> dict:
    logger.info("Phase 2: Research (stub)")
    return {
        "current_phase": "plan",
        "progress_messages": [{"type": "phase", "phase": "research", "message": "正在收集旅行信息..."}],
    }

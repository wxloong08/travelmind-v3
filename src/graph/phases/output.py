"""Phase 6: 结果输出"""

import structlog
from src.graph.state import PlanState

logger = structlog.get_logger()


async def output_node(state: PlanState) -> dict:
    logger.info("Phase 6: Output (stub)")
    return {
        "current_phase": "output",
        "progress_messages": [{"type": "phase", "phase": "output", "message": "行程规划完成！"}],
    }

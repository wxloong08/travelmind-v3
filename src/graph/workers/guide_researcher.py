"""Worker: 攻略研究员 — Scrapling/Jina 爬取 + LLM 摘要"""

import json
import re

import structlog

from src.config import settings
from src.graph.state import GuideDigest, WorkerError
from src.llm.base import Message
from src.skills.jina_reader import JinaReader

logger = structlog.get_logger()

_DIGEST_PROMPT = """你是旅行攻略分析专家。请从以下网页内容中提取关键旅行信息。

网页内容:
{content}

请输出 JSON 格式:
```json
{{
    "title": "攻略标题",
    "suggested_schedule": ["Day 1: xxx", "Day 2: xxx"],
    "must_do": ["必做事项1", "必做事项2"],
    "avoid": ["避坑1", "避坑2"],
    "food_recommendations": ["推荐美食1", "推荐美食2"],
    "transport_tips": ["交通建议1"],
    "estimated_cost": "预计花费"
}}
```

只输出 JSON，不要其他内容。如果内容不是旅行攻略，所有字段填空列表。"""


async def guide_researcher_node(state: dict) -> dict:
    """攻略研究员 Worker"""
    query = state.get("query", "")
    destination = state.get("destination", "")
    logger.info("Worker: guide_researcher", query=query[:50])

    try:
        # Step 1: 用 Jina 搜索攻略
        reader = JinaReader(api_key=settings.jina_api_key)
        try:
            search_result = await reader.search(f"{query} 旅行攻略")

            if not search_result or len(search_result.strip()) < 100:
                logger.warning("Guide researcher: no search results", query=query)
                return {
                    "guides": [],
                    "worker_errors": [WorkerError(worker="guide_researcher", error="No search results", recoverable=True)],
                    "progress_messages": [{"type": "worker_progress", "agent": "guide_researcher", "status": "done", "summary": f"未找到 {query} 相关攻略"}],
                }

            # Step 2: 用 LLM 提取结构化信息
            if not settings.llm_configured:
                return {
                    "guides": [],
                    "worker_errors": [WorkerError(worker="guide_researcher", error="LLM not configured", recoverable=True)],
                    "progress_messages": [{"type": "worker_progress", "agent": "guide_researcher", "status": "error", "summary": "LLM 未配置"}],
                }

            from src.llm.qwen import QwenProvider

            llm = QwenProvider(model=settings.llm_model, api_key=settings.dashscope_api_key)
            # 截取前 3000 字符避免超长
            content_truncated = search_result[:3000]
            prompt = _DIGEST_PROMPT.format(content=content_truncated)

            resp = await llm.chat([
                Message(role="system", content="你是旅行攻略分析专家，只输出 JSON。"),
                Message(role="user", content=prompt),
            ])

            # 解析 JSON
            content = resp.content.strip()
            if "```" in content:
                json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
                if json_match:
                    content = json_match.group(1).strip()

            data = json.loads(content)
            guide = GuideDigest(
                source_url=f"jina-search:{query}",
                title=data.get("title", query),
                suggested_schedule=data.get("suggested_schedule", []),
                must_do=data.get("must_do", []),
                avoid=data.get("avoid", []),
                food_recommendations=data.get("food_recommendations", []),
                transport_tips=data.get("transport_tips", []),
                estimated_cost=data.get("estimated_cost"),
            )

            return {
                "guides": [guide],
                "progress_messages": [{"type": "worker_progress", "agent": "guide_researcher", "status": "done", "summary": f"攻略: {guide.title}"}],
            }
        finally:
            await reader.close()

    except Exception as e:
        logger.warning("Guide researcher failed", error=str(e))
        return {
            "guides": [],
            "worker_errors": [WorkerError(worker="guide_researcher", error=str(e), recoverable=True)],
            "progress_messages": [{"type": "worker_progress", "agent": "guide_researcher", "status": "error", "summary": f"攻略搜索失败: {e}"}],
        }

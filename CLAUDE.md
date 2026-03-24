# TravelMind v3

多 Agent 旅行规划系统。用户发一句话需求 → 多 Agent 并行采集真实数据 → 行程规划 → 评审 → 输出。

## 技术栈
- Python 3.12+, LangGraph, FastAPI, DashScope Qwen, DeepSeek
- Scrapling + r.jina.ai + 高德 WebService API

## 项目结构
- `src/` — 后端代码
- `src/graph/` — LangGraph 编排
- `src/skills/` — 爬虫、高德 API 等工具
- `src/llm/` — LLM Provider 层
- `tests/` — 测试

## 开发命令
- `uv run pytest` — 运行测试
- `uv run uvicorn src.main:app --reload` — 启动开发服务器
- `uv run ruff check src/` — lint

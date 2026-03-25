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

## 已实现模块

### src/config/ — 配置管理
- `settings.py` — pydantic-settings 配置类，支持 .env 加载，含 LLM/高德/Jina/DB 等配置项
- `constants.py` — 冻结常量（LLM/AMAP/SCRAPLING/JINA/PLANNING 超时/QPS 等）

### src/llm/ — LLM Provider 层（从 v2 迁移）
- `base.py` — 抽象基类 LLMProvider + Message/LLMResponse/ToolCall 数据类 + LLMProviderFactory
- `qwen.py` — 通义千问 DashScope 实现（支持 tool calling + streaming）
- `deepseek.py` — DeepSeek OpenAI 兼容实现（支持 tool calling + streaming）

### src/skills/ — 数据采集工具
- `rate_limiter.py` — 令牌桶限流器 + 全局注册表 get_limiter()
- `amap_client.py` — 高德 WebService API 异步客户端（POI/附近搜索/路线/天气/地理编码）
- `jina_reader.py` — Jina Reader API 客户端（网页→Markdown 提取 + 搜索，限流 2 QPS）
- `scrapling_reader.py` — Scrapling 爬虫（普通模式 + 隐身模式，反爬能力强）

### src/graph/ — LangGraph 编排
- `state.py` — Pydantic 数据模型（TravelBrief/POIInfo/GuideDigest/Location/RestaurantInfo/RouteInfo/DayWeather/WeatherForecast/ResearchPack/Activity/HotelRecommendation/BudgetEstimate/DayPlan/Itinerary/WorkerError）+ LangGraph PlanState TypedDict（含 operator.add reducer 用于 fan-out 合并）
- `orchestrator.py` — build_graph() 构建 6 阶段主图：understand → research → plan → hotel → review → output，review 有条件路由（通过→output，不通过→plan，最多 2 轮）
- `phases/understand.py` — Phase 1 意图理解（空壳）
- `phases/research.py` — Phase 2 并行研究（空壳，Stage 2 实现 fan-out）
- `phases/plan.py` — Phase 3 行程规划（空壳）
- `phases/hotel.py` — Phase 4 酒店选址（空壳）
- `phases/review.py` — Phase 5 评审（空壳，直接 pass）
- `phases/output.py` — Phase 6 结果输出（空壳）

### src/api/ — FastAPI 路由
- `router.py` — API 路由注册，前缀 `/api/v1`
- `chat.py` — POST `/api/v1/chat/stream` SSE 端点，流式推送 progress/done 事件

### src/main.py — FastAPI 入口
- app 实例 + CORS + lifespan + GET `/health`

## 开发命令
- `uv run pytest` — 运行测试
- `uv run uvicorn src.main:app --reload` — 启动开发服务器
- `uv run ruff check src/` — lint

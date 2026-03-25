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
- `orchestrator.py` — build_graph() 构建主图：understand → Send() fan-out(4 Workers 并行) → plan → hotel → review → output，review 有条件路由（通过→output，不通过→plan，最多 2 轮）
- `phases/understand.py` — Phase 1 意图理解：LLM 解析用户消息→TravelBrief，失败时 regex fallback（支持 24 个常见城市 + 天数/晚数提取）
- `phases/research.py` — Phase 2 Send() fan-out 调度器：根据 TravelBrief 生成 Worker Send 列表（guide_researcher*N + poi_explorer + food_scout + weather_checker）
- `workers/guide_researcher.py` — 攻略研究员：Jina 搜索攻略 → LLM 提取结构化 GuideDigest（标题/行程建议/必做/避坑/美食/交通）
- `workers/poi_explorer.py` — 景点探索员：高德 POI 搜索，按兴趣标签映射高德类型码，去重，输出 list[POIInfo]
- `workers/food_scout.py` — 美食侦探：高德餐饮 POI 搜索（特色美食/本地菜/小吃），去重，输出 list[RestaurantInfo]
- `workers/weather_checker.py` — 天气预报员：高德天气 API → WeatherForecast + 天气提示（带伞/保暖/户外）
- `phases/plan.py` — Phase 3 行程规划（空壳）
- `phases/hotel.py` — Phase 4 酒店选址（空壳）
- `phases/review.py` — Phase 5 评审（空壳，直接 pass）
- `phases/output.py` — Phase 6 结果输出（空壳）

### src/api/ — FastAPI 路由
- `router.py` — API 路由注册，前缀 `/api/v1`
- `chat.py` — POST `/api/v1/chat/stream` SSE 端点，流式推送 progress/done 事件

### src/main.py — FastAPI 入口
- app 实例 + CORS + lifespan + GET `/health`

## 安全注意事项
- **不使用 litellm**：LLM 层自行封装（qwen.py 直调 DashScope SDK，deepseek.py 直调 OpenAI SDK），避免 litellm 供应链攻击风险（ref: Karpathy 2025-03-25 推文）
- 项目有 76 个依赖包，定期用 `pip audit` 检查已知漏洞
- scrapling 较小众，需关注其依赖链安全

## 开发命令
- `uv run pytest` — 运行测试
- `uv run uvicorn src.main:app --reload` — 启动开发服务器
- `uv run ruff check src/` — lint

# TravelMind v3 — 多 Agent 旅行规划系统架构设计

> 日期: 2026-03-24
> 状态: 设计阶段

## 1. 项目定位

用户发一句话需求 → 多 Agent 并行采集真实数据 → 基于真实路线规划行程 → 动态 persona 评审优化 → 输出可执行的行程方案。

Web 应用，支持多用户并发，实时进度反馈。

## 2. 技术栈

| 层 | 选型 | 理由 |
|----|------|------|
| Agent 编排 | LangGraph（Send() fan-out + subgraph） | 原生并行、checkpoint、streaming |
| LLM | DashScope Qwen（主力） + DeepSeek（评审） | 成本可控，中文能力强 |
| 数据采集 | Scrapling（攻略爬取，主力）+ r.jina.ai（辅助）+ 高德 WebService API | Scrapling 反爬能力强、jina 零配置 fallback、高德真实地理数据 |
| 用户记忆 | Markdown 文件 + pgvector | OpenClaw 风格，轻量 + 语义检索（审核后从 SQLite-vec 改为 pgvector） |
| 后端框架 | FastAPI + uvicorn | 异步原生、SSE 支持 |
| 数据库 | PostgreSQL（行程持久化）+ Redis（checkpoint） | 成熟稳定 |
| 前端 | React + Zustand + Tailwind | 从 v2 迁移 UI 组件 |
| Python | 3.12+ | 性能 + 类型提示 |

## 3. 系统架构总览

```
┌──────────────────────────────────────────────────────────┐
│                     Frontend (React)                      │
│                                                           │
│  ChatPanel ─── ProgressPanel ─── ItineraryView ─── Map    │
│       │              ▲                ▲              ▲    │
│       │              │ SSE            │              │    │
└───────┼──────────────┼────────────────┼──────────────┼────┘
        │ POST         │               │              │
        ▼              │               │              │
┌──────────────────────┼───────────────┼──────────────┼────┐
│  FastAPI Gateway     │               │              │    │
│  ├─ /chat/stream ────┘               │              │    │
│  ├─ /trips/* ─────────────────────────┘              │    │
│  ├─ /auth/* (JWT)                                    │    │
│  └─ /map/* ──────────────────────────────────────────┘    │
│              │                                            │
│              ▼                                            │
│  ┌────────────────────────────────────────────────────┐   │
│  │           LangGraph Orchestrator                    │   │
│  │                                                     │   │
│  │  Understand ──→ Research (fan-out) ──→ Plan         │   │
│  │                                          │          │   │
│  │                                    Hotel Placement  │   │
│  │                                          │          │   │
│  │                                       Review        │   │
│  │                                       │    │        │   │
│  │                                    pass   fail──→Plan│   │
│  │                                       │             │   │
│  │                                     Output          │   │
│  └────────────────────────────────────────────────────┘   │
│              │                                            │
│              ▼                                            │
│  ┌──────────────────┐  ┌──────────┐  ┌────────────────┐  │
│  │  External APIs    │  │  Memory   │  │  Database      │  │
│  │  ├─ r.jina.ai    │  │  ├─ .md   │  │  ├─ PostgreSQL │  │
│  │  ├─ 高德 API     │  │  └─ vec   │  │  └─ Redis      │  │
│  │  └─ LLM APIs     │  │          │  │                │  │
│  └──────────────────┘  └──────────┘  └────────────────┘  │
└──────────────────────────────────────────────────────────┘
```

## 4. 核心流程详解

### Phase 1: Understand（意图理解 + 记忆召回）

**输入**: 用户消息 + session context
**输出**: `TravelBrief` 结构化需求

```python
class TravelBrief(BaseModel):
    destination: str              # 目的地
    days: int                     # 天数
    nights: int                   # 晚数
    travel_style: str             # 旅行风格（休闲/紧凑/深度/亲子/情侣...）
    budget_level: str             # 预算等级（economy/moderate/luxury）
    budget_per_day: int | None    # 每日预算（元）
    must_visit: list[str]         # 必去景点
    interests: list[str]          # 兴趣标签（美食/历史/自然/购物...）
    dietary: list[str]            # 饮食偏好/忌口
    accommodation_pref: str       # 住宿偏好（连锁快捷/精品/高端）
    transport_pref: str           # 交通偏好（公交优先/打车优先/步行优先）
    special_needs: list[str]      # 特殊需求（轮椅/婴儿车/宠物...）
    start_date: str | None        # 出发日期
    user_memory_context: str      # 从记忆系统召回的相关上下文
```

**流程**:
1. LLM 解析用户自然语言 → 提取结构化字段
2. 向量检索用户记忆（`profile.md` + 历史 `trips/*.md` + `feedback.md`）
3. 用记忆补全缺失字段（如用户没说预算，但历史记录显示一直选300-500酒店）
4. 输出 TravelBrief

### Phase 2: Research（多 Worker 并行采集）

使用 LangGraph `Send()` API 实现 fan-out 并行：

```python
def orchestrate_research(state: PlanState) -> list[Send]:
    brief = state["travel_brief"]
    sends = []

    # 攻略研究员 — 按必去景点拆分，每个景点一个 Worker
    for place in brief.must_visit:
        sends.append(Send("guide_researcher", {
            "query": f"{brief.destination} {place} 攻略 行程安排",
            "destination": brief.destination,
        }))
    # 通用攻略
    sends.append(Send("guide_researcher", {
        "query": f"{brief.destination} {brief.days}天 {brief.travel_style} 攻略",
        "destination": brief.destination,
    }))

    # 景点探索员
    sends.append(Send("poi_explorer", {
        "destination": brief.destination,
        "interests": brief.interests,
    }))

    # 美食侦探
    sends.append(Send("food_scout", {
        "destination": brief.destination,
        "dietary": brief.dietary,
    }))

    # 天气预报员
    sends.append(Send("weather_checker", {
        "destination": brief.destination,
        "start_date": brief.start_date,
    }))

    return sends
```

#### Worker 详细设计

**攻略研究员 (guide_researcher)**
- 工具: Scrapling AsyncFetcher（主力）+ r.jina.ai（fallback）
- 流程: 构造搜索 URL → Scrapling 提取全文（反爬绕过）→ 失败时 fallback 到 jina → LLM 摘要提取
- 输出: `GuideDigest`（结构化攻略摘要）
- 并发: 按景点/主题拆分，可能 3-5 个实例并行（Scrapling 无外部并发限制）

```python
class GuideDigest(BaseModel):
    source_url: str
    title: str
    suggested_schedule: list[str]    # 建议的时间安排
    must_do: list[str]               # 必做事项
    avoid: list[str]                 # 避坑提示
    food_recommendations: list[str]  # 美食推荐
    transport_tips: list[str]        # 交通建议
    estimated_cost: str | None       # 费用参考
    raw_content: str                 # 原始内容（供 Planner 参考）
```

**景点探索员 (poi_explorer)**
- 工具: 高德 POI 搜索 API
- 流程: 按兴趣标签搜索多类型 POI → 获取坐标/评分/类型 → 去重排序
- 输出: `list[POIInfo]`

```python
class POIInfo(BaseModel):
    id: str
    name: str
    category: str          # 景点/公园/博物馆/古迹...
    lat: float
    lng: float
    address: str
    district: str          # 区域
    rating: float | None
    cost: int | None       # 门票价格
    opening_hours: str | None
    visit_duration_min: int  # 建议游览时长
    tags: list[str]
```

**美食侦探 (food_scout)**
- 工具: 高德 POI 搜索 + r.jina.ai（爬大众点评/小红书美食帖）
- 流程: 高德搜餐厅 POI → jina 爬取热门美食帖补充信息 → 合并
- 输出: `list[RestaurantInfo]`

```python
class RestaurantInfo(BaseModel):
    id: str
    name: str
    lat: float
    lng: float
    address: str
    cuisine: str           # 菜系
    avg_price: int | None  # 人均
    rating: float | None
    signature_dishes: list[str]  # 招牌菜
    tags: list[str]
```

**交通规划师 (route_planner)**
- 工具: 高德路线规划 API（驾车/公交/步行）
- 调用时机: Phase 3 (Plan) 期间按需调用，不在 Research 阶段
- 输入: 起点坐标 + 终点坐标 + 偏好交通方式
- 输出: `RouteInfo`

```python
class RouteInfo(BaseModel):
    origin: str            # 起点名称
    destination: str       # 终点名称
    distance_km: float     # 距离
    duration_min: int      # 耗时
    transport_mode: str    # 步行/公交/驾车/骑行
    cost: int | None       # 交通费用
    route_summary: str     # "地铁1号线 → 步行800m"
```

**天气预报员 (weather_checker)**
- 工具: 高德天气 API
- 输出: `WeatherForecast`

```python
class WeatherForecast(BaseModel):
    city: str
    forecasts: list[DayWeather]

class DayWeather(BaseModel):
    date: str
    day_weather: str     # 晴/多云/小雨...
    night_weather: str
    day_temp: int
    night_temp: int
    day_wind: str
    tips: str            # "建议带伞" / "适合户外"
```

#### Research Reduce（汇总）

所有 Worker 结果汇总为 `ResearchPack`：

```python
class ResearchPack(BaseModel):
    guides: list[GuideDigest]
    pois: list[POIInfo]
    restaurants: list[RestaurantInfo]
    weather: WeatherForecast | None
    research_summary: str  # LLM 生成的一段话概括所有发现
```

### Phase 3: Plan（行程规划）

**输入**: TravelBrief + ResearchPack + 用户记忆
**输出**: `Itinerary`

Planner 的核心约束:
1. 所有景点/餐厅必须来自 ResearchPack（保证有真实坐标）
2. 同一天的景点间距离不超过合理范围（城市 30km，风景区 80km）
3. 每天活动时长 8-10 小时，不过度疲劳
4. 餐厅就近安排（上一个景点附近）
5. 参考攻略中的时间安排建议

规划完成后，**调用交通规划师**计算每对相邻活动之间的真实路线：

```python
# Planner 输出初步行程后
for day in itinerary.days:
    for i in range(len(day.activities) - 1):
        route = await route_planner.plan(
            origin=day.activities[i].location,
            destination=day.activities[i+1].location,
            mode=brief.transport_pref,
        )
        day.activities[i].route_to_next = route
```

```python
class Itinerary(BaseModel):
    destination: str
    days: list[DayPlan]
    total_budget_estimate: BudgetEstimate

class DayPlan(BaseModel):
    day_number: int
    date: str | None
    theme: str                       # "西湖深度游" / "灵隐寺+北高峰"
    activities: list[Activity]
    hotel: HotelRecommendation | None  # Phase 4 填充

class Activity(BaseModel):
    time_start: str                  # "09:00"
    time_end: str                    # "11:30"
    type: str                        # sight/food/transport/free
    name: str
    location: Location               # lat, lng, address
    duration_min: int
    cost: int | None
    tips: str | None                 # 来自攻略的实用建议
    route_to_next: RouteInfo | None  # 到下一个活动的交通

class Location(BaseModel):
    lat: float
    lng: float
    address: str
```

### Phase 4: Hotel Placement（酒店选址）

**输入**: Itinerary（已有景点和路线）
**输出**: 每晚酒店推荐

```python
for day in itinerary.days:
    if day.day_number < itinerary.total_days:  # 最后一天不需要住宿
        last_activity = day.activities[-1]
        hotels = await amap.search_nearby(
            location=last_activity.location,
            keywords="酒店",
            radius=3000,  # 3km 范围
            sort_by="distance",
        )
        day.hotel = select_best_hotel(
            hotels,
            budget=brief.budget_level,
            pref=brief.accommodation_pref,
        )
```

```python
class HotelRecommendation(BaseModel):
    name: str
    location: Location
    price_range: str        # "300-500元/晚"
    rating: float | None
    distance_to_last: str   # "距最后一个景点800m"
    tags: list[str]         # "近地铁" / "含早餐"
    alternatives: list[HotelOption]  # 备选 2-3 个
```

### Phase 5: Review（动态 persona 评审）

**输入**: TravelBrief + 完整 Itinerary + 用户记忆
**输出**: 通过 / 修改意见

```python
# 动态生成 persona
persona_prompt = f"""
你是一位真实的旅行者，个人画像如下：
- 旅行风格：{brief.travel_style}
- 预算水平：{brief.budget_level}
- 兴趣偏好：{', '.join(brief.interests)}
- 特殊需求：{', '.join(brief.special_needs)}
- 历史偏好：{user_memory_context}

请你以第一人称视角，逐日审查这份行程。
重点关注：
1. 节奏是否合理（会不会太赶或太松）
2. 距离是否合理（两个景点之间会不会太远）
3. 餐厅选择是否匹配你的口味和预算
4. 酒店位置是否方便
5. 有没有遗漏你真正想去的地方
6. 整体体验是否值得这个价格

如果满意，输出 PASS。
如果不满意，输出具体修改意见（指出哪天哪个活动有什么问题，建议怎么改）。
"""
```

**评审循环**:
- 最多 2 轮（`PLANNING.MAX_REFLECTIONS`）
- 不通过 → 修改意见回传给 Planner → 重新规划 → 再评审
- 超过 2 轮仍不通过 → 强制输出当前最佳版本

### Phase 6: Output（结果输出 + 记忆更新）

1. 将 Itinerary 序列化为前端期望的 JSON 格式
2. 生成自然语言描述（LLM 总结行程亮点）
3. SSE 流式推送给前端
4. 异步更新用户记忆：
   - 追加 `trips/2026-03-24-杭州.md`
   - 更新 `profile.md`（如果发现新偏好）
   - 计算 embedding 存入 `embeddings.db`

## 5. 用户记忆系统

### 存储结构

```
data/
  memory/
    users/
      {user_id}/
        profile.md           # 持久偏好
        feedback.md           # 累积反馈
        trips/
          2026-03-24-杭州.md  # 行程摘要 + 反馈
          2026-02-20-北京.md
  # 向量索引存储在 PostgreSQL pgvector 中（不再使用 SQLite-vec）
```

### profile.md 格式

```markdown
---
user_id: abc123
updated_at: 2026-03-24
---

## 旅行偏好
- 风格：休闲为主，不喜欢赶路
- 预算：中等偏上，酒店通常选300-500元
- 住宿：偏好亚朵、全季等中端连锁
- 交通：优先地铁+步行，短途可打车
- 饮食：喜欢本地特色，不吃辣

## 兴趣
- 历史文化、博物馆
- 自然风景
- 当地美食（不是网红店）

## 避免
- 人多拥挤的景点（国庆期间的西湖）
- 行程太紧，一天超过3个景点会累
- 购物行程
```

### 记忆检索流程

```python
async def recall_user_memory(user_id: str, query: str) -> str:
    """语义检索用户记忆"""
    # 1. 加载 profile.md（始终注入）
    profile = read_file(f"memory/users/{user_id}/profile.md")

    # 2. 向量检索相关历史
    query_embedding = await embed(query)
    relevant_memories = await pgvector_search(
        user_id=user_id,
        query_vec=query_embedding,
        top_k=3,
    )

    # 3. 组合为上下文
    return f"{profile}\n\n## 相关历史\n{relevant_memories}"
```

## 6. SSE 进度推送协议

### 事件类型

```typescript
// 阶段变更
{ type: "phase", phase: "understand" | "research" | "plan" | "hotel" | "review" | "output", message: string }

// Worker 进度
{ type: "worker_progress", agent: string, status: "running" | "done" | "error", summary: string }

// 行程数据（最终）
{ type: "itinerary", data: Itinerary }

// 自然语言回复（打字机效果）
{ type: "token", content: string }

// 完成
{ type: "done", session_id: string, trip_id: string }

// 错误
{ type: "error", message: string }
```

### 前端进度面板消费示例

```
Phase: research (40%)

✅ 攻略研究员   找到5篇高质量攻略
✅ 景点探索员   筛选出12个景点
🔄 美食侦探    正在搜索西湖附近的餐厅...
✅ 天气预报员   未来3天晴转多云，15-22°C
⏳ 交通规划     等待行程确定
⏳ 酒店选址     等待行程确定
```

## 7. 项目结构

```
travelmind-v3/
├── pyproject.toml
├── .env.example
├── CLAUDE.md
│
├── src/
│   ├── main.py                    # FastAPI 入口 + lifespan
│   ├── config/
│   │   ├── settings.py            # 环境变量配置
│   │   └── constants.py           # 常量
│   │
│   ├── api/
│   │   ├── router.py              # 路由注册
│   │   ├── chat.py                # /chat/stream 端点
│   │   ├── trips.py               # /trips CRUD
│   │   ├── auth.py                # /auth JWT
│   │   └── schemas.py             # Pydantic 请求/响应模型
│   │
│   ├── graph/
│   │   ├── orchestrator.py        # 主图定义（Phase 串联）
│   │   ├── state.py               # PlanState TypedDict
│   │   ├── phases/
│   │   │   ├── understand.py      # Phase 1
│   │   │   ├── research.py        # Phase 2（fan-out 调度）
│   │   │   ├── plan.py            # Phase 3
│   │   │   ├── hotel.py           # Phase 4
│   │   │   ├── review.py          # Phase 5
│   │   │   └── output.py          # Phase 6
│   │   └── workers/
│   │       ├── guide_researcher.py
│   │       ├── poi_explorer.py
│   │       ├── food_scout.py
│   │       ├── route_planner.py
│   │       └── weather_checker.py
│   │
│   ├── skills/                    # 可复用工具能力
│   │   ├── scrapling_reader.py    # Scrapling 爬取封装（主力）
│   │   ├── jina_reader.py         # r.jina.ai 封装（辅助 fallback）
│   │   ├── amap_client.py         # 高德 API 封装
│   │   └── rate_limiter.py        # 全局限流（Redis-based）
│   │
│   ├── llm/
│   │   ├── base.py                # Provider 抽象
│   │   ├── qwen.py                # DashScope
│   │   └── deepseek.py            # DeepSeek
│   │
│   ├── memory/
│   │   ├── store.py               # 记忆读写
│   │   ├── embeddings.py          # 向量索引
│   │   └── recall.py              # 记忆检索
│   │
│   └── db/
│       ├── database.py            # SQLAlchemy async engine
│       ├── models.py              # ORM 模型
│       └── repositories.py        # 数据访问层
│
├── data/
│   └── memory/                    # 用户记忆存储
│       └── users/
│
├── frontend/                      # React 前端（从 v2 迁移）
│   ├── src/
│   │   ├── App.jsx
│   │   ├── api/client.js
│   │   ├── store/
│   │   ├── hooks/
│   │   ├── components/
│   │   │   ├── chat/
│   │   │   ├── progress/          # 新增：进度面板
│   │   │   ├── itinerary/
│   │   │   └── map/
│   │   └── lib/
│   └── package.json
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│
└── docs/
    └── plans/
```

## 8. 从 v2 迁移的模块

直接复用（微调即可）：
- `src/llm/base.py` — Provider 抽象层
- `src/llm/qwen.py` — DashScope 封装（已有 timeout + async）
- `src/llm/deepseek.py` — DeepSeek 封装（已有 timeout）
- `src/skills/rate_limiter.py` — 全局限流器
- `src/skills/amap_client.py` — 从 v2 `src/tools/amap.py` 迁移
- `src/db/` — 数据库层
- `frontend/src/components/` — UI 组件（chat、map、sidebar）
- `frontend/src/store/useAuthStore.js` — 认证状态

需要重写：
- 整个 `graph/` 层（新架构）
- `api/chat.py`（新的 SSE 协议）
- `frontend/src/hooks/useStreamChat.js`（新事件格式）
- `frontend/src/components/progress/`（新增进度面板）

不再需要：
- `src/graphs/nodes/` — 旧的线性流水线节点
- `src/graphs/state.py` — 26 字段的 AgentState
- `src/graphs/travel_graph.py` — 旧图定义
- `src/graphs/rule_checker.py` — 硬编码规则（被 Review persona 替代）
- `src/tools/search.py` — Bocha 搜索（被 r.jina.ai 替代）

## 9. 架构审核发现（Claude + Gemini 联合审核）

> 审核日期: 2026-03-24
> 审核方式: Claude 深度代码审查 + Gemini Web 搜索验证 + Codex gpt-5.3 架构审查
> 项目定位: 简历演示项目（P0 项可后续优化，不阻塞开发）

### 风险总览

| 技术点 | 风险等级 | 核心问题 | 紧迫度 |
|--------|---------|---------|--------|
| 高德 API QPS | **P0 高** | 默认 QPS=3，多用户秒破 | 演示项目可延后，加限流即可 |
| LangGraph Send() | **P1 低**（降级） | ~~三个 issue 均非 bug~~，需正确使用 fan-in 语法 | 按规范写即可 |
| SQLite-vec → pgvector | **P1 已解决** | 已决策迁移到 pgvector | — |
| 爬虫选型 | **P1 中** | jina Free 层 2 并发；Scrapling 更适合反爬场景 | 需评估双源策略 |
| 幂等性/job state | **P1 中** | 断线重试可能重复消费 API（Codex 发现） | 需 plan_run_id |
| Prompt injection | **P1 中** | 爬取内容 + 用户记忆直接注入 prompt（Codex 发现） | 需 sanitization |
| 时间语义 | **P2 低** | 日期/时间缺乏时区信息（Codex 发现） | 改为 ISO8601+tz |
| SSE 连接管理 | **P2 低中** | Zombie coroutine、长连接超时 | 工程化处理 |
| 可观测性 | **P2 低** | 无 tracing/metrics 设计（Codex 发现） | 后续补充 |

### 9.1 P0: 高德 API QPS 限制（Claude + Gemini 共同发现）

**事实**:
- 个人开发者默认 QPS = 3，所有 Key 共享额度
- 路线规划 API 10 分钟限额仅 5000 次
- 2025-05-20 起新定价策略，QPS 提升需按服务单独购买

**影响**: Research 阶段 poi_explorer + food_scout + weather_checker 同时请求高德；Plan 阶段 5 天行程约 20 次路线规划调用。多用户并发时 3 QPS 立即超限。

**行动项**:
- [ ] `rate_limiter.py` 必须是 **全局 Redis-based 限流器**（跨请求共享），QPS 硬限 <=3
- [ ] 引入缓存层: 同城市 POI 缓存 24h，同起终点路线缓存 1h
- [ ] 路线规划批量化: 收集所有请求后控制并发调用，而非串行逐个调用
- [ ] 申请高德企业认证或购买 QPS 提升包
- [ ] 并发规划数用 Semaphore 限制（如最多 10 个并行规划任务）

### 9.2 LangGraph Send() — 风险已澄清（降级为 P1 低）

**调查结论**: 三个 GitHub Issue 均非 Send() API 本身的 bug：

| Issue | 实际原因 | 对我们的影响 |
|-------|---------|------------|
| [#4026](https://github.com/langchain-ai/langgraph/issues/4026) fan-in 执行两次 | **用户错误** — 需用 `add_edge(["a", "b"], "target")` 列表语法 | 按规范写即可避免 |
| [#3380](https://github.com/langchain-ai/langgraph/issues/3380) checkpointer 不工作 | **设计限制** — 动态 Send() 数量跨 turn 不支持 checkpoint | 我们是单次规划，**不受影响** |
| [#6370](https://github.com/langchain-ai/langgraph/issues/6370) Runtime Context 丢失 | **与 Send() 无关** — LangGraph Studio resume 问题 | 本地执行不受影响 |

**最新版本**: langgraph 1.1.3 (2026-03-18)，建议 pin `langgraph>=1.1.0,<2.0.0`

**行动项**:
- [ ] fan-in 时使用列表语法: `builder.add_edge(["guide_researcher", "poi_explorer", "food_scout", "weather_checker"], "reduce")`
- [ ] `state.py` 为每个 list 字段定义 reducer:
  ```python
  class PlanState(TypedDict):
      guides: Annotated[list[GuideDigest], operator.add]
      pois: Annotated[list[POIInfo], operator.add]
      restaurants: Annotated[list[RestaurantInfo], operator.add]
      worker_errors: Annotated[list[WorkerError], operator.add]
  ```
- [ ] 每个 Worker 内部 try-except，失败返回空结果 + WorkerError，不抛异常
- [ ] 如需多轮对话 + checkpoint，使用 functional API (`@entrypoint` + `@task` + `entrypoint.final(save=...)`)

### 9.3 P1: SQLite-vec → pgvector（Gemini 建议，Claude 认同）

**问题**: sqlite-vec v0.1.x 不成熟，无 ANN 索引（DiskANN 标记 "coming soon"），SQLite 文件级写锁在多用户并发时排队。

**决策变更**: 既然技术栈已有 PostgreSQL，直接用 **pgvector** 扩展:
- 支持 IVFFlat 和 HNSW 索引，生产就绪
- 与现有 SQLAlchemy async 栈无缝集成
- 消除一个额外的不成熟依赖

**影响范围**:
- `src/memory/embeddings.py` → 改为 pgvector 操作
- 删除 `data/embeddings.db`
- `src/db/models.py` 新增 `UserMemoryEmbedding` 模型

### 9.4 P1: 爬虫选型 — r.jina.ai vs Scrapling（Gemini + 二次调研）

**r.jina.ai 限流**:
| 层级 | RPM | 并发 |
|------|-----|------|
| Free (无 Key) | 20 | - |
| Free (有 Key) | 100 | **2** |
| Paid | 500 | 50 |

**[Scrapling](https://github.com/D4Vinci/Scrapling) 评估**:
| 特性 | Scrapling | r.jina.ai | Crawl4AI |
|------|-----------|-----------|----------|
| 类型 | 本地 Python 库 | 云 API（返回 markdown） | 本地 Python 库 |
| 反爬绕过 | **强**（TLS 指纹、Cloudflare 绕过、隐身浏览器） | 无 | 基础 |
| JS 渲染 | Playwright | 服务端 | Playwright |
| 并发控制 | 自主控制，无外部限制 | API 限流 | 自主控制 |
| 异步支持 | 完整（AsyncFetcher/AsyncStealthy/AsyncDynamic） | N/A | 完整 |
| 成本 | 免费自托管 | 按 token 计费 | 免费自托管 |
| 大众点评/小红书 | 传输层可绕过，但**字体加密和 API 签名仍需逆向** | 基本被 block | 同 Scrapling |

**决策建议**: 采用 **Scrapling 为主 + jina 为辅** 双源策略
- Scrapling：攻略爬取（马蜂窝、知乎等），反爬能力强，无并发限制
- jina：简单页面提取的 fallback，零配置
- 大众点评/小红书：**放弃爬取**，改用高德 POI 数据 + LLM 补充

**行动项**:
- [ ] 新增 `src/skills/scrapling_reader.py`，封装 Scrapling AsyncFetcher
- [ ] `rate_limiter.py` 为 jina 设置独立并发控制（free 层限 2）
- [ ] 爬取结果缓存: 同目的地 + 关键词缓存 24-72h
- [ ] 爬取内容做 prompt injection 防护（sanitization + "untrusted content" 标记）

### 9.5 P1: 幂等性与安全（Codex gpt-5.3 发现）

**幂等性缺失**:
- 断线重试可能重复消费 LLM/高德 API 配额、重复写入行程
- 需要 `plan_run_id` + 幂等 key + 持久化运行状态（queued/running/cancelled/completed/failed）

**Prompt injection 信任边界**:
- `GuideDigest.raw_content` + `user_memory_context` 直接注入 LLM prompt
- 爬取的攻略文本可能包含恶意指令
- 需要: 显式信任标签、sanitization 管道、"untrusted content" guardrail prompt

**多租户授权**:
- `/trips/*` 和记忆文件系统的 IDOR/path traversal 防护
- 用户 ID 需 canonicalize，deny-by-default

**时间语义**:
- `date: str | None` 和 `time_start: str` 缺乏时区
- 建议改为 ISO8601 + timezone，加 POI 营业时间校验

### 9.5 P2: SSE 连接管理（Claude + Gemini 共同发现）

**行动项**:
- [ ] SSE 添加 heartbeat（每 15s `{ type: "ping" }`）
- [ ] 生成器中定期检查 `request.is_disconnected()`，断开后取消 LangGraph 执行
- [ ] SSE 连接超时 120s 强制终止
- [ ] 使用 `sse-starlette` 替代原生 `StreamingResponse`
- [ ] 支持断线重连: 客户端带 `Last-Event-ID`
- [ ] Nginx 配置 HTTP/2 解除浏览器并发连接限制

### 9.6 P2: 其他发现

**ResearchPack 上下文窗口**（Claude）:
- GuideDigest 的 `raw_content` 不传给 Planner，只传摘要字段
- POI/餐厅按评分排序取 top-N（20 景点 + 15 餐厅）

**Review 阶段防护**（Claude）:
- Reviewer 输出用 Pydantic structured output，不用正则匹配 "PASS"
- State 维护 `review_count: int`，conditional edge 硬性检查

**Hotel Placement**（Claude）:
- 搜索半径渐进扩大: 3km → 5km → 8km
- 度假型城市从 5km 起步

**记忆文件并发**（Claude）:
- 写入用 file lock 或 write-then-rename
- 用户 ID 需防 path traversal

**LangGraph + Qwen 集成**（Gemini）:
- 考虑 LiteLLM 做统一代理层处理各家 LLM 格式差异
- 必须写集成测试覆盖 structured output、tool calling、streaming

## 10. 关键设计决策记录

| # | 决策 | 选项 | 结论 | 理由 |
|---|------|------|------|------|
| 1 | 项目方式 | 重构 vs 重写 | 重写 | 架构模式完全不同 |
| 2 | 编排模式 | Orchestrator+Workers vs Pipeline vs 自主Agent | Orchestrator+Workers | 可控、可并行、可观测 |
| 3 | 编排框架 | LangGraph vs CrewAI vs 纯asyncio vs Agent SDK | LangGraph | 原生并行、checkpoint、LLM无关 |
| 4 | 用户记忆 | 轻量JSON vs Markdown+向量 vs 重度画像 | Markdown+向量 | OpenClaw 风格，平衡实用和复杂度 |
| 5 | 酒店逻辑 | 并行搜索 vs 行程确定后选址 | 行程确定后选址 | 酒店位置必须与路线终点匹配 |
| 6 | 评审模式 | 固定角色 vs 动态persona vs 多角色对抗 | 动态persona | 从用户画像生成，个性化且成本可控 |
| 7 | 进度反馈 | 阶段级 vs 细粒度 vs 对话式 | 结构化进度+口语化状态 | 信息丰富但不像看日志 |
| 8 | 攻略采集 | Bocha搜索摘要 vs r.jina.ai vs Scrapling | **Scrapling 主力 + jina 辅助**（审核后变更） | Scrapling 反爬强、无并发限制、免费自托管 |
| 9 | 向量检索 | SQLite-vec vs pgvector | **pgvector**（审核后变更） | 已有 PG、生产就绪、有 ANN 索引 |
| 10 | 编排框架验证 | OpenClaw 用什么？ | OpenClaw 用自研 TypeScript 框架（Pi Agent Core） | 与 LangGraph 无关，LangGraph 适合我们的 Python 技术栈 |

## 10. 实施阶段建议

### Stage 1: 基础骨架（1-2 周）
- 初始化项目、配置、LLM 层
- 实现 jina_reader + amap_client（含全局 Redis-based 限流器）
- 搭建 LangGraph 主图（空壳 Phase 串联）
- **Send() spike test**: 5 Worker 并行 + reducer 验证 + 部分失败场景
- FastAPI 基础端点 + SSE（使用 sse-starlette）

### Stage 2: Worker 实现（1-2 周）
- 实现 5 个 Worker（攻略/景点/美食/天气/交通）
- Send() fan-out 并行调度
- ResearchPack 汇总

### Stage 3: 规划 + 评审（1 周）
- Planner（基于 ResearchPack 生成行程）
- Hotel Placement
- Reviewer（动态 persona）
- 评审循环

### Stage 4: 记忆系统（1 周）
- Markdown 读写（含 file lock 并发保护）
- pgvector 向量索引（复用 PostgreSQL）
- 记忆召回 + 注入

### Stage 5: 前端（1-2 周）
- 从 v2 迁移 UI 组件
- 新增 ProgressPanel
- 适配新 SSE 协议
- 地图集成

### Stage 6: 集成测试 + 优化
- 端到端测试
- 性能优化（并发、缓存）
- 部署配置

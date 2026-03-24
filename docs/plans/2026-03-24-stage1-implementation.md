# TravelMind v3 — Stage 1 基础骨架 Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 搭建 v3 项目骨架：配置、LLM 层、数据采集工具（Scrapling + jina + 高德）、LangGraph 主图空壳、FastAPI SSE 端点。完成后可以跑通一个空壳流程。

**Architecture:** 从 v2 迁移 LLM 层和高德工具，新增 Scrapling 爬虫和 jina reader，用 LangGraph 构建 6 阶段主图（空壳节点），FastAPI 提供 `/chat/stream` SSE 端点。

**Tech Stack:** Python 3.12+, LangGraph 1.1.x, FastAPI, DashScope, DeepSeek, Scrapling, httpx, pydantic-settings, structlog, sse-starlette, pytest

---

### Task 1: 项目初始化 + pyproject.toml

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `CLAUDE.md`
- Create: `src/__init__.py`

**Step 1: 初始化 git 仓库**

```bash
cd D:\pythonproject\travelmind-v3
git init
```

**Step 2: 创建 pyproject.toml**

```toml
[project]
name = "travelmind-v3"
version = "0.1.0"
description = "Multi-agent travel planning system"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "sse-starlette>=2.0.0",
    "pydantic>=2.0",
    "pydantic-settings>=2.0",
    "structlog>=24.0",
    "httpx>=0.27.0",
    "langgraph>=1.1.0,<2.0.0",
    "langchain-core>=0.3.0",
    "dashscope>=1.20.0",
    "openai>=1.50.0",
    "scrapling>=0.4.0",
    "tenacity>=8.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24.0",
    "pytest-cov>=5.0",
    "ruff>=0.6.0",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]

[tool.ruff]
target-version = "py312"
line-length = 100
```

**Step 3: 创建 .env.example**

```env
# === 必须 ===
DASHSCOPE_API_KEY=your_dashscope_api_key

# === 推荐 ===
AMAP_API_KEY=your_amap_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key

# === 可选 ===
JINA_API_KEY=your_jina_api_key
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/travelmind_v3
REDIS_URL=redis://localhost:6379/0
SECRET_KEY=change-me-in-production
ENVIRONMENT=development
DEBUG=true
```

**Step 4: 创建 .gitignore**

```
__pycache__/
*.pyc
.env
.venv/
venv/
*.egg-info/
dist/
build/
.pytest_cache/
.ruff_cache/
data/memory/users/
node_modules/
```

**Step 5: 创建 CLAUDE.md**

```markdown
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
```

**Step 6: 创建目录结构**

```bash
mkdir -p src/{api,config,graph/phases,graph/workers,skills,llm,memory,db}
mkdir -p tests/{unit,integration}
touch src/__init__.py src/api/__init__.py src/config/__init__.py
touch src/graph/__init__.py src/graph/phases/__init__.py src/graph/workers/__init__.py
touch src/skills/__init__.py src/llm/__init__.py src/memory/__init__.py src/db/__init__.py
touch tests/__init__.py tests/unit/__init__.py tests/integration/__init__.py
```

**Step 7: Commit**

```bash
git add -A
git commit -m "chore: initialize project skeleton with pyproject.toml"
```

---

### Task 2: 配置管理 (settings + constants)

**Files:**
- Create: `src/config/settings.py`（从 v2 迁移并精简）
- Create: `src/config/constants.py`
- Test: `tests/unit/test_config.py`

**Step 1: 写测试**

```python
# tests/unit/test_config.py
from src.config.settings import Settings


def test_settings_defaults():
    """验证默认配置值"""
    s = Settings(dashscope_api_key="test-key")
    assert s.environment == "development"
    assert s.api_port == 8000
    assert s.llm_model == "qwen-max"


def test_settings_llm_configured():
    s = Settings(dashscope_api_key="test-key")
    assert s.llm_configured is True

    s2 = Settings(dashscope_api_key="")
    assert s2.llm_configured is False
```

**Step 2: 运行测试验证失败**

```bash
uv run pytest tests/unit/test_config.py -v
```
Expected: FAIL (module not found)

**Step 3: 实现 settings.py**

```python
# src/config/settings.py
"""TravelMind v3 配置管理"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 基础配置
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # LLM
    dashscope_api_key: str = Field(default="", description="通义千问 API Key")
    llm_model: str = "qwen-max"
    llm_temperature: float = 0.7
    deepseek_api_key: str = Field(default="", description="DeepSeek API Key")
    deepseek_model: str = "deepseek-chat"

    # 外部 API
    amap_api_key: str = Field(default="", description="高德地图 API Key")
    jina_api_key: str = Field(default="", description="Jina Reader API Key")

    # 数据库
    database_url: str = Field(default="", description="PostgreSQL URL")
    redis_url: str = Field(default="", description="Redis URL")

    # 认证
    secret_key: str = Field(default="dev-secret-key-change-me")
    access_token_expire_minutes: int = 60

    # CORS
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: str | list[str]) -> list[str]:
        if isinstance(v, str):
            import json
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                return [origin.strip() for origin in v.split(",")]
        return v

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def llm_configured(self) -> bool:
        return bool(self.dashscope_api_key)

    @property
    def deepseek_enabled(self) -> bool:
        return bool(self.deepseek_api_key)

    @property
    def redis_enabled(self) -> bool:
        return bool(self.redis_url)

    @property
    def database_enabled(self) -> bool:
        return bool(self.database_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
```

**Step 4: 实现 constants.py**

```python
# src/config/constants.py
"""常量配置"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LLMConfig:
    CHAT_TIMEOUT: float = 120.0
    EMBEDDING_TIMEOUT: float = 30.0
    DEFAULT_MAX_TOKENS: int = 4096
    DEFAULT_TEMPERATURE: float = 0.7
    SCORE_TEMPERATURE: float = 0.3


@dataclass(frozen=True)
class AmapConfig:
    BASE_URL: str = "https://restapi.amap.com/v3"
    QPS: int = 3
    MIN_INTERVAL: float = 0.35  # 1/3 + buffer


@dataclass(frozen=True)
class ScraplingConfig:
    MAX_CONCURRENT: int = 5
    TIMEOUT: int = 30


@dataclass(frozen=True)
class JinaConfig:
    BASE_URL: str = "https://r.jina.ai"
    MAX_CONCURRENT: int = 2  # Free tier limit
    TIMEOUT: int = 30


@dataclass(frozen=True)
class PlanningConfig:
    MAX_REFLECTIONS: int = 2
    MAX_ACTIVITIES_PER_DAY: int = 6
    MAX_DISTANCE_URBAN_KM: int = 30


LLM = LLMConfig()
AMAP = AmapConfig()
SCRAPLING = ScraplingConfig()
JINA = JinaConfig()
PLANNING = PlanningConfig()
```

**Step 5: 创建 config __init__**

```python
# src/config/__init__.py
from src.config.settings import settings, get_settings

__all__ = ["settings", "get_settings"]
```

**Step 6: 运行测试验证通过**

```bash
uv run pytest tests/unit/test_config.py -v
```
Expected: PASS

**Step 7: Commit**

```bash
git add src/config/ tests/unit/test_config.py
git commit -m "feat: add configuration management (settings + constants)"
```

---

### Task 3: LLM Provider 层（从 v2 迁移）

**Files:**
- Create: `src/llm/base.py`（从 v2 复制）
- Create: `src/llm/qwen.py`（从 v2 迁移，已有 timeout）
- Create: `src/llm/deepseek.py`（从 v2 迁移，已有 timeout）
- Test: `tests/unit/test_llm_base.py`

**Step 1: 写测试**

```python
# tests/unit/test_llm_base.py
from src.llm.base import Message, LLMResponse, ToolCall, LLMProviderFactory


def test_message_creation():
    msg = Message(role="user", content="hello")
    assert msg.role == "user"
    assert msg.content == "hello"
    assert msg.name is None


def test_llm_response_creation():
    resp = LLMResponse(content="world")
    assert resp.content == "world"
    assert resp.tool_calls is None


def test_tool_call_creation():
    tc = ToolCall(id="1", name="search", arguments={"q": "test"})
    assert tc.name == "search"


def test_factory_list_providers():
    providers = LLMProviderFactory.list_providers()
    assert isinstance(providers, list)
```

**Step 2: 复制 v2 的 base.py（原样）**

从 `D:\pythonproject\travelmind-fullstack-v2\src\llm\base.py` 复制到 `src/llm/base.py`，不做修改。

**Step 3: 迁移 qwen.py**

从 v2 复制 `src/llm/qwen.py`，修改 import 路径：
- `from src.config import settings` → 保持不变
- `from src.config.constants import LLM` → 保持不变
- `from src.llm.base import ...` → 保持不变

**Step 4: 迁移 deepseek.py**

同上。

**Step 5: 创建 llm __init__**

```python
# src/llm/__init__.py
from src.llm.base import LLMProvider, LLMProviderFactory, Message, LLMResponse, ToolCall

__all__ = ["LLMProvider", "LLMProviderFactory", "Message", "LLMResponse", "ToolCall"]
```

**Step 6: 运行测试**

```bash
uv run pytest tests/unit/test_llm_base.py -v
```
Expected: PASS

**Step 7: Commit**

```bash
git add src/llm/ tests/unit/test_llm_base.py
git commit -m "feat: migrate LLM provider layer from v2 (qwen + deepseek)"
```

---

### Task 4: 高德 API 客户端 + 限流器

**Files:**
- Create: `src/skills/rate_limiter.py`（从 v2 迁移 + 扩展为多源限流）
- Create: `src/skills/amap_client.py`（从 v2 迁移 + 重构为 async httpx）
- Test: `tests/unit/test_rate_limiter.py`
- Test: `tests/unit/test_amap_client.py`

**Step 1: 写限流器测试**

```python
# tests/unit/test_rate_limiter.py
import asyncio
import time

import pytest

from src.skills.rate_limiter import RateLimiter


@pytest.mark.asyncio
async def test_rate_limiter_basic():
    limiter = RateLimiter(qps=10)
    start = time.monotonic()
    for _ in range(5):
        await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed < 1.0  # 5 requests at 10 QPS should be fast


@pytest.mark.asyncio
async def test_rate_limiter_throttle():
    limiter = RateLimiter(qps=2)
    start = time.monotonic()
    for _ in range(3):
        await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.5  # 3 requests at 2 QPS needs at least 1s but semaphore allows 2 concurrent
```

**Step 2: 实现限流器**

```python
# src/skills/rate_limiter.py
"""多源限流器 — 支持高德 / Jina / Scrapling 等不同 QPS"""

import asyncio
import time

import structlog

logger = structlog.get_logger()


class RateLimiter:
    """令牌桶限流器"""

    def __init__(self, qps: int = 3, name: str = "default"):
        self._qps = qps
        self._name = name
        self._min_interval = 1.0 / qps
        self._last_request_time = 0.0
        self._semaphore = asyncio.Semaphore(qps)
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._semaphore:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_request_time
                if elapsed < self._min_interval:
                    wait = self._min_interval - elapsed
                    await asyncio.sleep(wait)
                self._last_request_time = time.monotonic()

    async def execute(self, func, *args, **kwargs):
        await self.acquire()
        return await func(*args, **kwargs)


# 全局限流器注册表
_limiters: dict[str, RateLimiter] = {}


def get_limiter(name: str, qps: int = 3) -> RateLimiter:
    if name not in _limiters:
        _limiters[name] = RateLimiter(qps=qps, name=name)
    return _limiters[name]
```

**Step 3: 写高德客户端测试**

```python
# tests/unit/test_amap_client.py
from src.skills.amap_client import AmapClient


def test_amap_client_init():
    client = AmapClient(api_key="test-key")
    assert client._api_key == "test-key"


def test_build_url():
    client = AmapClient(api_key="test-key")
    url = client._build_url("/place/text")
    assert "restapi.amap.com" in url
    assert "/place/text" in url
```

**Step 4: 实现高德客户端**

```python
# src/skills/amap_client.py
"""高德地图 WebService API 客户端"""

from typing import Any

import httpx
import structlog

from src.config.constants import AMAP
from src.skills.rate_limiter import get_limiter

logger = structlog.get_logger()


class AmapClient:
    """高德 API 异步客户端"""

    def __init__(self, api_key: str):
        self._api_key = api_key
        self._limiter = get_limiter("amap", qps=AMAP.QPS)
        self._client = httpx.AsyncClient(timeout=10.0)

    def _build_url(self, path: str) -> str:
        return f"{AMAP.BASE_URL}{path}"

    async def _request(self, path: str, params: dict[str, Any] | None = None) -> dict:
        await self._limiter.acquire()
        params = params or {}
        params["key"] = self._api_key
        params["output"] = "json"
        url = self._build_url(path)
        resp = await self._client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "1":
            logger.warning("Amap API error", info=data.get("info"), path=path)
        return data

    async def search_poi(
        self, keywords: str, city: str, types: str = "", page: int = 1, page_size: int = 20,
    ) -> list[dict]:
        data = await self._request("/place/text", {
            "keywords": keywords, "city": city, "types": types,
            "page": page, "offset": page_size, "extensions": "all",
        })
        return data.get("pois", [])

    async def search_nearby(
        self, location: str, keywords: str = "", radius: int = 3000, types: str = "",
    ) -> list[dict]:
        data = await self._request("/place/around", {
            "location": location, "keywords": keywords,
            "radius": radius, "types": types, "extensions": "all",
        })
        return data.get("pois", [])

    async def route_plan(
        self, origin: str, destination: str, mode: str = "transit",
    ) -> dict:
        path = f"/direction/{mode}"
        if mode == "transit":
            path = "/direction/transit/integrated"
        data = await self._request(path, {
            "origin": origin, "destination": destination, "city": "auto",
        })
        return data.get("route", {})

    async def weather(self, city: str, extensions: str = "all") -> dict:
        data = await self._request("/weather/weatherInfo", {
            "city": city, "extensions": extensions,
        })
        return data

    async def geocode(self, address: str, city: str = "") -> dict:
        data = await self._request("/geocode/geo", {"address": address, "city": city})
        geocodes = data.get("geocodes", [])
        return geocodes[0] if geocodes else {}

    async def close(self):
        await self._client.aclose()
```

**Step 5: 运行测试**

```bash
uv run pytest tests/unit/test_rate_limiter.py tests/unit/test_amap_client.py -v
```
Expected: PASS

**Step 6: Commit**

```bash
git add src/skills/rate_limiter.py src/skills/amap_client.py tests/unit/test_rate_limiter.py tests/unit/test_amap_client.py
git commit -m "feat: add rate limiter and Amap API client"
```

---

### Task 5: Scrapling Reader + Jina Reader

**Files:**
- Create: `src/skills/scrapling_reader.py`
- Create: `src/skills/jina_reader.py`
- Test: `tests/unit/test_jina_reader.py`

**Step 1: 写 jina reader 测试**

```python
# tests/unit/test_jina_reader.py
from src.skills.jina_reader import JinaReader


def test_jina_reader_init():
    reader = JinaReader(api_key="test")
    assert reader._api_key == "test"


def test_jina_build_url():
    reader = JinaReader()
    url = reader._build_reader_url("https://example.com")
    assert url == "https://r.jina.ai/https://example.com"
```

**Step 2: 实现 jina_reader.py**

```python
# src/skills/jina_reader.py
"""r.jina.ai Reader API — 网页内容提取（fallback）"""

import httpx
import structlog

from src.config.constants import JINA
from src.skills.rate_limiter import get_limiter

logger = structlog.get_logger()


class JinaReader:
    def __init__(self, api_key: str = ""):
        self._api_key = api_key
        self._limiter = get_limiter("jina", qps=JINA.MAX_CONCURRENT)
        self._client = httpx.AsyncClient(timeout=JINA.TIMEOUT)

    def _build_reader_url(self, target_url: str) -> str:
        return f"{JINA.BASE_URL}/{target_url}"

    async def read(self, url: str) -> str:
        """提取网页内容为 Markdown"""
        await self._limiter.acquire()
        headers = {"Accept": "text/markdown"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            resp = await self._client.get(
                self._build_reader_url(url), headers=headers,
            )
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as e:
            logger.warning("Jina read failed", url=url, error=str(e))
            return ""

    async def search(self, query: str) -> str:
        """通过 jina 搜索"""
        await self._limiter.acquire()
        headers = {"Accept": "text/markdown"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            resp = await self._client.get(
                f"https://s.jina.ai/{query}", headers=headers,
            )
            resp.raise_for_status()
            return resp.text
        except httpx.HTTPError as e:
            logger.warning("Jina search failed", query=query, error=str(e))
            return ""

    async def close(self):
        await self._client.aclose()
```

**Step 3: 实现 scrapling_reader.py**

```python
# src/skills/scrapling_reader.py
"""Scrapling 网页爬取 — 主力爬虫（反爬能力强）"""

import structlog

from src.config.constants import SCRAPLING
from src.skills.rate_limiter import get_limiter

logger = structlog.get_logger()


class ScraplingReader:
    """基于 Scrapling 的网页内容提取"""

    def __init__(self):
        self._limiter = get_limiter("scrapling", qps=SCRAPLING.MAX_CONCURRENT)

    async def read(self, url: str) -> str:
        """提取网页内容"""
        await self._limiter.acquire()
        try:
            from scrapling import AsyncFetcher

            fetcher = AsyncFetcher()
            response = await fetcher.get(url, timeout=SCRAPLING.TIMEOUT)
            # 提取正文文本
            body = response.css("article, .article, .content, main, #content")
            if body:
                return body[0].text
            return response.css("body")[0].text if response.css("body") else ""
        except Exception as e:
            logger.warning("Scrapling read failed", url=url, error=str(e))
            return ""

    async def read_with_stealth(self, url: str) -> str:
        """使用隐身模式爬取（反爬较强的站点）"""
        await self._limiter.acquire()
        try:
            from scrapling import StealthyFetcher

            fetcher = StealthyFetcher()
            response = await fetcher.async_fetch(url, timeout=SCRAPLING.TIMEOUT)
            body = response.css("article, .article, .content, main, #content")
            if body:
                return body[0].text
            return response.css("body")[0].text if response.css("body") else ""
        except Exception as e:
            logger.warning("Scrapling stealth read failed", url=url, error=str(e))
            return ""
```

**Step 4: 运行测试**

```bash
uv run pytest tests/unit/test_jina_reader.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/skills/scrapling_reader.py src/skills/jina_reader.py tests/unit/test_jina_reader.py
git commit -m "feat: add Scrapling reader and Jina reader"
```

---

### Task 6: Pydantic 数据模型

**Files:**
- Create: `src/graph/state.py`（PlanState + 所有 Pydantic models）
- Test: `tests/unit/test_state.py`

**Step 1: 写测试**

```python
# tests/unit/test_state.py
from src.graph.state import TravelBrief, POIInfo, GuideDigest, Location


def test_travel_brief_minimal():
    brief = TravelBrief(destination="杭州", days=3, nights=2)
    assert brief.destination == "杭州"
    assert brief.travel_style == "休闲"  # default


def test_poi_info():
    poi = POIInfo(
        id="1", name="西湖", category="景点",
        lat=30.24, lng=120.15, address="杭州市西湖区",
        district="西湖区", visit_duration_min=120, tags=["自然"],
    )
    assert poi.name == "西湖"


def test_location():
    loc = Location(lat=30.24, lng=120.15, address="test")
    assert loc.lat == 30.24


def test_guide_digest():
    gd = GuideDigest(
        source_url="https://example.com",
        title="杭州攻略",
        suggested_schedule=["Day 1: 西湖"],
        must_do=["看日落"],
        avoid=["国庆去"],
        food_recommendations=[],
        transport_tips=[],
    )
    assert gd.title == "杭州攻略"
```

**Step 2: 实现 state.py**

```python
# src/graph/state.py
"""LangGraph 状态定义 + Pydantic 数据模型"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, Field


# === Pydantic 数据模型 ===

class TravelBrief(BaseModel):
    destination: str
    days: int
    nights: int
    travel_style: str = "休闲"
    budget_level: str = "moderate"
    budget_per_day: int | None = None
    must_visit: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    dietary: list[str] = Field(default_factory=list)
    accommodation_pref: str = "中端连锁"
    transport_pref: str = "公交优先"
    special_needs: list[str] = Field(default_factory=list)
    start_date: str | None = None
    user_memory_context: str = ""


class GuideDigest(BaseModel):
    source_url: str
    title: str
    suggested_schedule: list[str] = Field(default_factory=list)
    must_do: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    food_recommendations: list[str] = Field(default_factory=list)
    transport_tips: list[str] = Field(default_factory=list)
    estimated_cost: str | None = None


class Location(BaseModel):
    lat: float
    lng: float
    address: str


class POIInfo(BaseModel):
    id: str
    name: str
    category: str
    lat: float
    lng: float
    address: str
    district: str
    rating: float | None = None
    cost: int | None = None
    opening_hours: str | None = None
    visit_duration_min: int = 60
    tags: list[str] = Field(default_factory=list)


class RestaurantInfo(BaseModel):
    id: str
    name: str
    lat: float
    lng: float
    address: str
    cuisine: str = ""
    avg_price: int | None = None
    rating: float | None = None
    signature_dishes: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class RouteInfo(BaseModel):
    origin: str
    destination: str
    distance_km: float
    duration_min: int
    transport_mode: str
    cost: int | None = None
    route_summary: str = ""


class DayWeather(BaseModel):
    date: str
    day_weather: str
    night_weather: str
    day_temp: int
    night_temp: int
    day_wind: str = ""
    tips: str = ""


class WeatherForecast(BaseModel):
    city: str
    forecasts: list[DayWeather] = Field(default_factory=list)


class ResearchPack(BaseModel):
    guides: list[GuideDigest] = Field(default_factory=list)
    pois: list[POIInfo] = Field(default_factory=list)
    restaurants: list[RestaurantInfo] = Field(default_factory=list)
    weather: WeatherForecast | None = None
    research_summary: str = ""


class Activity(BaseModel):
    time_start: str
    time_end: str
    type: str  # sight / food / transport / free
    name: str
    location: Location
    duration_min: int
    cost: int | None = None
    tips: str | None = None
    route_to_next: RouteInfo | None = None


class HotelRecommendation(BaseModel):
    name: str
    location: Location
    price_range: str = ""
    rating: float | None = None
    distance_to_last: str = ""
    tags: list[str] = Field(default_factory=list)


class BudgetEstimate(BaseModel):
    total: int = 0
    accommodation: int = 0
    food: int = 0
    transport: int = 0
    tickets: int = 0


class DayPlan(BaseModel):
    day_number: int
    date: str | None = None
    theme: str = ""
    activities: list[Activity] = Field(default_factory=list)
    hotel: HotelRecommendation | None = None


class Itinerary(BaseModel):
    destination: str
    days: list[DayPlan] = Field(default_factory=list)
    total_budget_estimate: BudgetEstimate = Field(default_factory=BudgetEstimate)


class WorkerError(BaseModel):
    worker: str
    error: str
    recoverable: bool = True


# === LangGraph State ===

class PlanState(TypedDict):
    # 输入
    user_message: str
    session_id: str
    user_id: str

    # Phase 1 输出
    travel_brief: TravelBrief | None

    # Phase 2 输出（使用 operator.add reducer 合并 fan-out 结果）
    guides: Annotated[list[GuideDigest], operator.add]
    pois: Annotated[list[POIInfo], operator.add]
    restaurants: Annotated[list[RestaurantInfo], operator.add]
    weather: WeatherForecast | None
    worker_errors: Annotated[list[WorkerError], operator.add]

    # Phase 3 输出
    itinerary: Itinerary | None

    # Phase 5 输出
    review_count: int
    review_passed: bool
    review_feedback: str

    # 控制流
    current_phase: str
    next_action: str

    # SSE 进度
    progress_messages: Annotated[list[dict[str, Any]], operator.add]
```

**Step 3: 运行测试**

```bash
uv run pytest tests/unit/test_state.py -v
```
Expected: PASS

**Step 4: Commit**

```bash
git add src/graph/state.py tests/unit/test_state.py
git commit -m "feat: add Pydantic data models and LangGraph PlanState"
```

---

### Task 7: LangGraph 主图（空壳 Phase 串联）

**Files:**
- Create: `src/graph/orchestrator.py`
- Create: `src/graph/phases/understand.py`
- Create: `src/graph/phases/research.py`
- Create: `src/graph/phases/plan.py`
- Create: `src/graph/phases/hotel.py`
- Create: `src/graph/phases/review.py`
- Create: `src/graph/phases/output.py`
- Test: `tests/unit/test_orchestrator.py`

**Step 1: 写测试**

```python
# tests/unit/test_orchestrator.py
import pytest

from src.graph.orchestrator import build_graph


def test_build_graph():
    """验证图可以正常构建"""
    graph = build_graph()
    assert graph is not None


@pytest.mark.asyncio
async def test_graph_smoke():
    """烟雾测试：空壳流程可以跑通"""
    graph = build_graph()
    result = await graph.ainvoke({
        "user_message": "帮我规划杭州3天游",
        "session_id": "test-session",
        "user_id": "test-user",
        "guides": [],
        "pois": [],
        "restaurants": [],
        "worker_errors": [],
        "progress_messages": [],
        "weather": None,
        "travel_brief": None,
        "itinerary": None,
        "review_count": 0,
        "review_passed": False,
        "review_feedback": "",
        "current_phase": "understand",
        "next_action": "continue",
    })
    assert result["current_phase"] == "output"
```

**Step 2: 实现空壳 Phase 节点**

每个 Phase 只更新 current_phase，不做实际逻辑：

```python
# src/graph/phases/understand.py
"""Phase 1: 意图理解"""

import structlog
from src.graph.state import PlanState

logger = structlog.get_logger()


async def understand_node(state: PlanState) -> dict:
    logger.info("Phase 1: Understand", message=state["user_message"][:50])
    return {
        "current_phase": "research",
        "progress_messages": [{"type": "phase", "phase": "understand", "message": "正在理解您的需求..."}],
    }
```

```python
# src/graph/phases/research.py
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
```

```python
# src/graph/phases/plan.py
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
```

```python
# src/graph/phases/hotel.py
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
```

```python
# src/graph/phases/review.py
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
```

```python
# src/graph/phases/output.py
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
```

**Step 3: 实现 orchestrator.py**

```python
# src/graph/orchestrator.py
"""LangGraph 主图 — 6 Phase 串联"""

import structlog
from langgraph.graph import StateGraph, START, END

from src.graph.state import PlanState
from src.graph.phases.understand import understand_node
from src.graph.phases.research import research_node
from src.graph.phases.plan import plan_node
from src.graph.phases.hotel import hotel_node
from src.graph.phases.review import review_node
from src.graph.phases.output import output_node

logger = structlog.get_logger()


def _route_after_review(state: PlanState) -> str:
    """评审后路由：通过 → output，不通过且未超限 → plan"""
    if state.get("review_passed", False):
        return "output"
    if state.get("review_count", 0) >= 2:
        logger.warning("Review max iterations reached, forcing output")
        return "output"
    return "plan"


def build_graph() -> StateGraph:
    builder = StateGraph(PlanState)

    # 添加节点
    builder.add_node("understand", understand_node)
    builder.add_node("research", research_node)
    builder.add_node("plan", plan_node)
    builder.add_node("hotel", hotel_node)
    builder.add_node("review", review_node)
    builder.add_node("output", output_node)

    # 串联边
    builder.add_edge(START, "understand")
    builder.add_edge("understand", "research")
    builder.add_edge("research", "plan")
    builder.add_edge("plan", "hotel")
    builder.add_edge("hotel", "review")

    # 评审条件路由
    builder.add_conditional_edges("review", _route_after_review, {"output": "output", "plan": "plan"})

    builder.add_edge("output", END)

    return builder.compile()
```

**Step 4: 运行测试**

```bash
uv run pytest tests/unit/test_orchestrator.py -v
```
Expected: PASS

**Step 5: Commit**

```bash
git add src/graph/ tests/unit/test_orchestrator.py
git commit -m "feat: add LangGraph orchestrator with 6-phase skeleton"
```

---

### Task 8: FastAPI 入口 + SSE 端点

**Files:**
- Create: `src/main.py`
- Create: `src/api/router.py`
- Create: `src/api/chat.py`
- Test: `tests/unit/test_api.py`

**Step 1: 写测试**

```python
# tests/unit/test_api.py
import pytest
from httpx import AsyncClient, ASGITransport

from src.main import app


@pytest.mark.asyncio
async def test_health():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
```

**Step 2: 实现 main.py**

```python
# src/main.py
"""TravelMind v3 — FastAPI 入口"""

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.api.router import api_router

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("TravelMind v3 starting", env=settings.environment)
    yield
    logger.info("TravelMind v3 shutting down")


app = FastAPI(
    title="TravelMind v3",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0"}
```

**Step 3: 实现 router.py**

```python
# src/api/router.py
"""API 路由注册"""

from fastapi import APIRouter

from src.api.chat import router as chat_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(chat_router, prefix="/chat", tags=["chat"])
```

**Step 4: 实现 chat.py（SSE 端点）**

```python
# src/api/chat.py
"""Chat SSE 端点"""

import json
from typing import AsyncGenerator

import structlog
from fastapi import APIRouter, Request
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from src.graph.orchestrator import build_graph

logger = structlog.get_logger()
router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


@router.post("/stream")
async def chat_stream(request: Request, body: ChatRequest):
    """流式聊天端点 — SSE 推送进度和结果"""

    async def event_generator() -> AsyncGenerator[dict, None]:
        graph = build_graph()

        # 初始化 state
        initial_state = {
            "user_message": body.message,
            "session_id": body.session_id or "anonymous",
            "user_id": "anonymous",
            "guides": [],
            "pois": [],
            "restaurants": [],
            "worker_errors": [],
            "progress_messages": [],
            "weather": None,
            "travel_brief": None,
            "itinerary": None,
            "review_count": 0,
            "review_passed": False,
            "review_feedback": "",
            "current_phase": "understand",
            "next_action": "continue",
        }

        yield {"event": "start", "data": json.dumps({"session_id": body.session_id})}

        # 流式执行图
        async for event in graph.astream(initial_state, stream_mode="updates"):
            for node_name, updates in event.items():
                # 推送进度消息
                for msg in updates.get("progress_messages", []):
                    yield {"event": "progress", "data": json.dumps(msg, ensure_ascii=False)}

                # 如果到了 output 阶段，推送最终结果
                if node_name == "output":
                    yield {
                        "event": "done",
                        "data": json.dumps({
                            "phase": "output",
                            "message": "行程规划完成",
                        }, ensure_ascii=False),
                    }

                # 检查客户端断开
                if await request.is_disconnected():
                    logger.info("Client disconnected")
                    return

    return EventSourceResponse(event_generator())
```

**Step 5: 运行测试**

```bash
uv run pytest tests/unit/test_api.py -v
```
Expected: PASS

**Step 6: 手动验证 SSE**

```bash
uv run uvicorn src.main:app --reload --port 8000
# 另一个终端：
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "帮我规划杭州3天游"}'
```
Expected: SSE 事件流输出

**Step 7: Commit**

```bash
git add src/main.py src/api/ tests/unit/test_api.py
git commit -m "feat: add FastAPI entry point with SSE chat endpoint"
```

---

### Task 9: 创建 GitHub 仓库 + 推送

**Step 1: 创建远程仓库**

```bash
cd D:\pythonproject\travelmind-v3
gh repo create travelmind-v3 --public --source=. --description "Multi-agent travel planning system with LangGraph"
```

**Step 2: 推送代码**

```bash
git push -u origin main
```

---

### Task 10: 安装依赖 + 全部测试通过

**Step 1: 安装依赖**

```bash
cd D:\pythonproject\travelmind-v3
uv venv
uv pip install -e ".[dev]"
```

**Step 2: 运行全部测试**

```bash
uv run pytest tests/ -v --tb=short
```
Expected: 全部 PASS

**Step 3: Lint**

```bash
uv run ruff check src/
```
Expected: 无错误

---

## 完成标准

Stage 1 完成后应有：
- [x] 项目骨架（pyproject.toml, .env.example, CLAUDE.md）
- [x] 配置管理（settings + constants）
- [x] LLM Provider 层（base + qwen + deepseek）
- [x] 限流器 + 高德 API 客户端
- [x] Scrapling Reader + Jina Reader
- [x] Pydantic 数据模型 + PlanState（含 reducer）
- [x] LangGraph 6 阶段空壳主图（可跑通）
- [x] FastAPI + SSE 端点（可流式返回进度）
- [x] GitHub 仓库已创建
- [x] 全部测试通过

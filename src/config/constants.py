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

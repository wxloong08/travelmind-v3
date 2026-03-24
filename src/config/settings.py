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

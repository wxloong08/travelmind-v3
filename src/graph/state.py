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

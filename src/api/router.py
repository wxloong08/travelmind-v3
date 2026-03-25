"""API 路由注册"""

from fastapi import APIRouter

from src.api.chat import router as chat_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(chat_router, prefix="/chat", tags=["chat"])

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat_router
from app.config import settings
from app.core.error import register_error_handlers
from app.core.redis_client import redis_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 기동 시 Redis 연결을 확인하고, 실패하면 앱을 올리지 않는다.
    await redis_client.ping()
    yield
    await redis_client.aclose()


app = FastAPI(
    title="Magron Chatbot API",
    description="마그론 회사 챗봇 백엔드",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_error_handlers(app)


@app.get("/health")
async def health() -> dict[str, str]:
    # Railway 헬스체크용. Redis 연결은 lifespan 에서 이미 검증하므로 여기선 확인하지 않는다.
    return {"status": "ok"}


app.include_router(chat_router, prefix="/api")

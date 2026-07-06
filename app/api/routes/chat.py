# 엔드포인트
from fastapi import APIRouter

from app.core.pipeline import chat_pipeline
from app.models.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    return await chat_pipeline.run(request)

# 엔드포인트
from fastapi import APIRouter, Depends

from app.core.pipeline import chat_pipeline
from app.core.rate_limit import rate_limit_guard
from app.models.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(rate_limit_guard)],
)
async def chat(request: ChatRequest) -> ChatResponse:
    return await chat_pipeline.run(request)

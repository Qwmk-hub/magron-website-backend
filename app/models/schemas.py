# ChatRequest, ChatResponse 등 Pydatic 스키마

from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="사용자 메시지")
    session_id: str | None = Field(default=None, description="대화 세션 ID (선택)")

class RetrievedChunk(BaseModel):
    source: str
    content: str
    score: float

class ToolInfo(BaseModel):
    name: str
    description: str
    used: bool = False

class ChatResponse(BaseModel):
    reply: str
    intent: str
    confidence: float
    is_company_info: bool
    route: str
    tools: list[ToolInfo]
    sources: list[RetrievedChunk]
    session_id: str | None = None
# 전체 파이프라인 (의도 -> 도구 -> RAG -> 응답)
from app.models.schemas import ChatRequest, ChatResponse
from app.services.generator import ResponseGenerator
from app.services.intent import IntentService
from app.services.rag import RAGService
from app.services.tools import ToolService


class ChatPipeline:
    def __init__(self) -> None:
        self.intent_service = IntentService()
        self.tool_service = ToolService()
        self.rag_service = RAGService()
        self.generator = ResponseGenerator()

    async def run(self, request: ChatRequest) -> ChatResponse:
        intent_result = self.intent_service.detect(request.message)
        tools = self.tool_service.select(intent_result.intent)
        rag_categories = self.tool_service.get_rag_sources(tools)
        sources = self.rag_service.retrieve(
            query=request.message,
            categories=rag_categories,
        )
        reply = await self.generator.generate(
            message=request.message,
            intent=intent_result.intent,
            tools=tools,
            sources=sources,
        )

        return ChatResponse(
            reply=reply,
            intent=intent_result.intent,
            confidence=intent_result.confidence,
            tools=tools,
            sources=sources,
            session_id=request.session_id,
        )


chat_pipeline = ChatPipeline()

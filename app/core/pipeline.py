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
        # 1) 의도 파악 → 인사가 아닌 지식형 질문이면 RAG 수행
        intent_result = self.intent_service.detect(request.message)
        use_rag = intent_result.use_rag

        # 2) FAISS 벡터스토어에서 관련 문서 chunk 검색
        route = "document_rag" if use_rag else "greeting"
        tools = self.tool_service.select(intent_result.intent) if use_rag else []
        sources = self.rag_service.retrieve(query=request.message) if use_rag else []

        # 3) 검색된 컨텍스트를 바탕으로 LLM이 요약·설명 응답 생성
        reply = await self.generator.generate(
            message=request.message,
            intent=intent_result.intent,
            use_rag=use_rag,
            tools=tools,
            sources=sources,
        )

        return ChatResponse(
            reply=reply,
            intent=intent_result.intent,
            confidence=intent_result.confidence,
            is_company_info=intent_result.is_company_info,
            route=route,
            tools=tools,
            sources=sources,
            session_id=request.session_id,
        )


chat_pipeline = ChatPipeline()

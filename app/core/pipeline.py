# 전체 파이프라인 (의도 -> 관련 문서 선택 -> LLM 요약 응답)
from app.models.schemas import ChatRequest, ChatResponse, RetrievedChunk
from app.services.documents import DocumentService
from app.services.generator import ResponseGenerator
from app.services.intent import IntentService
from app.services.tools import ToolService

# 응답의 sources에 문서 전문을 그대로 담으면 페이로드가 커지므로 미리보기 길이로 자른다.
SOURCE_PREVIEW_CHARS = 500


class ChatPipeline:
    def __init__(self) -> None:
        self.intent_service = IntentService()
        self.tool_service = ToolService()
        self.document_service = DocumentService()
        self.generator = ResponseGenerator()

    async def run(self, request: ChatRequest) -> ChatResponse:
        # 1) 의도 파악 → 인사가 아닌 지식형 질문이면 문서 선택 수행
        intent_result = self.intent_service.detect(request.message)
        use_docs = intent_result.use_documents

        # 2) 질문과 관련된 문서(전문)를 키워드 기반으로 선택
        route = "document_summary" if use_docs else "greeting"
        tools = self.tool_service.select(intent_result.intent) if use_docs else []
        documents = (
            self.document_service.select(query=request.message) if use_docs else []
        )

        # 3) 선택된 문서를 근거로 LLM이 요약·설명 응답 생성
        reply = await self.generator.generate(
            message=request.message,
            intent=intent_result.intent,
            use_docs=use_docs,
            tools=tools,
            documents=documents,
        )

        return ChatResponse(
            reply=reply,
            intent=intent_result.intent,
            confidence=intent_result.confidence,
            is_company_info=intent_result.is_company_info,
            route=route,
            tools=tools,
            sources=[self._to_preview(doc) for doc in documents],
            session_id=request.session_id,
        )

    @staticmethod
    def _to_preview(document: RetrievedChunk) -> RetrievedChunk:
        content = document.content
        if len(content) > SOURCE_PREVIEW_CHARS:
            content = content[:SOURCE_PREVIEW_CHARS].rstrip() + "..."
        return RetrievedChunk(
            source=document.source,
            content=content,
            score=document.score,
        )


chat_pipeline = ChatPipeline()

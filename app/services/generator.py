# LLM 응답 생성

import httpx

from app.config import settings
from app.models.schemas import RetrievedChunk, ToolInfo


SYSTEM_PROMPT = """당신은 마그론(Magron) 웹사이트의 AI 어시스턴트입니다.

1. 제공된 회사·제품 문서 컨텍스트를 토대로 답변합니다.
2. 컨텍스트의 핵심 내용을 **요약해서**, 전문 용어는 쉽게 풀어 이해하기 쉽게 설명합니다.
3. 답변은 한국어로, 친절하고 간결하게 작성합니다. 불필요하게 길게 늘어놓지 마세요.
4. 컨텍스트에 근거가 없는 내용은 지어내지 말고, 모른다고 밝힌 뒤 magron@magron.co.kr 문의를 안내합니다.
5. 두 가지 섹션으로 나눠서 답변한다. 첫번째는 제공된 문서를 토대로 만들어줘. 두번째는 검색을 통해서 답변해주되 섹션을 구분해서 답변해줘."""

class ResponseGenerator:
    async def generate(
        self,
        message: str,
        intent: str,
        use_docs: bool,
        tools: list[ToolInfo],
        documents: list[RetrievedChunk],
    ) -> str:
        # 인사 등 문서 요약이 필요 없는 질문은 간단히 응대
        if not use_docs:
            return (
                "안녕하세요! 마그론 AI 어시스턴트입니다. "
                "회사 소개나 제품(페로플루이드, 자석, 피드스루 등) 관련 질문을 도와드릴 수 있어요."
            )

        if settings.openai_api_key:
            return await self._generate_with_llm(message, intent, tools, documents)
        return self._generate_template(message, intent, documents)

    async def _generate_with_llm(
        self,
        message: str,
        intent: str,
        tools: list[ToolInfo],
        documents: list[RetrievedChunk],
    ) -> str:
        context = "\n\n---\n\n".join(
            f"[{d.source}]\n{d.content}" for d in documents
        ) or "관련 문서를 찾지 못했습니다."

        tool_names = ", ".join(t.name for t in tools if t.used)
        user_content = (
            f"의도: {intent}\n"
            f"활용 도구: {tool_names}\n\n"
            f"아래는 사용자 질문과 관련된 회사·제품 문서 전문입니다. "
            f"이 문서들에서 질문과 관련된 내용을 찾아 핵심만 요약하고, "
            f"사용자가 이해하기 쉽게 설명해 주세요. 문서에 없는 내용은 지어내지 마세요.\n\n"
            f"문서:\n{context}\n\n"
            f"사용자 질문: {message}"
        )

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": settings.openai_model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    "temperature": 0.3,
                },
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]

    def _generate_template(
        self,
        message: str,
        intent: str,
        documents: list[RetrievedChunk],
    ) -> str:
        if intent == "greeting":
            return (
                "안녕하세요! 마그론 AI 어시스턴트입니다. "
                "회사 소개, 제품 문의, 지원 관련 질문을 도와드릴 수 있어요."
            )

        if not documents:
            return (
                "질문과 관련된 내부 문서를 찾지 못했습니다. "
                "좀 더 구체적으로 질문해 주시거나 magron@magron.co.kr 로 문의해 주세요."
            )

        top = documents[0]
        # API 키가 없는 폴백 모드에서는 문서 전문 대신 앞부분 미리보기만 노출한다.
        preview = top.content[:800].rstrip()
        if len(top.content) > 800:
            preview += "..."
        extra = ""
        if len(documents) > 1:
            extra = f"\n\n추가로 {len(documents) - 1}개의 관련 문서도 참고했습니다."

        return (
            f"[{top.source} 기반 답변]\n\n"
            f"{preview}{extra}\n\n"
            f"---\n"
            f"※ OPENAI_API_KEY를 설정하면 LLM 기반 자연어 응답으로 전환됩니다."
        )

# LLM 응답 생성

import httpx

from app.config import settings
from app.models.schemas import RetrievedChunk, ToolInfo


SYSTEM_PROMPT = """당신은 마그론(Magron) 웹사이트의 AI 어시스턴트입니다.
제공된 회사 문서 컨텍스트를 우선적으로 활용해 정확하고 친절하게 답변하세요.
컨텍스트에 없는 내용은 추측하지 말고, 문의 채널 안내를 제안하세요."""


class ResponseGenerator:
    async def generate(
        self,
        message: str,
        intent: str,
        tools: list[ToolInfo],
        sources: list[RetrievedChunk],
    ) -> str:
        if settings.openai_api_key:
            return await self._generate_with_llm(message, intent, tools, sources)
        return self._generate_template(message, intent, sources)

    async def _generate_with_llm(
        self,
        message: str,
        intent: str,
        tools: list[ToolInfo],
        sources: list[RetrievedChunk],
    ) -> str:
        context = "\n\n---\n\n".join(
            f"[{s.source}]\n{s.content}" for s in sources
        ) or "관련 문서를 찾지 못했습니다."

        tool_names = ", ".join(t.name for t in tools if t.used)
        user_content = (
            f"의도: {intent}\n"
            f"활용 도구: {tool_names}\n\n"
            f"컨텍스트:\n{context}\n\n"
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
        sources: list[RetrievedChunk],
    ) -> str:
        if intent == "greeting":
            return (
                "안녕하세요! 마그론 AI 어시스턴트입니다. "
                "회사 소개, 제품 문의, 지원 관련 질문을 도와드릴 수 있어요."
            )

        if not sources:
            return (
                "질문과 관련된 내부 문서를 찾지 못했습니다. "
                "좀 더 구체적으로 질문해 주시거나 support@magron.io 로 문의해 주세요."
            )

        top = sources[0]
        extra = ""
        if len(sources) > 1:
            extra = f"\n\n추가로 {len(sources) - 1}개의 관련 문서도 참고했습니다."

        return (
            f"[{top.source} 기반 답변]\n\n"
            f"{top.content}{extra}\n\n"
            f"---\n"
            f"※ OPENAI_API_KEY를 설정하면 LLM 기반 자연어 응답으로 전환됩니다."
        )

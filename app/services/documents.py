"""회사·제품 문서 제공 서비스.

벡터 DB/RAG 없이 로컬 마크다운 문서를 통째로 메모리에 로드해 LLM 컨텍스트로 제공한다.
문서 코퍼스가 작아(전체가 LLM 컨텍스트에 들어감) 관련도 판단은 LLM에게 맡기고,
여기서는 전체 문서를 관련도 순으로 정렬해서 넘긴다. 코퍼스가 컨텍스트 한도를 넘길 만큼
커지면 max_context_docs 상한에 걸려 키워드 상위 문서만 선택한다.
"""

from __future__ import annotations

import re

from app.config import settings
from app.data.loader import LoadedDocument, load_local_markdown_documents
from app.models.schemas import RetrievedChunk


class DocumentService:
    def __init__(self) -> None:
        # 서버 시작 시 문서를 한 번만 로드해 메모리에 보관한다.
        self._documents: list[LoadedDocument] = load_local_markdown_documents()

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[\w가-힣]+", text.lower()))

    def _score(self, query_tokens: set[str], document: LoadedDocument) -> float:
        """질문 토큰 중 문서(제목+본문)에 등장하는 비율. 정렬·표시용 관련도 힌트."""
        if not query_tokens:
            return 0.0
        haystack = f"{document.title}\n{document.content}".lower()
        hits = sum(1 for token in query_tokens if token in haystack)
        return hits / len(query_tokens)

    def select(self, query: str, max_docs: int | None = None) -> list[RetrievedChunk]:
        """LLM에 넘길 문서 전문을 관련도 순으로 반환.

        전체 문서 수가 상한 이하이면 모두 넘겨 LLM이 스스로 관련 내용을 찾아 요약하게 한다
        (한국어 키워드 매칭만으로 관련 문서를 걸러내면 놓치는 경우가 많기 때문).
        상한을 넘길 때만 키워드 상위 문서를 선택한다.
        """
        if not self._documents:
            return []

        max_docs = max_docs or settings.max_context_docs
        query_tokens = self._tokenize(query)

        scored = [
            (self._score(query_tokens, document), document)
            for document in self._documents
        ]
        # 관련도 내림차순(동점은 원래 순서 유지)으로 정렬해 상한만큼 사용한다.
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = scored[:max_docs]

        return [
            RetrievedChunk(
                source=document.source,
                content=document.content,
                score=round(score, 3),
            )
            for score, document in selected
        ]


document_service = DocumentService()

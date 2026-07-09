"""회사 문서 RAG 검색 서비스."""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.config import settings
from app.models.schemas import RetrievedChunk

try:
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings
except ImportError:  # pragma: no cover - optional runtime dependency guard
    FAISS = None
    OpenAIEmbeddings = None


class RAGService:
    def __init__(self, vectorstore_dir: Path | None = None) -> None:
        self.vectorstore_dir = (
            vectorstore_dir
            or Path(__file__).resolve().parents[1] / "data" / "vectorstore" / "faiss"
        )
        self.metadata_path = self.vectorstore_dir / "metadata.json"
        self._metadata_records = self._load_metadata()
        self._table_by_id = self._build_table_index()
        self._vectorstore = None

    def _load_metadata(self) -> list[dict]:
        if not self.metadata_path.exists():
            return []

        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _build_table_index(self) -> dict[str, list[str]]:
        """table_id → 전체 표 chunk 텍스트. 행이 검색되면 부모 표를 복원하는 데 사용."""
        index: dict[str, list[str]] = {}
        for record in self._metadata_records:
            if record.get("type") == "table" and record.get("table_id"):
                index.setdefault(record["table_id"], []).append(record["text"])
        return index

    def _load_vectorstore(self):
        if self._vectorstore is not None:
            return self._vectorstore

        if FAISS is None or OpenAIEmbeddings is None or not settings.openai_api_key:
            return None

        index_file = self.vectorstore_dir / "index.faiss"
        store_file = self.vectorstore_dir / "index.pkl"
        if not index_file.exists() or not store_file.exists():
            return None

        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=settings.openai_api_key,
        )
        self._vectorstore = FAISS.load_local(
            str(self.vectorstore_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return self._vectorstore

    def _fallback_score(self, query: str, content: str) -> float:
        query_tokens = set(re.findall(r"[\w가-힣]+", query.lower()))
        content_lower = content.lower()
        if not query_tokens:
            return 0.0
        hits = sum(1 for token in query_tokens if token in content_lower)
        return hits / len(query_tokens)

    def _retrieve_from_fallback(self, query: str, top_k: int) -> list[RetrievedChunk]:
        scored = [
            (self._fallback_score(query, record["text"]), record)
            for record in self._metadata_records
        ]
        scored.sort(key=lambda item: item[0], reverse=True)

        results: list[RetrievedChunk] = []
        for score, record in scored[:top_k]:
            if score <= 0:
                continue
            results.append(
                RetrievedChunk(
                    source=record["source"],
                    content=record["text"],
                    score=round(score, 3),
                )
            )
        return results

    def _keyword_scored(self, query: str, top_k: int) -> list[dict]:
        """전체 chunk에 대한 키워드 매칭 상위 top_k. 정확한 모델명·숫자 조회를 보완."""
        scored = [
            (self._fallback_score(query, record["text"]), record)
            for record in self._metadata_records
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {**record, "_score": round(score, 3)}
            for score, record in scored[:top_k]
            if score > 0
        ]

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or settings.rag_top_k
        vectorstore = self._load_vectorstore()

        if vectorstore is None:
            return self._retrieve_from_fallback(query, top_k)

        # 후보를 (source, content, score, type, table_id)로 통일해 벡터+키워드를 병합
        candidates: list[dict] = []
        seen_content: set[str] = set()

        def push(source: str, content: str, score: float, ctype: str | None, table_id: str | None) -> None:
            key = content.strip()
            if not key or key in seen_content:
                return
            seen_content.add(key)
            candidates.append(
                {
                    "source": source,
                    "content": content,
                    "score": score,
                    "type": ctype,
                    "table_id": table_id,
                }
            )

        # 1) 벡터 검색 (의미 기반)
        for document, distance in vectorstore.similarity_search_with_score(query, k=top_k):
            meta = document.metadata
            push(
                meta.get("source", "unknown"),
                document.page_content,
                round(1 / (1 + float(distance)), 3),
                meta.get("type"),
                meta.get("table_id"),
            )

        # 2) 키워드 검색 (정확한 모델명·숫자 매칭 보완)
        for record in self._keyword_scored(query, top_k):
            push(
                record["source"],
                record["text"],
                record["_score"],
                record.get("type"),
                record.get("table_id"),
            )

        # 3) 표의 일부 행만 잡혔다면 원본 표 전체를 함께 제공 (범위·개요 질문 대응)
        seen_tables = {
            c["table_id"] for c in candidates if c["type"] == "table" and c["table_id"]
        }
        for candidate in list(candidates):
            table_id = candidate["table_id"]
            if candidate["type"] == "table_row" and table_id and table_id not in seen_tables:
                seen_tables.add(table_id)
                for table_text in self._table_by_id.get(table_id, []):
                    push(candidate["source"], table_text, candidate["score"], "table", table_id)

        return [
            RetrievedChunk(
                source=candidate["source"],
                content=candidate["content"],
                score=candidate["score"],
            )
            for candidate in candidates
        ]

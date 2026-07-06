# 회사ㅓ 문서 RAG 검색

import re
from pathlib import Path

from app.config import settings
from app.models.schemas import RetrievedChunk


class RAGService:
    def __init__(self, data_dir: Path | None = None):
        self.data_dir = data_dir or settings.company_data_dir
        self._chunks: list[dict] = []
        self._load_documents()

    def _load_documents(self) -> None:
        if not self.data_dir.exists():
            return

        for path in sorted(self.data_dir.glob("*.md")):
            category = path.stem
            text = path.read_text(encoding="utf-8")
            for i, chunk in enumerate(self._split_chunks(text)):
                self._chunks.append(
                    {
                        "source": f"{category}.md",
                        "category": category,
                        "content": chunk.strip(),
                        "chunk_id": i,
                    }
                )

    def _split_chunks(self, text: str, max_chars: int = 400) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        chunks: list[str] = []
        current = ""

        for para in paragraphs:
            if len(current) + len(para) + 2 <= max_chars:
                current = f"{current}\n\n{para}".strip() if current else para
            else:
                if current:
                    chunks.append(current)
                current = para

        if current:
            chunks.append(current)
        return chunks

    def _score(self, query: str, content: str) -> float:
        query_tokens = set(re.findall(r"[\w가-힣]+", query.lower()))
        content_lower = content.lower()
        if not query_tokens:
            return 0.0
        hits = sum(1 for token in query_tokens if token in content_lower)
        return hits / len(query_tokens)

    def retrieve(
        self,
        query: str,
        categories: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        top_k = top_k or settings.rag_top_k
        candidates = self._chunks

        if categories:
            candidates = [c for c in candidates if c["category"] in categories]

        scored = [
            (self._score(query, chunk["content"]), chunk)
            for chunk in candidates
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[RetrievedChunk] = []
        for score, chunk in scored[:top_k]:
            if score <= 0:
                continue
            results.append(
                RetrievedChunk(
                    source=chunk["source"],
                    content=chunk["content"],
                    score=round(score, 3),
                )
            )
        return results

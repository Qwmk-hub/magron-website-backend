"""문서 로딩 — app/data/documents 내 MD 파일."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"


@dataclass
class LoadedDocument:
    source: str
    title: str
    category: str
    content: str = ""
    metadata: dict = field(default_factory=dict)


def load_local_markdown_documents() -> list[LoadedDocument]:
    if not DOCUMENTS_DIR.exists():
        return []

    documents: list[LoadedDocument] = []
    for md_path in sorted(DOCUMENTS_DIR.glob("*.md")):
        documents.append(
            LoadedDocument(
                source=f"local:{md_path.name}",
                title=md_path.stem,
                category=md_path.stem,
                content=md_path.read_text(encoding="utf-8"),
                metadata={
                    "file_path": str(md_path),
                    "file_name": md_path.name,
                },
            )
        )

    return documents

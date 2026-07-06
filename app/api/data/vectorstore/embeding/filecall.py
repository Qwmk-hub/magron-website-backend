"""문서 파일 로딩 — Supabase books(PDF) + 로컬 마크다운."""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
import httpx
from dotenv import load_dotenv

DATA_DIR = Path(__file__).resolve().parent.parent.parent
DOCUMENTS_DIR = DATA_DIR / "documents"
COMPANY_MD = DOCUMENTS_DIR / "company.md"


@dataclass
class LoadedDocument:
    source: str
    title: str
    category: str
    content: str = ""
    pdf_bytes: bytes | None = None
    metadata: dict = field(default_factory=dict)


def load_local_markdown_documents() -> list[LoadedDocument]:
    '''로컬 마크다운 파일 로딩'''
    if not COMPANY_MD.exists():
        return []

    return [
        LoadedDocument(
            source="local:company.md",
            title="company",
            category="company",
            content=COMPANY_MD.read_text(encoding="utf-8"),
            metadata={"file_path": str(COMPANY_MD)},
        )
    ]


def _get_supabase_credentials() -> tuple[str, str]:
    '''Supabase 자격 증명 가져오기'''
    project_root = Path(__file__).resolve().parents[5]
    load_dotenv(project_root / ".env")

    url = os.getenv("SUPABASE_URL") or os.getenv("VITE_SUPABASE_URL") or ""
    key = os.getenv("SUPABASE_ANON_KEY") or os.getenv("VITE_SUPABASE_ANON_KEY") or ""
    return url.rstrip("/"), key

def fetch_books_from_supabase() -> list[dict]:
    '''Supabase에서 책 데이터 가져오기'''
    supabase_url, supabase_key = _get_supabase_credentials()

    if not supabase_url or not supabase_key:
        raise ValueError(
            "SUPABASE_URL, SUPABASE_ANON_KEY (또는 VITE_ 접두사) 환경변수가 필요합니다."
        )

    headers = {
        "apikey": supabase_key,
        "Authorization": f"Bearer {supabase_key}",
    }

    with httpx.Client(timeout=30.0) as client:
        response = client.get(
            f"{supabase_url}/rest/v1/books",
            headers=headers,
            params={"is_active": "eq.true", "order": "sort_order.asc"},
        )
        response.raise_for_status()
        return response.json()


def load_book_documents() -> list[LoadedDocument]:
    '''Supabase에서 책 데이터 로딩'''
    books = fetch_books_from_supabase()
    documents: list[LoadedDocument] = []

    with httpx.Client(timeout=60.0) as client:
        for book in books:
            pdf_url = book.get("pdf_url", "")
            pdf_bytes: bytes | None = None

            if pdf_url:
                pdf_response = client.get(pdf_url)
                pdf_response.raise_for_status()
                pdf_bytes = pdf_response.content

            documents.append(
                LoadedDocument(
                    source=f"book:{book.get('id', book.get('title', 'unknown'))}",
                    title=book.get("title", ""),
                    category=book.get("category", "book"),
                    content=book.get("description") or "",
                    pdf_bytes=pdf_bytes,
                    metadata={
                        "subtitle": book.get("subtitle"),
                        "description": book.get("description"),
                        "image_url": book.get("image_url"),
                        "pdf_url": pdf_url,
                        "sort_order": book.get("sort_order"),
                    },
                )
            )

    return documents


def load_all_documents() -> list[LoadedDocument]:
    '''모든 문서 로딩'''
    return load_local_markdown_documents() + load_book_documents()
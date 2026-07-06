"""Supabase books PDF 파이프라인.

PDF → Marker(페이지별 Markdown) → pdfplumber(페이지별 Table)
→ page_number merge → metadata → chunk → embedding → FAISS 저장
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import io
import json
import os
import re
import tempfile
import pdfplumber
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from marker.config.parser import ConfigParser
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered

from app.api.data.vectorstore.embeding.filecall import LoadedDocument, load_book_documents

EMBED_DIR = Path(__file__).resolve().parent
VECTORSTORE_DIR = EMBED_DIR.parent / "faiss"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "text-embedding-ada-002"
PAGE_MARKER_PATTERN = re.compile(r"\n\n(\d+)\n-{48}\n\n")


@dataclass
class MergedPage:
    page_number: int
    content: str
    product_name: str
    category: str
    model_name: str
    source: str

def _load_env() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

def _create_marker_converter():
    '''Marker 파일 변환기 생성'''
    config_parser = ConfigParser({"paginate_output": True})
    return PdfConverter(
        config=config_parser.generate_config_dict(),
        artifact_dict=create_model_dict(),
        processor_list=config_parser.get_processors(),
        renderer=config_parser.get_renderer(),
        llm_service=config_parser.get_llm_service(),
    )

def extract_marker_pages(pdf_bytes: bytes, converter) -> dict[int, str]:
    """Marker로 PDF 전체 변환 후 페이지별 Markdown 분리."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        rendered = converter(tmp_path)
        markdown = rendered.markdown if hasattr(rendered, "markdown") else ""
        if not markdown:

            markdown, _, _ = text_from_rendered(rendered)
    finally:
        os.unlink(tmp_path)

    return _parse_paginated_markdown(markdown)


def _parse_paginated_markdown(markdown: str) -> dict[int, str]:
    '''페이지별 Markdown 파싱'''
    pages: dict[int, str] = {}
    if not markdown.strip():
        return pages

    matches = list(PAGE_MARKER_PATTERN.finditer(markdown))
    if not matches:
        pages[1] = markdown.strip()
        return pages

    if matches[0].start() > 0:
        preamble = markdown[: matches[0].start()].strip()
        if preamble:
            pages[1] = preamble

    for idx, match in enumerate(matches):
        page_number = int(match.group(1)) + 1
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        content = markdown[start:end].strip()
        if content:
            pages[page_number] = content

    return pages


def extract_pdfplumber_tables(pdf_bytes: bytes) -> dict[int, str]:
    """pdfplumber로 페이지별 테이블을 Markdown 테이블로 추출."""
    tables_by_page: dict[int, str] = {}

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for index, page in enumerate(pdf.pages):
            page_number = index + 1
            tables = page.extract_tables() or []
            table_blocks: list[str] = []

            for table in tables:
                if not table:
                    continue
                rows = [
                    "| " + " | ".join(str(cell or "").strip() for cell in row) + " |"
                    for row in table
                ]
                if not rows:
                    continue
                separator = "| " + " | ".join(["---"] * len(table[0])) + " |"
                table_blocks.append("\n".join([rows[0], separator, *rows[1:]]))

            if table_blocks:
                tables_by_page[page_number] = "\n\n".join(table_blocks)

    return tables_by_page


def merge_pages(
    marker_pages: dict[int, str],
    table_pages: dict[int, str],
    document: LoadedDocument,
) -> list[MergedPage]:
    """page_number 기준으로 Marker Markdown + pdfplumber Table 병합."""
    product_name = document.title
    category = document.category
    model_name = document.metadata.get("subtitle") or document.title
    source = document.source

    all_page_numbers = sorted(set(marker_pages) | set(table_pages))
    merged: list[MergedPage] = []

    for page_number in all_page_numbers:
        parts: list[str] = []
        marker_text = marker_pages.get(page_number, "").strip()
        table_text = table_pages.get(page_number, "").strip()

        if marker_text:
            parts.append(marker_text)
        if table_text:
            parts.append(f"## Tables\n\n{table_text}")

        content = "\n\n".join(parts).strip()
        if not content:
            continue

        merged.append(
            MergedPage(
                page_number=page_number,
                content=content,
                product_name=product_name,
                category=category,
                model_name=model_name,
                source=source,
            )
        )

    return merged


def create_chunks(merged_pages: list[MergedPage]) -> list[Document]:
    """병합된 페이지를 metadata 포함 chunk로 분할."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    documents: list[Document] = []

    for page in merged_pages:
        chunks = splitter.split_text(page.content)
        for chunk_index, chunk_text in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "product_name": page.product_name,
                        "category": page.category,
                        "model_name": page.model_name,
                        "source": page.source,
                        "page_number": page.page_number,
                        "chunk_index": chunk_index,
                    },
                )
            )

    return documents


def embed_and_save_faiss(documents: list[Document]) -> Path:
    """chunk 임베딩 후 FAISS + metadata.json 저장."""
    _load_env()
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY 환경변수가 필요합니다.")

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(str(VECTORSTORE_DIR))

    metadata = [
        {
            "id": idx,
            "content": doc.page_content,
            **doc.metadata,
        }
        for idx, doc in enumerate(documents)
    ]
    metadata_path = VECTORSTORE_DIR / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return VECTORSTORE_DIR


def process_book_pdf(document: LoadedDocument, converter) -> list[Document]:
    """단일 Supabase book PDF 전체 파이프라인."""
    if not document.pdf_bytes:
        return []

    marker_pages = extract_marker_pages(document.pdf_bytes, converter)
    table_pages = extract_pdfplumber_tables(document.pdf_bytes)
    merged_pages = merge_pages(marker_pages, table_pages, document)
    return create_chunks(merged_pages)


def build_book_pdf_index() -> Path:
    """Supabase books PDF만 대상으로 FAISS 인덱스 빌드."""
    _load_env()
    books = [doc for doc in load_book_documents() if doc.pdf_bytes]
    if not books:
        raise ValueError("처리할 Supabase book PDF가 없습니다.")

    converter = _create_marker_converter()
    all_documents: list[Document] = []

    for book in books:
        chunks = process_book_pdf(book, converter)
        all_documents.extend(chunks)

    if not all_documents:
        raise ValueError("생성된 chunk가 없습니다.")

    return embed_and_save_faiss(all_documents)


if __name__ == "__main__":
    output_dir = build_book_pdf_index()
    print(f"FAISS 인덱스 저장 완료: {output_dir}")

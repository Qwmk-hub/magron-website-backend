"""로컬 company.md + Supabase books(PDF) → chunk → embedding → FAISS 저장."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import pdfplumber
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from marker.config.parser import ConfigParser
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered

from app.data.loader import (
    LoadedDocument,
    load_book_documents,
    load_local_markdown_documents,
)
from app.config import settings

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
VECTORSTORE_DIR = Path(__file__).resolve().parent / "faiss"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "text-embedding-3-small"
PAGE_MARKER_PATTERN = re.compile(r"\n\n(\d+)\n-{48}\n\n")


@dataclass
class ChunkRecord:
    id: str
    source: str
    path: str
    chunk_index: int
    type: str
    text: str

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "path": self.path,
            "chunk_index": self.chunk_index,
            "type": self.type,
            "text": self.text,
        }


@dataclass
class BuildResult:
    output_dir: Path
    chunk_count: int
    processed_files: list[str]
    skipped_files: list[str]


def _load_env() -> None:
    load_dotenv(PROJECT_ROOT / ".env")


def _book_source_name(document: LoadedDocument) -> str:
    title = document.title.strip()
    if title:
        return title if title.lower().endswith(".pdf") else f"{title}.pdf"

    pdf_url = document.metadata.get("pdf_url", "")
    if pdf_url:
        name = Path(urlparse(pdf_url).path).name
        if name:
            return name

    return f"{document.source}.pdf"


def _book_path(document: LoadedDocument) -> str:
    return document.metadata.get("pdf_url") or document.source


def _create_marker_converter():
    config_parser = ConfigParser({
        "output_format" : "markdown",
        "paginate_output": True
    })
    return PdfConverter(
        config=config_parser.generate_config_dict(),
        artifact_dict=create_model_dict(),
        processor_list=config_parser.get_processors(),
        renderer=config_parser.get_renderer(),
        llm_service=config_parser.get_llm_service(),
    )


def _parse_paginated_markdown(markdown: str) -> dict[int, str]:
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


def extract_marker_pages(pdf_bytes: bytes, converter) -> dict[int, str]:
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


def extract_pdfplumber_tables(pdf_bytes: bytes) -> dict[int, str]:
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


def merge_pdf_content(marker_pages: dict[int, str], table_pages: dict[int, str]) -> str:
    all_page_numbers = sorted(set(marker_pages) | set(table_pages))
    page_sections: list[str] = []

    for page_number in all_page_numbers:
        parts: list[str] = []
        marker_text = marker_pages.get(page_number, "").strip()
        table_text = table_pages.get(page_number, "").strip()

        if marker_text:
            parts.append(marker_text)
        if table_text:
            parts.append(f"## Tables\n\n{table_text}")

        content = "\n\n".join(parts).strip()
        if content:
            page_sections.append(content)

    return "\n\n---\n\n".join(page_sections).strip()


def process_pdf_bytes(pdf_bytes: bytes, converter) -> str:
    marker_pages = extract_marker_pages(pdf_bytes, converter)
    table_pages = extract_pdfplumber_tables(pdf_bytes)
    return merge_pdf_content(marker_pages, table_pages)


def create_chunks(
    text: str,
    source: str,
    path: str,
    doc_type: str,
) -> list[ChunkRecord]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(text)
    records: list[ChunkRecord] = []

    for chunk_index, chunk_text in enumerate(chunks):
        chunk_text = chunk_text.strip()
        if not chunk_text:
            continue
        records.append(
            ChunkRecord(
                id=f"{source}#{chunk_index}",
                source=source,
                path=path,
                chunk_index=chunk_index,
                type=doc_type,
                text=chunk_text,
            )
        )

    return records


def _records_to_documents(records: list[ChunkRecord]) -> list[Document]:
    return [
        Document(
            page_content=record.text,
            metadata={
                "id": record.id,
                "source": record.source,
                "path": record.path,
                "chunk_index": record.chunk_index,
                "type": record.type,
            },
        )
        for record in records
    ]


def embed_and_save_faiss(records: list[ChunkRecord]) -> Path:
    _load_env()
    api_key = os.getenv("OPENAI_API_KEY") or settings.openai_api_key
    if not api_key:
        raise ValueError("OPENAI_API_KEY 환경변수가 필요합니다.")

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    documents = _records_to_documents(records)
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(str(VECTORSTORE_DIR))

    metadata_path = VECTORSTORE_DIR / "metadata.json"
    metadata_path.write_text(
        json.dumps([record.to_dict() for record in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return VECTORSTORE_DIR


def build_vectorstore() -> BuildResult:
    """로컬 company.md + Supabase books PDF → chunk → embedding → FAISS 저장."""
    all_records: list[ChunkRecord] = []
    processed_files: list[str] = []
    skipped_files: list[str] = []

    for document in load_local_markdown_documents():
        text = document.content.strip()
        if not text:
            continue
        source = "company.md"
        path = document.metadata.get("file_path", source)
        records = create_chunks(text=text, source=source, path=path, doc_type="markdown")
        all_records.extend(records)
        processed_files.append(source)

    books = [book for book in load_book_documents() if book.pdf_bytes]
    print(f"Supabase에서 가져온 PDF 개수: {len(books)}")
    if not books:
        warnings.warn("Supabase에서 가져온 PDF가 없습니다.", stacklevel=2)

    converter = None
    if books:
        try:
            converter = _create_marker_converter()
        except Exception as exc:
            warnings.warn(f"marker-pdf 초기화 실패 — PDF 처리를 건너뜁니다: {exc}", stacklevel=2)
            skipped_files.extend(_book_source_name(book) for book in books)
            books = []

    for book in books:
        source_name = _book_source_name(book)
        try:
            print(f"PDF 처리 시작: {source_name}")

            if converter is None:
                raise RuntimeError("marker-pdf converter가 없습니다.")
            if not book.pdf_bytes:
                raise ValueError("PDF 바이트가 없습니다.")

            merged_text = process_pdf_bytes(book.pdf_bytes, converter)
            print(f"PDF 텍스트 추출 완료: {source_name}, length={len(merged_text)}")

            if not merged_text.strip():
                warnings.warn(f"PDF에서 추출된 텍스트가 없습니다: {source_name}", stacklevel=2)
                skipped_files.append(source_name)
                continue

            records = create_chunks(
                text=merged_text,
                source=source_name,
                path=_book_path(book),
                doc_type="pdf_text",
            )

            print(f"PDF chunk 생성 완료: {source_name}, chunks={len(records)}")

            all_records.extend(records)
            processed_files.append(source_name)
        except Exception as exc:
            warnings.warn(f"PDF 처리 실패 ({source_name}): {exc}", stacklevel=2)
            skipped_files.append(source_name)

    if not all_records:
        raise ValueError(
            "처리된 chunk가 없습니다. company.md, Supabase books, OPENAI_API_KEY를 확인하세요."
        )

    output_dir = embed_and_save_faiss(all_records)
    return BuildResult(
        output_dir=output_dir,
        chunk_count=len(all_records),
        processed_files=processed_files,
        skipped_files=skipped_files,
    )

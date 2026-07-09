"""app/data/documents MD 파일 → chunk → embedding → FAISS 저장."""

from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.data.loader import load_local_markdown_documents

PROJECT_ROOT = Path(__file__).resolve().parents[3]
VECTORSTORE_DIR = Path(__file__).resolve().parent / "faiss"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "text-embedding-3-small"


@dataclass
class ChunkRecord:
    id: str
    source: str
    path: str
    chunk_index: int
    type: str
    text: str
    table_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "path": self.path,
            "chunk_index": self.chunk_index,
            "type": self.type,
            "text": self.text,
            "table_id": self.table_id,
        }


@dataclass
class BuildResult:
    output_dir: Path
    chunk_count: int
    processed_files: list[str]
    skipped_files: list[str]


def _heading_level(line: str) -> int:
    """마크다운 헤딩 레벨(#의 개수). 헤딩이 아니면 0."""
    stripped = line.strip()
    level = len(stripped) - len(stripped.lstrip("#"))
    # '#' 뒤에 공백이 있어야 헤딩으로 인정 (예: '#tag' 는 제외)
    if level and stripped[level:level + 1] in (" ", ""):
        return level
    return 0


def _is_table_separator(line: str) -> bool:
    """마크다운 표 구분선(| --- | --- |) 여부."""
    stripped = line.strip()
    if "|" not in stripped or "-" not in stripped:
        return False
    return bool(re.fullmatch(r"\|?[\s:\-|]+\|?", stripped))


def _parse_row(line: str) -> list[str]:
    """표 한 행을 셀 리스트로 분해."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _split_markdown_segments(text: str) -> list[tuple[str, str, str]]:
    """MD를 (kind, content, breadcrumb) 세그먼트로 분리.

    kind는 'prose' 또는 'table'. breadcrumb은 해당 위치의 헤딩 경로
    (예: '01. Gas & Dust Sealing Specification > For Corrosive gas').
    표는 헤더+구분선+본문이 절대 쪼개지지 않도록 하나의 세그먼트로 묶는다.
    """
    lines = text.split("\n")
    segments: list[tuple[str, str, str]] = []
    heading_stack: dict[int, str] = {}
    buffer: list[str] = []

    def breadcrumb() -> str:
        return " > ".join(
            heading_stack[level] for level in sorted(heading_stack) if heading_stack[level]
        )

    def flush_prose() -> None:
        content = "\n".join(buffer).strip()
        if content:
            segments.append(("prose", content, breadcrumb()))
        buffer.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        level = _heading_level(line)
        if level:
            flush_prose()
            for existing in [lv for lv in heading_stack if lv >= level]:
                del heading_stack[existing]
            heading_stack[level] = stripped[level:].strip()
            buffer.append(line)
            i += 1
            continue

        if (
            stripped.startswith("|")
            and i + 1 < len(lines)
            and _is_table_separator(lines[i + 1])
        ):
            flush_prose()
            table_lines = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            segments.append(("table", "\n".join(table_lines), breadcrumb()))
            continue

        buffer.append(line)
        i += 1

    flush_prose()
    return segments


def _split_table_by_rows(table_md: str, breadcrumb: str, max_size: int) -> list[str]:
    """표를 통째로 유지하되, max_size를 넘으면 행 단위로 나누고 헤더를 반복한다."""
    lines = [line for line in table_md.split("\n") if line.strip()]
    if len(lines) < 2:
        return [table_md]

    header, separator = lines[0], lines[1]
    prefix = f"[{breadcrumb}]\n" if breadcrumb else ""
    base_len = len(prefix) + len(header) + len(separator)

    chunks: list[str] = []
    current = [header, separator]
    cur_len = base_len
    for row in lines[2:]:
        if cur_len + len(row) > max_size and len(current) > 2:
            chunks.append(prefix + "\n".join(current))
            current = [header, separator, row]
            cur_len = base_len + len(row)
        else:
            current.append(row)
            cur_len += len(row)
    if len(current) > 2:
        chunks.append(prefix + "\n".join(current))
    return chunks


def _serialize_table_rows(table_md: str, breadcrumb: str, source: str) -> list[str]:
    """각 데이터 행을 헤더와 묶어 '항목: 값' 형태의 자기설명 문장으로 직렬화."""
    lines = [line for line in table_md.split("\n") if line.strip()]
    if len(lines) < 3:
        return []

    header = _parse_row(lines[0])
    context = source + (f" / {breadcrumb}" if breadcrumb else "")

    texts: list[str] = []
    for row in lines[2:]:
        cells = _parse_row(row)
        pairs = [
            f"{label}: {value}"
            for label, value in zip(header, cells)
            if label and value
        ]
        if pairs:
            texts.append(f"[{context}] " + ", ".join(pairs))
    return texts


def create_chunks(
    text: str,
    source: str,
    path: str,
) -> list[ChunkRecord]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    records: list[ChunkRecord] = []
    index = 0

    def add(chunk_text: str, chunk_type: str, table_id: str | None = None) -> None:
        nonlocal index
        chunk_text = chunk_text.strip()
        if not chunk_text:
            return
        records.append(
            ChunkRecord(
                id=f"{source}#{index}",
                source=source,
                path=path,
                chunk_index=index,
                type=chunk_type,
                text=chunk_text,
                table_id=table_id,
            )
        )
        index += 1

    table_counter = 0
    # 같은 상위 섹션(H2)에 속한 표들을 모아두기 위한 수집소 (교차-표 열거 질문 대응)
    section_tables: dict[str, list[str]] = {}

    for kind, content, breadcrumb in _split_markdown_segments(text.strip()):
        if kind == "prose":
            for chunk_text in splitter.split_text(content):
                add(chunk_text, "markdown")
        else:  # table
            # 같은 표의 조각(전체 표/행)을 하나로 묶는 ID — 검색 시 부모 표 복원용
            table_id = f"{source}#T{table_counter}"
            table_counter += 1
            # ① 표를 통째로 유지 (범위·개요 질문용)
            for table_chunk in _split_table_by_rows(content, breadcrumb, CHUNK_SIZE):
                add(table_chunk, "table", table_id)
            # ② 행 직렬화 (정밀 값 조회용)
            for row_text in _serialize_table_rows(content, breadcrumb, source):
                add(row_text, "table_row", table_id)
            # ③ 섹션 그룹핑용 수집 (H1 문서 제목은 건너뛰고 H2를 섹션 키로 사용)
            parts = breadcrumb.split(" > ")
            section_key = parts[1] if len(parts) > 1 else (parts[0] if parts else "")
            if section_key:
                section_tables.setdefault(section_key, []).append(
                    f"[{breadcrumb}]\n{content}"
                )

    # 한 섹션에 표가 2개 이상이면, 모두 묶은 chunk를 추가한다.
    # (활성/비활성/Grease 처럼 컬럼이 유사해 개별 표는 검색에서 서로를 가리는 문제 해결)
    section_counter = 0
    for section_key, table_texts in section_tables.items():
        if len(table_texts) < 2:
            continue
        combined = (
            f"[{source} / {section_key}] 아래는 이 섹션의 모든 표입니다.\n\n"
            + "\n\n".join(table_texts)
        )
        if len(combined) > 6000:  # 지나치게 큰 섹션은 그룹 chunk 생략
            continue
        add(combined, "table", f"{source}#SG{section_counter}")
        section_counter += 1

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
                "table_id": record.table_id,
            },
        )
        for record in records
    ]


def embed_and_save_faiss(records: list[ChunkRecord]) -> Path:
    load_dotenv(PROJECT_ROOT / ".env")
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
    """app/data/documents MD 파일 → chunk → embedding → FAISS 저장."""
    all_records: list[ChunkRecord] = []
    processed_files: list[str] = []
    skipped_files: list[str] = []

    documents = load_local_markdown_documents()
    print(f"로컬 MD 파일 개수: {len(documents)}")
    if not documents:
        raise ValueError("app/data/documents에 MD 파일이 없습니다.")

    for document in documents:
        source = document.metadata.get("file_name", f"{document.title}.md")
        path = document.metadata.get("file_path", source)
        text = document.content.strip()

        if not text:
            warnings.warn(f"빈 문서를 건너뜁니다: {source}", stacklevel=2)
            skipped_files.append(source)
            continue

        records = create_chunks(text=text, source=source, path=path)
        all_records.extend(records)
        processed_files.append(source)
        print(f"MD 처리 완료: {source}, chunks={len(records)}")

    if not all_records:
        raise ValueError(
            "처리된 chunk가 없습니다. MD 파일 내용과 OPENAI_API_KEY를 확인하세요."
        )

    output_dir = embed_and_save_faiss(all_records)
    return BuildResult(
        output_dir=output_dir,
        chunk_count=len(all_records),
        processed_files=processed_files,
        skipped_files=skipped_files,
    )

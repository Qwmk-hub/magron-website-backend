"""FAISS 벡터스토어 빌드 스크립트."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.vectorstore.chunking import build_vectorstore


def main() -> None:
    result = build_vectorstore()

    print(f"FAISS 인덱스 저장 완료: {result.output_dir}")
    print(f"생성된 chunk 개수: {result.chunk_count}")
    print("처리된 파일:")
    for name in result.processed_files:
        print(f"  - {name}")
    if result.skipped_files:
        print("건너뛴 파일:")
        for name in result.skipped_files:
            print(f"  - {name}")


if __name__ == "__main__":
    warnings.filterwarnings("default", category=UserWarning)
    main()

"""Ingest knowledge_files/ into chroma_db/, incrementally.

    uv run python src/ai-knowledge-rag-app/ingest.py

The code lives in agentic_qa.knowledge.ingest (shared with the server); for another folder use
`agentic-qa knowledge ingest <folder> --index <folder>`.
"""

from pathlib import Path

from agentic_qa.config import get_settings
from agentic_qa.knowledge.ingest import ingest_folder

HERE = Path(__file__).resolve().parent
COLLECTION = "shopflow_app_knowledge"


def main() -> None:
    result, total = ingest_folder(
        HERE / "knowledge_files", HERE / "chroma_db", COLLECTION, get_settings()
    )
    print(f"new or changed: {list(result.indexed) or '-'} ({result.chunks} chunks)")
    print(f"unchanged, skipped: {list(result.unchanged) or '-'}")
    print(f"removed: {list(result.removed) or '-'}")
    print(f"index now holds {total} chunks in {HERE / 'chroma_db'}")


if __name__ == "__main__":
    main()

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _int_env(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
FAISS_INDEX_PATH = Path(os.getenv("FAISS_INDEX_PATH", "indexes/faiss_index"))
BM25_INDEX_PATH = Path(os.getenv("BM25_INDEX_PATH", "indexes/bm25_index"))
EXTERNAL_BM25_DIR = Path(os.getenv("EXTERNAL_BM25_DIR", "bm25_index"))
EXTERNAL_BM25_MODE = os.getenv("EXTERNAL_BM25_MODE", "auto").lower()
DATABASE_URL = (
    os.getenv("DATABASE_URL")
    or os.getenv("NEON_DATABASE_URL")
    or os.getenv("NEON_DB_URL")
    or os.getenv("PostgreSql_API_KEY")
    or os.getenv("POSTGRESQL_API_KEY")
    or os.getenv("POSTGRES_API_KEY")
    or ""
).strip().strip("'\"")
CHUNK_TABLE = os.getenv("CHUNK_TABLE", "chunks")
CHUNK_ID_COLUMN = os.getenv("CHUNK_ID_COLUMN", "chunk_id")
MAX_REPAIR_ATTEMPTS = _int_env("MAX_REPAIR_ATTEMPTS", 2)
RETRIEVAL_TOP_K = _int_env("RETRIEVAL_TOP_K", 8)
FUSED_TOP_K = _int_env("FUSED_TOP_K", 8)

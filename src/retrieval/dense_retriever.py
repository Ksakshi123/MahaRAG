from pathlib import Path
from typing import Any

from src.config import FAISS_INDEX_PATH, RETRIEVAL_TOP_K
from src.knowledge_base.dense_index import DenseIndex
from src.schemas.retrieval import RetrievalResult


class DenseRetriever:
    def __init__(self, index: DenseIndex | None = None, index_path: Path | str | None = None, top_k: int = RETRIEVAL_TOP_K) -> None:
        self.index = index or DenseIndex.load(index_path or FAISS_INDEX_PATH)
        self.top_k = top_k

    def retrieve(self, query: str) -> list[RetrievalResult]:
        return [
            RetrievalResult(passage_id=passage_id, score=score, rank=rank)
            for rank, (passage_id, score) in enumerate(self.index.search(query, top_k=self.top_k), start=1)
        ]


class NullDenseRetriever:
    def retrieve(self, query: str) -> list[RetrievalResult]:
        return []

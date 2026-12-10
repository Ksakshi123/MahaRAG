from pathlib import Path

from src.config import BM25_INDEX_PATH, RETRIEVAL_TOP_K
from src.knowledge_base.lexical_index import LexicalIndex
from src.schemas.retrieval import RetrievalResult


class LexicalRetriever:
    def __init__(self, index: LexicalIndex | None = None, index_path: Path | str | None = None, top_k: int = RETRIEVAL_TOP_K) -> None:
        self.index = index or LexicalIndex.load(index_path or BM25_INDEX_PATH)
        self.top_k = top_k

    def retrieve(self, query: str) -> list[RetrievalResult]:
        return [
            RetrievalResult(passage_id=passage_id, score=score, rank=rank)
            for rank, (passage_id, score) in enumerate(self.index.search(query, top_k=self.top_k), start=1)
        ]

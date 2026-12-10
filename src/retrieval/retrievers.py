from typing import Any

from src.schemas.retrieval import RetrievalResult


def dense_retriever(index: Any, query: str, top_k: int) -> list[RetrievalResult]:
    return [
        RetrievalResult(passage_id=passage_id, score=score, rank=rank)
        for rank, (passage_id, score) in enumerate(index.search(query, top_k=top_k), start=1)
    ]


def lexical_retriever(index: Any, query: str, top_k: int) -> list[RetrievalResult]:
    return [
        RetrievalResult(passage_id=passage_id, score=score, rank=rank)
        for rank, (passage_id, score) in enumerate(index.search(query, top_k=top_k), start=1)
    ]

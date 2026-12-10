from pathlib import Path

from src.agents.query_understanding import understand_query
from src.config import EXTERNAL_BM25_DIR, RETRIEVAL_TOP_K
from src.knowledge_base.external_bm25 import ExternalBM25IndexSet, tokenize_external
from src.schemas.retrieval import RetrievalResult
from src.schemas.query import QueryUnderstanding
from src.utils.locations import canonical_state, state_matches


class MultilingualBM25Retriever:
    def __init__(self, index_set: ExternalBM25IndexSet | None = None, directory: Path | str | None = None, top_k: int = RETRIEVAL_TOP_K, candidate_multiplier: int = 4) -> None:
        self.index_set = index_set or ExternalBM25IndexSet(directory or EXTERNAL_BM25_DIR)
        self.top_k = top_k
        self.candidate_k = max(top_k * candidate_multiplier, top_k)

    def retrieve(self, query: str) -> list[RetrievalResult]:
        candidates = self.index_set.search(query, top_k=self.candidate_k)
        if len(candidates) <= self.top_k:
            return self._to_results(candidates[: self.top_k])
        info = understand_query(query)
        reranked = sorted(
            ((passage_id, score + self._boost(info, passage_id)) for passage_id, score in candidates),
            key=lambda item: (-item[1], item[0]),
        )
        return self._to_results(reranked[: self.top_k])

    def _to_results(self, ranked: list[tuple[str, float]]) -> list[RetrievalResult]:
        return [
            RetrievalResult(passage_id=passage_id, score=score, rank=rank)
            for rank, (passage_id, score) in enumerate(ranked, start=1)
        ]

    def _boost(self, info: QueryUnderstanding, passage_id: str) -> float:
        location = self.index_set.chunk_meta(passage_id)
        if location is None:
            return 0.0
        _, meta = location
        boost = 0.0
        meta_scheme_name = str(meta.get("scheme_name") or "")
        meta_scheme_id = str(meta.get("scheme_id") or "")
        meta_tokens = set(tokenize_external(f"{meta_scheme_name} {meta_scheme_id}"))
        terms = [info.scheme_name, info.scheme_id, *info.scheme_aliases]
        best_overlap = 0.0
        for term in terms:
            if not term:
                continue
            term_text = str(term).lower()
            if term_text and (term_text in meta_scheme_name.lower() or term_text == meta_scheme_id.lower()):
                best_overlap = 1.0
                break
            term_tokens = set(tokenize_external(str(term)))
            if term_tokens:
                overlap = len(term_tokens & meta_tokens) / len(term_tokens)
                best_overlap = max(best_overlap, overlap)
        if best_overlap >= 0.7:
            boost += 3.0
        elif best_overlap >= 0.5:
            boost += 1.0
        if info.scheme_id and info.scheme_id.lower() == meta_scheme_id.lower():
            boost += 2.0
        meta_state = str(meta.get("state") or "").strip()
        if info.detected_state:
            if meta_state and state_matches(meta_state, info.detected_state):
                boost += 4.0
            elif canonical_state(meta_state) == "All India":
                boost += 0.6 if info.scheme_name else -0.5
            elif meta_state:
                boost -= 2.0
        elif meta_state.lower() == "all india":
            boost += 0.4
        return boost

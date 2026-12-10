from src.schemas.retrieval import FusedEvidence, RetrievalResult


def reciprocal_rank_fusion(
    dense_results: list[RetrievalResult],
    lexical_results: list[RetrievalResult],
    top_k: int = 8,
    k: int = 60,
) -> list[FusedEvidence]:
    scores: dict[str, float] = {}
    dense_by_id = {item.passage_id: item for item in dense_results}
    lexical_by_id = {item.passage_id: item for item in lexical_results}

    for item in dense_results:
        scores[item.passage_id] = scores.get(item.passage_id, 0.0) + 1.0 / (k + item.rank)
    for item in lexical_results:
        scores[item.passage_id] = scores.get(item.passage_id, 0.0) + 1.0 / (k + item.rank)

    fused = [
        FusedEvidence(
            passage_id=passage_id,
            fused_score=score,
            retrieval_rank=index,
            dense_rank=dense_by_id.get(passage_id).rank if dense_by_id.get(passage_id) else None,
            dense_score=dense_by_id.get(passage_id).score if dense_by_id.get(passage_id) else None,
            lexical_rank=lexical_by_id.get(passage_id).rank if lexical_by_id.get(passage_id) else None,
            lexical_score=lexical_by_id.get(passage_id).score if lexical_by_id.get(passage_id) else None,
        )
        for index, (passage_id, score) in enumerate(sorted(scores.items(), key=lambda item: (-item[1], item[0])), start=1)
    ]
    return fused[:top_k]

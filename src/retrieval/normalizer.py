from src.schemas.evidence import NormalizedEvidence, normalize_evidence
from src.schemas.passage import Passage
from src.schemas.retrieval import FusedEvidence


def normalize_fused_evidence(passages: dict[str, Passage], fused_results: list[FusedEvidence]) -> list[NormalizedEvidence]:
    evidence = []
    for fused in fused_results:
        passage = passages.get(fused.passage_id)
        if passage is None:
            raise KeyError(f"Fused result references unknown passage_id: {fused.passage_id}")
        evidence.append(normalize_evidence(passage, fused))
    return evidence

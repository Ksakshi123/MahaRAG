from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.passage import Passage
from src.schemas.retrieval import FusedEvidence


class NormalizedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    passage_id: str
    scheme_name: str
    passage_text: str
    source_name: str
    source_url: str
    source_type: str
    language: str
    publication_date: str | None = None
    last_updated_date: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    retrieval_rank: int = Field(ge=1)
    dense_rank: int | None = Field(default=None, ge=1)
    lexical_rank: int | None = Field(default=None, ge=1)
    fused_score: float


def normalize_evidence(passage: Passage, fused: FusedEvidence) -> NormalizedEvidence:
    return NormalizedEvidence(
        evidence_id=f"E{fused.retrieval_rank:03d}",
        passage_id=passage.passage_id,
        scheme_name=passage.scheme_name,
        passage_text=passage.passage_text,
        source_name=passage.source_name,
        source_url=passage.source_url,
        source_type=passage.source_type,
        language=passage.language,
        publication_date=passage.publication_date,
        last_updated_date=passage.last_updated_date,
        metadata=passage.metadata,
        retrieval_rank=fused.retrieval_rank,
        dense_rank=fused.dense_rank,
        lexical_rank=fused.lexical_rank,
        fused_score=fused.fused_score,
    )

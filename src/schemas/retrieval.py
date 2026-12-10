from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passage_id: str
    score: float
    rank: int = Field(ge=1)


class FusedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passage_id: str
    fused_score: float
    retrieval_rank: int = Field(ge=1)
    dense_rank: int | None = Field(default=None, ge=1)
    dense_score: float | None = None
    lexical_rank: int | None = Field(default=None, ge=1)
    lexical_score: float | None = None

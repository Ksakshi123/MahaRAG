from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.evidence import NormalizedEvidence
from src.schemas.query import QueryUnderstanding


class CriterionAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "warning", "fail"]
    explanation: str
    evidence_ids: list[str] = Field(default_factory=list)


class PassageEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    passage_id: str
    relevance: Literal["high", "medium", "low", "irrelevant"]
    supported_slots: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    source_traceable: bool
    source_reliability: Literal["official", "secondary", "unknown", "unreliable"]
    consistency_notes: str = ""
    issues: list[str] = Field(default_factory=list)


class SupportedInformation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slot: str
    claim: str
    evidence_ids: list[str] = Field(min_length=1)


class MissingInformation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slot: str
    reason: str


class ConflictingEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str
    claims: list[str] = Field(min_length=2)
    evidence_ids: list[str] = Field(min_length=2)
    resolution_status: Literal["unresolved", "explained_by_date", "explained_by_version", "not_material"]
    explanation: str = ""


class CriticInput(BaseModel):
    query: QueryUnderstanding
    evidence: list[NormalizedEvidence]


class CriticOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["ACCEPT", "REPAIR", "REJECT"]
    criterion_assessments: dict[str, CriterionAssessment]
    passage_evaluations: list[PassageEvaluation]
    supported_information: list[SupportedInformation]
    missing_information: list[MissingInformation]
    issues: list[str] = Field(default_factory=list)
    conflicting_evidence: list[ConflictingEvidence] = Field(default_factory=list)
    repair_instruction: str = ""
    justification: str

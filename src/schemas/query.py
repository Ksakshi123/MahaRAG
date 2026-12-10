from typing import Literal

from pydantic import BaseModel, Field


class InformationSlot(BaseModel):
    name: str
    description: str = ""


class QueryUnderstanding(BaseModel):
    original_query: str
    detected_language: str = "unknown"
    detected_state: str | None = None
    scheme_name: str | None = None
    scheme_id: str | None = None
    scheme_aliases: list[str] = Field(default_factory=list)
    intent: str = "information_request"
    required_slots: list[InformationSlot] = Field(default_factory=list)
    normalized_query: str = ""

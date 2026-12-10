from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passage_id: str
    scheme_name: str
    passage_text: str
    source_name: str
    source_url: str
    source_type: str
    publication_date: str | None = None
    last_updated_date: str | None = None
    language: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Scheme(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scheme_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)

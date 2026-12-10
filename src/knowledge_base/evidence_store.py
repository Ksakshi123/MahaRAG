from typing import Protocol

from src.schemas.passage import Passage


class EvidenceStore(Protocol):
    def get_passages(self, passage_ids: list[str]) -> dict[str, Passage]: ...


class MappingEvidenceStore:
    def __init__(self, passages: dict[str, Passage]) -> None:
        self.passages = passages

    def get_passages(self, passage_ids: list[str]) -> dict[str, Passage]:
        return {passage_id: self.passages[passage_id] for passage_id in passage_ids if passage_id in self.passages}

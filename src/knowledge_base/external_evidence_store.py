from __future__ import annotations

from pathlib import Path

from src.config import EXTERNAL_BM25_DIR
from src.knowledge_base.database_store import DatabaseChunkStore, database_row_to_passage
from src.knowledge_base.external_bm25 import ExternalBM25IndexSet, meta_to_passage
from src.schemas.passage import Passage


class ExternalChunkEvidenceStore:
    def __init__(
        self,
        index_set: ExternalBM25IndexSet | None = None,
        database_store: DatabaseChunkStore | None = None,
        directory: Path | str | None = None,
    ) -> None:
        self.index_set = index_set or ExternalBM25IndexSet(directory or EXTERNAL_BM25_DIR)
        self.database_store = database_store or DatabaseChunkStore()

    def get_passages(self, passage_ids: list[str]) -> dict[str, Passage]:
        fallbacks: dict[str, Passage] = {}
        for passage_id in passage_ids:
            location = self.index_set.chunk_meta(passage_id)
            if location is not None:
                lang, meta = location
                fallbacks[passage_id] = meta_to_passage(meta, lang)

        rows = self.database_store.fetch_chunks(passage_ids) if self.database_store.configured else {}
        passages: dict[str, Passage] = {}
        for passage_id in passage_ids:
            row = rows.get(passage_id)
            fallback = fallbacks.get(passage_id)
            if row is not None:
                passages[passage_id] = database_row_to_passage(row, fallback=fallback)
            elif fallback is not None:
                passages[passage_id] = fallback
        return passages

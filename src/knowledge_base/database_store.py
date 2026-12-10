from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from psycopg import sql
from psycopg.rows import dict_row

from src.config import CHUNK_ID_COLUMN, CHUNK_TABLE, DATABASE_URL
from src.schemas.passage import Passage


def _identifier(name: str):
    return sql.Identifier(*name.split("."))


def _first(row: dict[str, Any], *names: str) -> Any:
    lowered = {str(key).lower(): value for key, value in row.items()}
    for name in names:
        if name in lowered and lowered[name] not in (None, ""):
            return lowered[name]
    return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def database_row_to_passage(row: dict[str, Any], fallback: Passage | None = None) -> Passage:
    fallback = fallback or Passage(
        passage_id="unknown",
        scheme_name="Unknown scheme",
        passage_text="",
        source_name="NeonDB",
        source_url="",
        source_type="database",
        language="en",
        metadata={},
    )
    passage_id = str(_first(row, "chunk_id", "passage_id", "id") or fallback.passage_id)
    language = str(_first(row, "language", "lang") or fallback.language)
    scheme_name = str(_first(row, "scheme_name", "scheme", "name") or fallback.scheme_name)
    passage_text = str(_first(row, "passage_text", "body", "text", "content", "chunk_text") or fallback.passage_text)
    source_name = str(_first(row, "source_name", "source", "source_title", "publisher") or fallback.source_name)
    source_url = str(_first(row, "source_url", "url", "link", "source_link") or fallback.source_url)
    explicit_source_type = _first(row, "source_type", "source_kind", "source_category")
    if explicit_source_type:
        source_type = str(explicit_source_type)
    elif source_url and any(domain in source_url for domain in ("gov.in", "nic.in", "myscheme.gov.in")):
        source_type = "official_scheme_page"
    elif source_url:
        source_type = "secondary"
    else:
        source_type = fallback.source_type
    publication_date = _first(row, "publication_date", "published_at", "published_date", "created_at")
    last_updated_date = _first(row, "last_updated_date", "updated_at", "modified_at")
    used = {
        "chunk_id", "passage_id", "id", "language", "lang", "scheme_name", "scheme", "name",
        "passage_text", "body", "text", "content", "chunk_text", "source_name", "source",
        "source_title", "publisher", "source_url", "url", "link", "source_link", "source_type",
        "source_kind", "source_category", "publication_date", "published_at", "published_date",
        "created_at", "last_updated_date", "updated_at", "modified_at",
    }
    metadata = dict(fallback.metadata)
    metadata.update({str(key): _jsonable(value) for key, value in row.items() if str(key).lower() not in used})
    metadata["db_hydrated"] = True
    return Passage(
        passage_id=passage_id,
        scheme_name=scheme_name,
        passage_text=passage_text,
        source_name=source_name,
        source_url=source_url,
        source_type=source_type,
        publication_date=str(publication_date) if publication_date is not None else fallback.publication_date,
        last_updated_date=str(last_updated_date) if last_updated_date is not None else fallback.last_updated_date,
        language=language,
        metadata=metadata,
    )


class DatabaseChunkStore:
    def __init__(self, dsn: str | None = None, table: str | None = None, id_column: str | None = None) -> None:
        self.dsn = dsn if dsn is not None else DATABASE_URL
        self.table = table or CHUNK_TABLE
        self.id_column = id_column or CHUNK_ID_COLUMN

    @property
    def configured(self) -> bool:
        return bool(self.dsn)

    def fetch_chunks(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not self.configured or not chunk_ids:
            return {}
        import psycopg

        query = sql.SQL("SELECT * FROM {} WHERE {} = ANY(%s)").format(
            _identifier(self.table),
            _identifier(self.id_column),
        )
        with psycopg.connect(
            self.dsn,
            row_factory=dict_row,
            autocommit=True,
            options="-c default_transaction_read_only=on",
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (list(chunk_ids),))
                rows = cursor.fetchall()
        return {str(row.get(self.id_column) or row.get("chunk_id") or row.get("id")): row for row in rows}

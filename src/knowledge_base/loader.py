import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.schemas.passage import Passage, Scheme

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


@lru_cache(maxsize=1)
def load_passages(path: str | Path | None = None) -> tuple[Passage, ...]:
    source = Path(path) if path else DATA_DIR / "passages.json"
    with source.open("r", encoding="utf-8") as handle:
        return tuple(Passage.model_validate(item) for item in json.load(handle))


@lru_cache(maxsize=1)
def load_schemes(path: str | Path | None = None) -> tuple[Scheme, ...]:
    source = Path(path) if path else DATA_DIR / "schemes.json"
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return tuple(Scheme.model_validate(item) for item in payload["schemes"])


def passage_to_dict(passage: Passage) -> dict[str, Any]:
    return passage.model_dump(mode="json")

from functools import lru_cache

from src.schemas.passage import Passage


@lru_cache(maxsize=1)
def passage_map() -> dict[str, Passage]:
    from src.knowledge_base.loader import load_passages

    return {passage.passage_id: passage for passage in load_passages()}

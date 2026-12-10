from pathlib import Path

from src.config import BM25_INDEX_PATH, FAISS_INDEX_PATH
from src.knowledge_base.dense_index import DenseIndex
from src.knowledge_base.lexical_index import LexicalIndex
from src.schemas.passage import Passage


def build_indexes(passages: list[Passage] | tuple[Passage, ...] | None = None) -> None:
    if passages is None:
        from src.knowledge_base.loader import load_passages

        passages = load_passages()
    dense = DenseIndex(passages=passages)
    dense.build()
    dense.save(FAISS_INDEX_PATH)
    lexical = LexicalIndex(passages=passages)
    lexical.build()
    lexical.save(BM25_INDEX_PATH)

import pickle
import re
from pathlib import Path
from typing import Protocol

from rank_bm25 import BM25Okapi

from src.config import BM25_INDEX_PATH
from src.schemas.passage import Passage


class Tokenizer(Protocol):
    def __call__(self, text: str) -> list[str]: ...


def whitespace_tokenizer(text: str) -> list[str]:
    return re.findall(r"\S+", text.lower())


def unicode_word_tokenizer(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)


class LexicalIndex:
    def __init__(
        self,
        passages: list[Passage] | tuple[Passage, ...] | None = None,
        tokenizer: Tokenizer | None = None,
        index_path: Path | str | None = None,
    ) -> None:
        self.tokenizer = tokenizer or unicode_word_tokenizer
        self.passages = list(passages) if passages is not None else []
        self.index_path = Path(index_path or BM25_INDEX_PATH)
        self.bm25: BM25Okapi | None = None
        self._ids: list[str] = []
        if passages is not None:
            self.build()

    def build(self) -> None:
        if not self.passages:
            raise ValueError("Cannot build a lexical index without passages")
        corpus = [self.tokenizer(f"{p.scheme_name} {p.passage_text}") for p in self.passages]
        self.bm25 = BM25Okapi(corpus)
        self._ids = [p.passage_id for p in self.passages]

    def save(self, directory: Path | str | None = None) -> None:
        target = Path(directory or self.index_path)
        target.mkdir(parents=True, exist_ok=True)
        with (target / "bm25.pkl").open("wb") as handle:
            pickle.dump({"bm25": self.bm25, "passage_ids": self._ids, "passages": [p.model_dump(mode="json") for p in self.passages], "tokenizer": self.tokenizer.__name__}, handle)

    @classmethod
    def load(cls, directory: Path | str | None = None, tokenizer: Tokenizer | None = None) -> "LexicalIndex":
        source = Path(directory or BM25_INDEX_PATH)
        with (source / "bm25.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        instance = cls(passages=None, tokenizer=tokenizer or unicode_word_tokenizer, index_path=source)
        instance.passages = [Passage.model_validate(item) for item in payload["passages"]]
        instance.bm25 = payload["bm25"]
        instance._ids = payload["passage_ids"]
        return instance

    def search(self, query: str, top_k: int = 8) -> list[tuple[str, float]]:
        if self.bm25 is None:
            raise RuntimeError("Lexical index has not been built or loaded")
        scores = self.bm25.get_scores(self.tokenizer(query))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [(self._ids[index], float(score)) for index, score in ranked[:top_k] if score > 0]

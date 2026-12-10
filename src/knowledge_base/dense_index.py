import pickle
import re
from pathlib import Path
from typing import Protocol

import numpy as np

from src.config import EMBEDDING_MODEL, FAISS_INDEX_PATH
from src.schemas.passage import Passage


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(self.model.encode([text], normalize_embeddings=True), dtype="float32")[0]


class DenseIndex:
    def __init__(
        self,
        passages: list[Passage] | tuple[Passage, ...] | None = None,
        embedder: Embedder | None = None,
        index_path: Path | str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.embedder = embedder or SentenceTransformerEmbedder()
        self.passages = list(passages) if passages is not None else []
        self.index_path = Path(index_path or FAISS_INDEX_PATH)
        self.embedding_model = embedding_model or getattr(self.embedder, "model_name", EMBEDDING_MODEL)
        self.index = None
        self._ids: list[str] = []
        self.dimension: int | None = None
        if passages is not None:
            self.build()

    def build(self) -> None:
        if not self.passages:
            raise ValueError("Cannot build a dense index without passages")
        import faiss

        texts = [f"{p.scheme_name}: {p.passage_text}" for p in self.passages]
        embeddings = self.embedder.embed_documents(texts)
        self.dimension = int(embeddings.shape[1])
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        self._ids = [p.passage_id for p in self.passages]

    def save(self, directory: Path | str | None = None) -> None:
        import faiss

        if self.index is None:
            raise RuntimeError("Dense index has not been built")
        target = Path(directory or self.index_path)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(target / "index.faiss"))
        with (target / "metadata.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "passage_ids": self._ids,
                    "passages": [p.model_dump(mode="json") for p in self.passages],
                    "embedding_model": self.embedding_model,
                    "dimension": self.dimension,
                },
                handle,
            )

    @classmethod
    def load(cls, directory: Path | str | None = None, embedder: Embedder | None = None) -> "DenseIndex":
        import faiss

        source = Path(directory or FAISS_INDEX_PATH)
        with (source / "metadata.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        instance = cls(passages=None, embedder=embedder, index_path=source)
        instance.passages = [Passage.model_validate(item) for item in payload["passages"]]
        instance.index = faiss.read_index(str(source / "index.faiss"))
        instance._ids = payload["passage_ids"]
        instance.dimension = int(payload.get("dimension") or instance.index.d)
        instance.embedding_model = payload.get("embedding_model", instance.embedding_model)
        return instance

    def search(self, query: str, top_k: int = 8) -> list[tuple[str, float]]:
        if self.index is None:
            raise RuntimeError("Dense index has not been built or loaded")
        vector = self.embedder.embed_query(query)
        vector = np.asarray(vector, dtype="float32").reshape(1, -1)
        if self.dimension is not None and vector.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: index expects {self.dimension}, embedder produced {vector.shape[1]}. "
                "Rebuild the FAISS index after changing EMBEDDING_MODEL."
            )
        scores, indices = self.index.search(vector, min(top_k, len(self._ids)))
        return [(self._ids[int(index)], float(score)) for score, index in zip(scores[0], indices[0]) if index >= 0]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)

from __future__ import annotations

import pickle
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import regex

from src.config import EXTERNAL_BM25_DIR
from src.schemas.passage import Passage
from src.utils.language import detect_language


class _PickledIndex:
    pass


class _PickledBM25:
    pass


_SAFE_PICKLE_MODULES = {
    "bm25_search",
    "numpy",
    "numpy._core.multiarray",
    "numpy.core.multiarray",
    "collections",
    "builtins",
    "datetime",
    "decimal",
}


class ExternalBM25Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "bm25_search":
            if name == "Index":
                return _PickledIndex
            if name == "BM25":
                return _PickledBM25
            raise pickle.UnpicklingError(f"Unsupported bm25_search global: {name}")
        if module not in _SAFE_PICKLE_MODULES and not module.startswith("numpy"):
            raise pickle.UnpicklingError(f"Refusing to unpickle module: {module}")
        return super().find_class(module, name)


def tokenize_external(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return regex.findall(r"\w+", normalized, flags=regex.UNICODE)


class ExternalBM25Index:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._raw = None

    @property
    def raw(self):
        if self._raw is None:
            with self.path.open("rb") as handle:
                self._raw = ExternalBM25Unpickler(handle).load()
        return self._raw

    @property
    def lang(self) -> str:
        return str(self.raw.lang)

    @property
    def bm25(self):
        return self.raw.bm25

    @property
    def meta(self) -> list[dict[str, Any]]:
        return list(self.raw.meta)

    def search(self, query: str, top_k: int = 8) -> list[tuple[str, float]]:
        bm25 = self.bm25
        doc_count = int(bm25.N)
        scores = np.zeros(doc_count, dtype=np.float32)
        doc_lengths = np.asarray(bm25.dl, dtype=np.float32)
        avgdl = float(bm25.avgdl)
        k1 = float(bm25.k1)
        b = float(bm25.b)

        for term in set(tokenize_external(query)):
            document_frequency = bm25.docs.get(term)
            term_frequencies = bm25.tfs.get(term)
            inverse_document_frequency = bm25.idf.get(term)
            if document_frequency is None or term_frequencies is None or inverse_document_frequency is None:
                continue
            documents = np.asarray(document_frequency, dtype=np.int64)
            frequencies = np.asarray(term_frequencies, dtype=np.float32)
            denominator = frequencies + k1 * (1.0 - b + b * doc_lengths[documents] / avgdl)
            contribution = inverse_document_frequency * (frequencies * (k1 + 1.0)) / denominator
            np.add.at(scores, documents, contribution)

        ranked = np.argsort(-scores, kind="stable")
        results = []
        for index in ranked:
            score = float(scores[int(index)])
            if score <= 0:
                break
            results.append((str(self.meta[int(index)]["chunk_id"]), score))
            if len(results) >= top_k:
                break
        return results


def meta_to_passage(meta: dict[str, Any], lang: str) -> Passage:
    section_label = str(meta.get("section_label") or meta.get("section") or "scheme section")
    state = str(meta.get("state") or "").strip()
    source_name = " ".join(part for part in [state, section_label] if part).strip() or "NeonDB scheme knowledge base"
    return Passage(
        passage_id=str(meta["chunk_id"]),
        scheme_name=str(meta.get("scheme_name") or meta.get("scheme_id") or "Unknown scheme"),
        passage_text=str(meta.get("body") or ""),
        source_name=source_name,
        source_url="",
        source_type="database_chunk",
        language=lang,
        metadata={key: value for key, value in meta.items() if key != "body"},
    )


class ExternalBM25IndexSet:
    def __init__(self, directory: Path | str | None = None, languages: tuple[str, ...] = ("en", "hi", "mr")) -> None:
        self.directory = Path(directory or EXTERNAL_BM25_DIR)
        self.languages = languages
        self._indexes: dict[str, ExternalBM25Index] = {}
        self._chunks: dict[str, tuple[str, dict[str, Any]]] | None = None

    @property
    def indexes(self) -> dict[str, ExternalBM25Index]:
        for lang in self.languages:
            if lang in self._indexes:
                continue
            path = self.directory / f"bm25_{lang}.pkl"
            if path.exists():
                self._indexes[lang] = ExternalBM25Index(path)
        return self._indexes

    def search(self, query: str, top_k: int = 8, language: str | None = None) -> list[tuple[str, float]]:
        available = self.indexes
        if not available:
            return []
        lang = language or detect_language(query)
        index = available.get(lang) or available.get("en") or next(iter(available.values()))
        return index.search(query, top_k=top_k)

    def chunk_meta(self, chunk_id: str) -> tuple[str, dict[str, Any]] | None:
        if self._chunks is None:
            self._chunks = {}
            for lang, index in self.indexes.items():
                for meta in index.meta:
                    self._chunks[str(meta["chunk_id"])] = (lang, meta)
        return self._chunks.get(chunk_id)

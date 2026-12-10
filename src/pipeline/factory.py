from pathlib import Path

from src.agents.answer_generator import AnswerGenerator
from src.agents.evidence_critic import EvidenceCritic
from src.agents.llm_client import GroqJSONClient
from src.config import EXTERNAL_BM25_DIR, EXTERNAL_BM25_MODE, GROQ_API_KEY
from src.knowledge_base.external_bm25 import ExternalBM25IndexSet
from src.knowledge_base.external_evidence_store import ExternalChunkEvidenceStore
from src.pipeline.orchestrator import CriticPipeline
from src.retrieval.dense_retriever import NullDenseRetriever
from src.retrieval.multilingual_bm25_retriever import MultilingualBM25Retriever


def external_bm25_enabled() -> bool:
    if EXTERNAL_BM25_MODE in {"1", "true", "yes", "on"}:
        return True
    if EXTERNAL_BM25_MODE in {"0", "false", "no", "off"}:
        return False
    return any((EXTERNAL_BM25_DIR / f"bm25_{lang}.pkl").exists() for lang in ("en", "hi", "mr"))


def build_pipeline(use_llm: bool | None = None, use_external_bm25: bool | None = None) -> CriticPipeline:
    use_llm = bool(GROQ_API_KEY) if use_llm is None else use_llm
    llm_client = GroqJSONClient() if use_llm and GROQ_API_KEY else None
    critic = EvidenceCritic(llm_client)
    answer_generator = AnswerGenerator(llm_client)
    if use_external_bm25 is None:
        use_external_bm25 = external_bm25_enabled()
    if use_external_bm25:
        index_set = ExternalBM25IndexSet(Path(EXTERNAL_BM25_DIR))
        return CriticPipeline(
            dense_retriever=NullDenseRetriever(),
            lexical_retriever=MultilingualBM25Retriever(index_set),
            evidence_store=ExternalChunkEvidenceStore(index_set),
            critic=critic,
            answer_generator=answer_generator,
        )
    return CriticPipeline(critic=critic, answer_generator=answer_generator)

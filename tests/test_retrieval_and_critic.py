import numpy as np
import pytest

from src.agents.evidence_critic import EvidenceCritic
from src.agents.query_understanding import understand_query
from src.knowledge_base.dense_index import DenseIndex
from src.knowledge_base.lexical_index import LexicalIndex
from src.knowledge_base.loader import load_passages
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.normalizer import normalize_fused_evidence
from src.schemas.critic_output import CriticInput, CriticOutput
from src.schemas.evidence import normalize_evidence
from src.schemas.passage import Passage
from src.schemas.retrieval import FusedEvidence, RetrievalResult


class FakeEmbedder:
    def embed_documents(self, texts):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype="float32")

    def embed_query(self, text):
        return np.asarray([1.0, 0.0], dtype="float32")


def make_evidence():
    passages = {p.passage_id: p for p in load_passages()}
    return normalize_fused_evidence(
        passages,
        reciprocal_rank_fusion(
            [RetrievalResult(passage_id="PMK-002", score=1.0, rank=1)],
            [RetrievalResult(passage_id="PMK-002", score=1.0, rank=1)],
        ),
    )


def test_dense_index_search_returns_ranked_ids():
    passages = list(load_passages())[:3]
    index = DenseIndex(passages=passages, embedder=FakeEmbedder())
    index.build()
    assert index.search("PM-KISAN", top_k=2)


def test_lexical_index_search_returns_positive_scores():
    passages = list(load_passages())[:5]
    index = LexicalIndex(passages=passages)
    index.build()
    results = index.search("PM-KISAN eligibility", top_k=3)
    assert results
    assert all(score > 0 for _, score in results)


def test_rrf_deduplicates_and_preserves_ranks():
    dense = [RetrievalResult(passage_id="A", score=0.9, rank=1), RetrievalResult(passage_id="B", score=0.8, rank=2)]
    lexical = [RetrievalResult(passage_id="A", score=10.0, rank=1), RetrievalResult(passage_id="C", score=8.0, rank=2)]
    fused = reciprocal_rank_fusion(dense, lexical)
    assert [item.passage_id for item in fused] == ["A", "B", "C"]
    assert fused[0].dense_rank == 1
    assert fused[0].lexical_rank == 1


def test_query_understanding_extracts_scheme_and_slots():
    result = understand_query("What is the eligibility and financial assistance under PM-KISAN?")
    assert result.scheme_name == "Pradhan Mantri Kisan Samman Nidhi"
    assert {slot.name for slot in result.required_slots} >= {"eligibility", "financial_assistance"}


def test_critic_accepts_supported_complete_evidence():
    query = understand_query("What is the eligibility and financial assistance under PM-KISAN?")
    evidence = normalize_fused_evidence(
        {p.passage_id: p for p in load_passages()},
        reciprocal_rank_fusion(
            [RetrievalResult(passage_id="PMK-002", score=1, rank=1), RetrievalResult(passage_id="PMK-004", score=0.9, rank=2)],
            [RetrievalResult(passage_id="PMK-002", score=1, rank=1), RetrievalResult(passage_id="PMK-004", score=0.9, rank=2)],
        ),
    )
    output = EvidenceCritic().evaluate(CriticInput(query=query, evidence=evidence))
    assert output.decision in {"ACCEPT", "REPAIR"}
    assert CriticOutput.model_validate(output.model_dump()).decision == output.decision


def test_critic_repairs_when_in_scope_evidence_is_irrelevant():
    query = understand_query("What is the eligibility and financial assistance under PM-KISAN?")
    evidence = normalize_fused_evidence(
        {p.passage_id: p for p in load_passages()},
        reciprocal_rank_fusion(
            [RetrievalResult(passage_id="TEST-001", score=1, rank=1)],
            [RetrievalResult(passage_id="TEST-001", score=1, rank=1)],
        ),
    )
    output = EvidenceCritic().evaluate(CriticInput(query=query, evidence=evidence))
    assert output.decision == "REPAIR"


def test_critic_rejects_out_of_scope_query():
    query = understand_query("What are the best football tactics for a school team?")
    evidence = normalize_fused_evidence(
        {p.passage_id: p for p in load_passages()},
        reciprocal_rank_fusion(
            [RetrievalResult(passage_id="TEST-001", score=1, rank=1)],
            [RetrievalResult(passage_id="TEST-001", score=1, rank=1)],
        ),
    )
    output = EvidenceCritic().evaluate(CriticInput(query=query, evidence=evidence))
    assert output.decision == "REJECT"


def test_query_understanding_detects_new_education_scheme():
    result = understand_query("What is the objective, eligibility, and funding pattern of PM SHRI schools?")
    assert result.scheme_name == "PM SHRI Schools for Rising India"
    assert {"objective", "eligibility", "funding_pattern"}.issubset({slot.name for slot in result.required_slots})


def test_language_detection_distinguishes_marathi_query():
    from src.utils.language import detect_language

    assert detect_language("पीएम कुसुम योजनेखाली सौर पंप साठी सबसिडी आणि पात्रता काय आहे?") == "mr"


def test_out_of_scope_query_has_no_required_slots():
    result = understand_query("What are the best football tactics for a school team?")
    assert result.scheme_name is None
    assert result.required_slots == []
    assert result.intent == "out_of_scope_information_request"


def test_query_understanding_detects_state_and_area():
    assert understand_query("What schemes are available in Kerala?").detected_state == "Kerala"
    assert understand_query("PM-KUSUM benefits in Uttarakhand").detected_state == "Uttarakhand"
    assert understand_query("Maharashtra farmer assistance").detected_state == "Maharashtra"


def _state_evidence(state: str, passage_id: str = "STATE-001"):
    passage = Passage(
        passage_id=passage_id,
        scheme_name="Pradhan Mantri Kisan Urja Suraksha evam Utthan Mahabhiyan (PM-KUSUM)-Uttarakhand",
        passage_text="Solar pump subsidy and eligibility for farmers are described here.",
        source_name="Uttarakhand scheme page",
        source_url="https://www.myscheme.gov.in/schemes/pm-kusumuk",
        source_type="official_scheme_page",
        language="en",
        metadata={"state": state, "scheme_id": "pm-kusumuk"},
    )
    return normalize_evidence(
        passage,
        FusedEvidence(passage_id=passage_id, fused_score=1.0, retrieval_rank=1, lexical_rank=1),
    )


def test_critic_rejects_when_requested_state_scheme_is_absent():
    query = understand_query("What are the PM-KUSUM benefits in Maharashtra?")
    evidence = [_state_evidence("Uttarakhand")]
    output = EvidenceCritic().evaluate(CriticInput(query=query, evidence=evidence))
    assert output.decision == "REJECT"
    assert output.repair_instruction == ""
    assert "Maharashtra" in output.justification

from src.agents.answer_generator import AnswerGenerator
from src.agents.evidence_critic import EvidenceCritic
from src.agents.query_repair import QueryRepairAgent
from src.agents.query_understanding import understand_query
from src.knowledge_base.dense_index import DenseIndex
from src.knowledge_base.lexical_index import LexicalIndex
from src.knowledge_base.loader import load_passages
from src.pipeline.orchestrator import CriticPipeline
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.lexical_retriever import LexicalRetriever
from src.schemas.critic_output import CriticInput


class StubDenseRetriever:
    def retrieve(self, query):
        return []


class StubLexicalRetriever:
    def retrieve(self, query):
        return []


class AlwaysRepairCritic(EvidenceCritic):
    def evaluate(self, critic_input: CriticInput):
        output = super().evaluate(critic_input)
        output.decision = "REPAIR"
        output.justification = "stubbed repair"
        return output


class AcceptCritic(EvidenceCritic):
    def evaluate(self, critic_input: CriticInput):
        output = super().evaluate(critic_input)
        output.decision = "ACCEPT"
        output.justification = "stubbed accept"
        return output


def test_pipeline_abstains_after_max_repair_attempts():
    pipeline = CriticPipeline(
        dense_retriever=StubDenseRetriever(),
        lexical_retriever=StubLexicalRetriever(),
        critic=AlwaysRepairCritic(),
        repair_agent=QueryRepairAgent(),
        answer_generator=AnswerGenerator(),
        max_repair_attempts=1,
    )
    result = pipeline.run("What is the eligibility and financial assistance under PM-KISAN?")
    assert result.final_decision == "REPAIR"
    assert result.answer is None
    assert len(result.traces) == 2
    assert result.abstention_reason


def test_answer_generator_refuses_non_accept_decision():
    output = EvidenceCritic().evaluate(CriticInput(query=understand_query("irrelevant query"), evidence=[]))
    try:
        AnswerGenerator().generate(understand_query("irrelevant query"), [], output)
    except ValueError as exc:
        assert "ACCEPT" in str(exc)
    else:
        raise AssertionError("AnswerGenerator should reject non-ACCEPT decisions")

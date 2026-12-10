from dataclasses import dataclass

from src.agents.answer_generator import AnswerGenerator
from src.agents.evidence_critic import EvidenceCritic
from src.agents.llm_client import GroqJSONClient
from src.agents.query_repair import QueryRepairAgent
from src.agents.query_understanding import understand_query
from src.config import FUSED_TOP_K, MAX_REPAIR_ATTEMPTS, RETRIEVAL_TOP_K
from src.knowledge_base.dense_index import DenseIndex
from src.knowledge_base.evidence_store import EvidenceStore, MappingEvidenceStore
from src.knowledge_base.lexical_index import LexicalIndex
from src.knowledge_base.metadata_store import passage_map
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.lexical_retriever import LexicalRetriever
from src.retrieval.normalizer import normalize_fused_evidence
from src.schemas.critic_output import CriticInput, CriticOutput
from src.schemas.query import QueryUnderstanding


@dataclass
class RetrievalTrace:
    query_text: str
    dense_results: list
    lexical_results: list
    fused_results: list
    evidence: list


@dataclass
class PipelineResult:
    query: QueryUnderstanding
    traces: list[RetrievalTrace]
    critic_outputs: list[CriticOutput]
    final_decision: str
    answer: str | None
    abstention_reason: str | None


class CriticPipeline:
    def __init__(
        self,
        dense_retriever: DenseRetriever | None = None,
        lexical_retriever: LexicalRetriever | None = None,
        critic: EvidenceCritic | None = None,
        repair_agent: QueryRepairAgent | None = None,
        answer_generator: AnswerGenerator | None = None,
        evidence_store: EvidenceStore | None = None,
        max_repair_attempts: int = MAX_REPAIR_ATTEMPTS,
        top_k: int = RETRIEVAL_TOP_K,
        fused_top_k: int = FUSED_TOP_K,
    ) -> None:
        self.dense_retriever = dense_retriever or DenseRetriever()
        self.lexical_retriever = lexical_retriever or LexicalRetriever()
        if critic is None:
            from src.config import GROQ_API_KEY

            critic = EvidenceCritic(GroqJSONClient() if GROQ_API_KEY else None)
        self.critic = critic
        self.repair_agent = repair_agent or QueryRepairAgent()
        self.answer_generator = answer_generator or AnswerGenerator()
        self.evidence_store = evidence_store or MappingEvidenceStore(passage_map())
        self.max_repair_attempts = max_repair_attempts
        self.top_k = top_k
        self.fused_top_k = fused_top_k

    def run(self, query_text: str) -> PipelineResult:
        query = understand_query(query_text)
        traces = []
        critic_outputs = []
        current_query = query.normalized_query

        for attempt in range(self.max_repair_attempts + 1):
            trace = self._retrieve(current_query, query)
            traces.append(trace)
            critic_input = CriticInput(query=query, evidence=trace.evidence)
            critic_output = self.critic.evaluate(critic_input)
            critic_outputs.append(critic_output)
            if critic_output.decision == "ACCEPT":
                answer = self.answer_generator.generate(query, trace.evidence, critic_output)
                return PipelineResult(query, traces, critic_outputs, "ACCEPT", answer, None)
            attempts_left = attempt < self.max_repair_attempts
            repairable_reject = (
                critic_output.decision == "REJECT"
                and query.intent != "out_of_scope_information_request"
                and bool(critic_output.repair_instruction.strip())
            )
            if not attempts_left or (critic_output.decision == "REJECT" and not repairable_reject):
                reason = critic_output.justification if critic_output.decision == "REJECT" else "Evidence remained insufficient after the maximum number of repair attempts."
                return PipelineResult(query, traces, critic_outputs, critic_output.decision, None, reason)
            current_query = self.repair_agent.generate_repair_query(query, critic_output, attempt + 1)

        raise RuntimeError("Unreachable pipeline state")

    def _retrieval_text(self, query: QueryUnderstanding, text: str) -> str:
        scheme_name = query.scheme_name or ""
        return f"{text} {scheme_name}".strip() if scheme_name and scheme_name.lower() not in text.lower() else text

    def _retrieve(self, query_text: str, query: QueryUnderstanding) -> RetrievalTrace:
        retrieval_text = self._retrieval_text(query, query_text)
        dense_results = self.dense_retriever.retrieve(retrieval_text)
        lexical_results = self.lexical_retriever.retrieve(retrieval_text)
        fused_results = reciprocal_rank_fusion(dense_results, lexical_results, top_k=self.fused_top_k)
        passages = self.evidence_store.get_passages([item.passage_id for item in fused_results])
        fused_results = [item for item in fused_results if item.passage_id in passages]
        evidence = normalize_fused_evidence(passages, fused_results)
        return RetrievalTrace(retrieval_text, dense_results, lexical_results, fused_results, evidence)

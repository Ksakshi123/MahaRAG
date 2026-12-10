import json
from typing import Protocol

from src.schemas.critic_output import CriticOutput
from src.schemas.evidence import NormalizedEvidence
from src.schemas.query import QueryUnderstanding


class TextClient(Protocol):
    def complete_text(self, system_prompt: str, user_prompt: str) -> str: ...


LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "mr": "Marathi"}
ANSWER_TITLES = {"en": "Answer", "hi": "उत्तर", "mr": "उत्तर"}
INSUFFICIENT_ANSWERS = {
    "en": "The available evidence does not establish enough information to answer the query.",
    "hi": "उपलब्ध साक्ष्य से क्वेरी का उत्तर देने के लिए पर्याप्त जानकारी स्थापित नहीं होती।",
    "mr": "उपलब्ध पुराव्यांमधून प्रश्नाचे उत्तर देण्यासाठी पुरेशी माहिती स्थापित होत नाही.",
}
SLOT_LABELS = {
    "en": {
        "eligibility": "Eligibility", "financial_assistance": "Financial assistance", "benefit_amount": "Benefit amount",
        "coverage": "Coverage", "premium": "Premium", "interest": "Interest rate", "credit_limit": "Credit limit",
        "risks": "Risks and losses", "application_process": "Application process", "beneficiaries": "Beneficiaries",
        "objective": "Objective", "funding_pattern": "Funding pattern", "infrastructure": "Infrastructure",
        "pedagogy": "Pedagogy", "nutrition": "Nutrition", "meal": "Meal", "monitoring": "Monitoring",
        "solar_energy": "Solar energy", "market_access": "Market access", "soil_health": "Soil health",
        "school": "School", "general_information": "General information",
    },
    "hi": {
        "eligibility": "पात्रता", "financial_assistance": "वित्तीय सहायता", "benefit_amount": "लाभ राशि",
        "coverage": "कवरेज", "premium": "प्रीमियम", "interest": "ब्याज दर", "credit_limit": "ऋण सीमा",
        "risks": "जोखिम और नुकसान", "application_process": "आवेदन प्रक्रिया", "beneficiaries": "लाभार्थी",
        "objective": "उद्देश्य", "funding_pattern": "वित्तपोषण पैटर्न", "infrastructure": "बुनियादी ढांचा",
        "pedagogy": "शिक्षण पद्धति", "nutrition": "पोषण", "meal": "भोजन", "monitoring": "निगरानी",
        "solar_energy": "सौर ऊर्जा", "market_access": "बाजार पहुंच", "soil_health": "मिट्टी स्वास्थ्य",
        "school": "विद्यालय", "general_information": "सामान्य जानकारी",
    },
    "mr": {
        "eligibility": "पात्रता", "financial_assistance": "आर्थिक मदत", "benefit_amount": "लाभ रक्कम",
        "coverage": "कव्हरेज", "premium": "प्रीमियम", "interest": "व्याज दर", "credit_limit": "कर्ज मर्यादा",
        "risks": "जोखीम आणि नुकसान", "application_process": "अर्ज प्रक्रिया", "beneficiaries": "लाभार्थी",
        "objective": "उद्देश्य", "funding_pattern": "निधी पद्धत", "infrastructure": "पायाभूत सुविधा",
        "pedagogy": "शिक्षण पद्धत", "nutrition": "पोषण", "meal": "जेवण", "monitoring": "निरीक्षण",
        "solar_energy": "सौर ऊर्जा", "market_access": "बाजार पोहोच", "soil_health": "मृदा आरोग्य",
        "school": "विद्यालय", "general_information": "सामान्य माहिती",
    },
}


def _language(query: QueryUnderstanding) -> str:
    return query.detected_language if query.detected_language in LANGUAGE_NAMES else "en"


def _slot_label(slot: str, language: str) -> str:
    return SLOT_LABELS.get(language, SLOT_LABELS["en"]).get(slot, slot.replace("_", " ").title())


def _excerpt(text: str, limit: int = 320) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "…"


def _citation(evidence_item: NormalizedEvidence) -> str:
    parts = [evidence_item.evidence_id, evidence_item.passage_id, evidence_item.source_name]
    if evidence_item.source_url:
        parts.append(evidence_item.source_url)
    return " · ".join(part for part in parts if part)


class AnswerGenerator:
    def __init__(self, client: TextClient | None = None) -> None:
        self.client = client

    def generate(self, query: QueryUnderstanding, evidence: list[NormalizedEvidence], critic_output: CriticOutput) -> str:
        if critic_output.decision != "ACCEPT":
            raise ValueError("Answer generation is only allowed after the Critic returns ACCEPT")
        if not critic_output.supported_information:
            return INSUFFICIENT_ANSWERS[_language(query)]
        if self.client is not None:
            try:
                return self._llm_answer(query, evidence, critic_output)
            except Exception:
                pass
        return self._template_answer(query, evidence, critic_output)

    def _llm_answer(self, query: QueryUnderstanding, evidence: list[NormalizedEvidence], critic_output: CriticOutput) -> str:
        language = _language(query)
        language_name = LANGUAGE_NAMES[language]
        cited_ids = []
        for item in critic_output.supported_information:
            for evidence_id in item.evidence_ids:
                if evidence_id not in cited_ids:
                    cited_ids.append(evidence_id)
        cited_evidence = [item for item in evidence if item.evidence_id in cited_ids]
        payload = {
            "query": {
                "original_query": query.original_query,
                "detected_language": query.detected_language,
                "scheme_name": query.scheme_name,
                "required_slots": [slot.name for slot in query.required_slots],
            },
            "supported_information": [item.model_dump() for item in critic_output.supported_information],
            "evidence": [
                {
                    "evidence_id": item.evidence_id,
                    "passage_id": item.passage_id,
                    "scheme_name": item.scheme_name,
                    "source_name": item.source_name,
                    "source_url": item.source_url,
                    "language": item.language,
                    "passage_text": item.passage_text[:1800],
                }
                for item in cited_evidence
            ],
        }
        system_prompt = (
            f"You write final answers for a government-scheme assistant. Answer only in {language_name}. "
            "Use only the supplied accepted evidence. Do not use outside knowledge or invent facts. "
            f"Return structured Markdown in {language_name}: a short direct answer, then one section per requested information slot, then a Sources section listing evidence IDs, passage IDs, source names, and URLs. "
            f"Cite evidence inline as [E001]. Keep it concise and readable. If evidence is insufficient, say so in {language_name}."
        )
        user_prompt = (
            "Write the final answer in " + language_name + " for the following query and accepted evidence. "
            "Preserve the user's language. Use Markdown headings and bullets.\n\n" + json.dumps(payload, ensure_ascii=False, indent=2)
        )
        answer = self.client.complete_text(system_prompt, user_prompt).strip()
        if not answer:
            raise ValueError("Empty answer from LLM")
        return answer

    def _template_answer(self, query: QueryUnderstanding, evidence: list[NormalizedEvidence], critic_output: CriticOutput) -> str:
        language = _language(query)
        lines = [f"## {ANSWER_TITLES[language]}", f"**Query:** {query.original_query}", ""]
        for item in critic_output.supported_information:
            lines.append(f"### {_slot_label(item.slot, language)}")
            if language == "en":
                lines.append(f"- {item.claim}")
            cited = [evidence_item for evidence_id in item.evidence_ids for evidence_item in evidence if evidence_item.evidence_id == evidence_id]
            for evidence_item in cited[:2]:
                lines.append(f"- {_excerpt(evidence_item.passage_text)}")
                lines.append(f"  Sources: {_citation(evidence_item)}")
            lines.append("")
        return "\n".join(lines).strip()

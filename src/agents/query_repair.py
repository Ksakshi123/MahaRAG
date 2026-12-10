from src.agents.answer_generator import SLOT_LABELS
from src.schemas.critic_output import CriticOutput
from src.schemas.query import QueryUnderstanding
from src.utils.locations import aliases_for_state

DEVANAGARI_RANGE = ("\u0900", "\u097f")


def _has_devanagari(text: str) -> bool:
    return any(DEVANAGARI_RANGE[0] <= char <= DEVANAGARI_RANGE[1] for char in text)


class QueryRepairAgent:
    def generate_repair_query(
        self,
        original_query: QueryUnderstanding,
        critic_output: CriticOutput,
        attempt: int,
    ) -> str:
        missing_slots = [item.slot for item in critic_output.missing_information]
        conflicts = [item.topic for item in critic_output.conflicting_evidence]
        scheme = original_query.scheme_name or "the relevant government scheme"
        language = original_query.detected_language
        if language in {"hi", "mr"} and _has_devanagari(original_query.original_query):
            labels = SLOT_LABELS.get(language, SLOT_LABELS["en"])
            terms = [labels.get(slot, slot.replace("_", " ")) for slot in missing_slots]
            parts = [original_query.original_query.strip()]
            devanagari_aliases = [alias for alias in original_query.scheme_aliases if _has_devanagari(alias)]
            scheme_terms = devanagari_aliases or ([scheme] if scheme != "the relevant government scheme" else [])
            for term in scheme_terms:
                if term.lower() not in original_query.original_query.lower():
                    parts.append(term)
            if original_query.detected_state:
                for alias in aliases_for_state(original_query.detected_state):
                    if _has_devanagari(alias) and alias.lower() not in original_query.original_query.lower():
                        parts.append(alias)
            if terms:
                parts.append(" ".join(terms))
            if conflicts:
                parts.append(" ".join(conflicts))
            return " ".join(part for part in parts if part)
        missing = [slot.replace("_", " ") for slot in missing_slots]
        parts = [f"Official {scheme} information"]
        if original_query.detected_state and original_query.detected_state.lower() not in original_query.original_query.lower():
            parts.append(f"in {original_query.detected_state}")
        if missing:
            parts.append("for " + ", ".join(missing))
        if conflicts:
            parts.append("with date- and version-specific evidence to resolve " + ", ".join(conflicts))
        parts.append("from government or regulator sources")
        return " ".join(parts) + "."

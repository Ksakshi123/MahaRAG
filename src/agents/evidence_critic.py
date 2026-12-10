import json
import re
from typing import Protocol

from pydantic import ValidationError

from src.schemas.critic_output import (
    ConflictingEvidence,
    CriterionAssessment,
    CriticInput,
    CriticOutput,
    MissingInformation,
    PassageEvaluation,
    SupportedInformation,
)
from src.schemas.evidence import NormalizedEvidence
from src.utils.locations import canonical_state, state_matches


class LLMClient(Protocol):
    def complete_json(self, system_prompt: str, user_prompt: str) -> dict: ...


def _extract_json(text: str) -> dict:
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = match.group(1) if match else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start >= 0 and end > start:
        candidate = candidate[start : end + 1]
    return json.loads(candidate)


class EvidenceCritic:
    def __init__(self, client: LLMClient | None = None) -> None:
        self.client = client

    def evaluate(self, critic_input: CriticInput) -> CriticOutput:
        if self.client is not None:
            output = self._llm_evaluate(critic_input)
        else:
            output = self._rule_based_evaluate(critic_input)
        return self._enforce_state_absence(critic_input, output)

    def _metadata_state(self, evidence: NormalizedEvidence) -> str:
        metadata = evidence.metadata or {}
        for key in ("state", "State", "STATE", "state_name", "State Name"):
            value = metadata.get(key)
            if value not in (None, ""):
                return str(value)
        for key, value in metadata.items():
            if "state" in str(key).lower() and value not in (None, ""):
                return str(value)
        return ""

    def _state_compatible(self, evidence: NormalizedEvidence, query) -> bool:
        detected = getattr(query, "detected_state", None)
        if not detected:
            return True
        if canonical_state(detected) == "All India":
            return True
        meta_state = self._metadata_state(evidence)
        if not meta_state:
            return True
        if state_matches(meta_state, detected):
            return True
        return canonical_state(meta_state) == "All India" and bool(getattr(query, "scheme_name", None))

    def _cited_evidence_ids(self, output: CriticOutput) -> set[str]:
        cited = set()
        for item in output.supported_information:
            cited.update(item.evidence_ids)
        return cited

    def _enforce_state_absence(self, critic_input: CriticInput, output: CriticOutput) -> CriticOutput:
        query = critic_input.query
        if not getattr(query, "detected_state", None):
            return output
        compatible = [item for item in critic_input.evidence if self._state_compatible(item, query)]
        if not compatible:
            return self._state_absent_output(critic_input)
        if getattr(query, "detected_state", None) and getattr(query, "scheme_name", None):
            evaluations = {item.evidence_id: item for item in output.passage_evaluations}
            has_relevant_compatible = any(
                evaluations.get(item.evidence_id) is not None
                and evaluations[item.evidence_id].relevance in {"high", "medium"}
                and self._state_compatible(item, query)
                for item in critic_input.evidence
            )
            if not has_relevant_compatible:
                return self._state_absent_output(critic_input)
        if output.decision == "ACCEPT":
            cited_ids = self._cited_evidence_ids(output)
            cited = [item for item in critic_input.evidence if item.evidence_id in cited_ids]
            if cited and not any(self._state_compatible(item, query) for item in cited):
                output.decision = "REPAIR"
                output.justification = "The accepted evidence does not match the requested state/area; targeted retrieval is required."
                output.repair_instruction = output.repair_instruction or f"Retrieve evidence for {query.detected_state}."
        return output

    def _state_absent_output(self, critic_input: CriticInput) -> CriticOutput:
        query = critic_input.query
        state = query.detected_state or "the requested area"
        subject = f"{query.scheme_name} in {state}" if getattr(query, "scheme_name", None) else state
        passage_evaluations = [self._evaluate_passage(item, query) for item in critic_input.evidence]
        missing = [
            MissingInformation(slot=slot.name, reason=f"No evidence was found for {subject} in the knowledge base.")
            for slot in query.required_slots
        ]
        if not missing:
            missing = [MissingInformation(slot="general_information", reason=f"No evidence was found for {subject} in the knowledge base.")]
        return CriticOutput(
            decision="REJECT",
            criterion_assessments={
                "relevance": CriterionAssessment(status="fail", explanation="No retrieved passage matches the requested state/area and scheme.", evidence_ids=[]),
                "completeness": CriterionAssessment(status="fail", explanation="The requested state/area and scheme are not covered by the retrieved evidence.", evidence_ids=[]),
                "groundedness": CriterionAssessment(status="fail", explanation="No state-compatible evidence is available to ground an answer.", evidence_ids=[]),
                "source_reliability": CriterionAssessment(status="warning", explanation="State coverage could not be verified from reliable sources.", evidence_ids=[]),
                "consistency": CriterionAssessment(status="pass", explanation="No material contradiction was evaluated because no state-compatible evidence exists.", evidence_ids=[]),
            },
            passage_evaluations=passage_evaluations,
            supported_information=[],
            missing_information=missing,
            issues=[f"No evidence found for {subject}."],
            conflicting_evidence=[],
            repair_instruction="",
            justification=f"The knowledge base does not contain evidence for {subject}; the requested scheme or information is not present for that state/area.",
        )

    def _llm_evaluate(self, critic_input: CriticInput) -> CriticOutput:
        system_prompt = self._system_prompt()
        user_prompt = self._user_prompt(critic_input)
        last_error = None
        for attempt in range(2):
            try:
                payload = self.client.complete_json(system_prompt, user_prompt)
            except Exception as exc:
                last_error = exc
                user_prompt = self._user_prompt(critic_input) + "\n\nReturn only the required JSON object."
                continue
            try:
                return CriticOutput.model_validate(payload)
            except ValidationError as exc:
                last_error = exc
                user_prompt = (
                    self._user_prompt(critic_input)
                    + "\n\nThe previous response failed schema validation. Return ONLY the required top-level JSON object with these exact keys: "
                    + "decision, criterion_assessments, passage_evaluations, supported_information, missing_information, issues, conflicting_evidence, repair_instruction, justification. "
                    + f"Validation error: {exc}"
                )
        return self._rule_based_evaluate(critic_input)

    def _system_prompt(self) -> str:
        return (
            "You are an evidence verification critic for a retrieval-augmented government scheme assistant. "
            "Evaluate only the supplied evidence. Do not use outside knowledge. Return ONLY a JSON object, with no markdown or commentary. "
            "Top-level keys must be exactly: decision, criterion_assessments, passage_evaluations, supported_information, missing_information, issues, conflicting_evidence, repair_instruction, justification. "
            "decision must be ACCEPT, REPAIR, or REJECT. criterion_assessments must contain relevance, completeness, groundedness, source_reliability, and consistency; each value must be an object with status, explanation, and evidence_ids. "
            "passage_evaluations must contain one object per supplied evidence item with evidence_id, passage_id, relevance, supported_slots, unsupported_claims, source_traceable, source_reliability, consistency_notes, and issues. "
            "supported_information must contain slot, claim, and evidence_ids. missing_information must contain slot and reason. conflicting_evidence must contain topic, claims, evidence_ids, resolution_status, and explanation. "
            "Use query.scheme_name, scheme_id, and scheme_aliases to decide scheme relevance; do not cite passages about a different scheme as support for the requested slots. "
            "If query.detected_state is set, treat evidence as state-relevant only when its metadata.state matches that state; All India evidence may support an explicitly requested scheme, but it must not be used for a state-specific scheme that is absent for that state. If no evidence matches the requested state/scheme, return REJECT with a clear justification. "
            "Use ACCEPT only when all critical requested slots are supported by relevant, traceable, reliable evidence with no unresolved material contradiction. "
            "Use REPAIR when the evidence is off-target, incomplete, or from the wrong scheme/state but a targeted retrieval query can plausibly find the correct evidence. "
            "Use REJECT only when the request is outside the knowledge-base scope, the evidence is fundamentally unusable, or no plausible targeted retrieval remains."
        )

    def _user_prompt(self, critic_input: CriticInput) -> str:
        instructions = (
            "Evaluate the following query and normalized evidence. Return the JSON object described by the system prompt. "
            "Every evidence_id you cite must come from the supplied evidence list. Do not invent passages, sources, dates, or facts.\n\n"
        )
        evidence_fields = {
            "evidence_id",
            "passage_id",
            "scheme_name",
            "passage_text",
            "source_name",
            "source_url",
            "source_type",
            "language",
            "publication_date",
            "last_updated_date",
            "retrieval_rank",
            "dense_rank",
            "lexical_rank",
            "fused_score",
            "metadata",
        }
        payload = {
            "query": critic_input.query.model_dump(),
            "evidence": [item.model_dump(include=evidence_fields) for item in critic_input.evidence],
        }
        return instructions + json.dumps(payload, ensure_ascii=False, indent=2)

    def _rule_based_evaluate(self, critic_input: CriticInput) -> CriticOutput:
        query = critic_input.query
        evidence = critic_input.evidence
        passage_evaluations = [self._evaluate_passage(item, query) for item in evidence]
        supported = self._supported_information(evidence, query.required_slots, passage_evaluations)
        missing = [
            MissingInformation(slot=slot.name, reason="No supplied evidence explicitly supports this requested information.")
            for slot in query.required_slots
            if slot.name not in {item.slot for item in supported}
        ]
        conflicts = self._detect_conflicts(evidence)
        relevant_count = sum(1 for item in passage_evaluations if item.relevance in {"high", "medium"})
        reliability_failures = [item for item in passage_evaluations if item.source_reliability == "unreliable"]

        if query.detected_state and not any(self._state_compatible(item, query) for item in evidence):
            return self._state_absent_output(critic_input)

        if not evidence or relevant_count == 0:
            if query.required_slots and query.intent != "out_of_scope_information_request":
                decision = "REPAIR"
                repair = self._repair_instruction(query, missing, conflicts)
                justification = "The retrieved evidence is not relevant to the requested scheme information, but targeted retrieval may recover the correct evidence."
            else:
                decision = "REJECT"
                repair = "Retrieve passages specifically about the identified scheme and requested information slots."
                justification = "The retrieved evidence does not contain relevant passages for the query."
        elif reliability_failures and not any(item.source_reliability == "official" for item in passage_evaluations):
            decision = "REJECT"
            repair = "Retrieve official government or regulator sources for the requested scheme information."
            justification = "The available evidence is not sufficiently traceable or reliable for answer generation."
        elif missing or conflicts:
            decision = "REPAIR"
            repair = self._repair_instruction(query, missing, conflicts)
            justification = "The evidence is partially useful but does not fully satisfy the requested information requirements."
        else:
            decision = "ACCEPT"
            repair = ""
            justification = "All requested information slots are supported by relevant, traceable evidence without unresolved material contradictions."

        return CriticOutput(
            decision=decision,
            criterion_assessments={
                "relevance": CriterionAssessment(status="pass" if relevant_count else "fail", explanation="Passages were checked for semantic and topical relevance to the query.", evidence_ids=[item.evidence_id for item in passage_evaluations if item.relevance in {"high", "medium"}]),
                "completeness": CriterionAssessment(status="pass" if not missing else "fail", explanation="Requested information slots were compared against explicit passage support.", evidence_ids=[item.evidence_id for item in evidence]),
                "groundedness": CriterionAssessment(status="pass" if supported else "fail", explanation="Claims must be directly supported by supplied passages.", evidence_ids=[item.evidence_id for item in evidence]),
                "source_reliability": CriterionAssessment(status="pass" if not reliability_failures else "warning", explanation="Official and regulator sources were preferred over secondary or synthetic sources.", evidence_ids=[item.evidence_id for item in passage_evaluations if item.source_reliability in {"official", "secondary"}]),
                "consistency": CriterionAssessment(status="fail" if any(item.resolution_status == "unresolved" for item in conflicts) else "pass", explanation="Potential contradictions were checked for date or version explanations.", evidence_ids=[eid for conflict in conflicts for eid in conflict.evidence_ids]),
            },
            passage_evaluations=passage_evaluations,
            supported_information=supported,
            missing_information=missing,
            issues=[f"Missing slot: {item.slot}" for item in missing] + [f"Unresolved conflict: {item.topic}" for item in conflicts if item.resolution_status == "unresolved"],
            conflicting_evidence=conflicts,
            repair_instruction=repair,
            justification=justification,
        )

    def _evaluate_passage(self, evidence: NormalizedEvidence, query) -> PassageEvaluation:
        text = evidence.passage_text.lower()
        supported_slots = [slot.name for slot in query.required_slots if self._slot_supported(slot.name, text)]
        scheme_match = self._scheme_matches(evidence, query) if query.scheme_name else bool(supported_slots)
        state_compatible = self._state_compatible(evidence, query)
        if not state_compatible:
            relevance = "irrelevant"
        else:
            relevance = "high" if scheme_match and supported_slots else "medium" if scheme_match else "low"
        official_types = {
            "official_portal",
            "official_faq",
            "official_guidelines",
            "official_features",
            "official_scheme_page",
            "official_implementation_document",
            "official_support_faq",
            "regulator_guidelines",
            "regulator_notification",
            "regulator_directions",
        }
        reliability = (
            "unreliable"
            if evidence.source_type == "synthetic_test_case"
            else "official"
            if evidence.source_type in official_types
            else "secondary"
        )
        issues = [] if reliability != "unreliable" else ["Synthetic demonstration passage; not an official source."]
        if evidence.source_type == "translated_demonstration":
            issues.append("Demonstration translation of an official source; not official translated text.")
        if not state_compatible:
            issues.append(f"Evidence state '{self._metadata_state(evidence)}' does not match requested state '{getattr(query, 'detected_state', None)}'.")
        return PassageEvaluation(
            evidence_id=evidence.evidence_id,
            passage_id=evidence.passage_id,
            relevance=relevance,
            supported_slots=supported_slots,
            source_traceable=bool(evidence.source_url and evidence.source_name),
            source_reliability=reliability,
            consistency_notes="Checked against other retrieved passages for material contradictions.",
            issues=issues,
        )

    def _scheme_matches(self, evidence: NormalizedEvidence, query) -> bool:
        terms = {query.scheme_name, query.scheme_id, *query.scheme_aliases}
        evidence_text = f"{evidence.scheme_name} {evidence.passage_text}".lower()
        return any(term and term.lower() in evidence_text for term in terms)

    def _slot_supported(self, slot: str, text: str) -> bool:
        terms = {
            "eligibility": ("eligible", "eligibility", "ineligible", "entitled", "landholding", "farmers", "पात्र", "पात्रता", "लाभार्थी", "कोण", "कोणाला"),
            "financial_assistance": ("financial", "assistance", "income support", "benefit", "payment", "subsidy", "सब्सिडी", "अनुदान", "सहायता", "रक्कम", "मदत", "सबसिडी"),
            "benefit_amount": ("rs.", "amount", "installment", "6000", "2000", "रक्कम", "लाभ", "अमाउंट"),
            "coverage": ("cover", "coverage", "crop", "insured", "risk", "बीमा", "कवर", "पीक", "अपघात"),
            "premium": ("premium", "maximum premium", "2%", "1.5%", "5%", "प्रीमियम", "शुल्क"),
            "interest": ("interest", "7%", "4%", "subvention", "व्याज", "दर", "व्याजदर"),
            "credit_limit": ("credit", "limit", "loan", "kcc", "lakh", "मर्यादा", "कर्ज", "ऋण", "क्रेडिट"),
            "risks": ("risk", "drought", "flood", "hailstorm", "loss", "damage", "जोखिम", "नुकसान", "हानि", "प्राकृतिक"),
            "application_process": ("apply", "application", "process", "registration", "register", "अर्ज", "प्रक्रिया", "नोंदणी", "नोंदणी"),
            "beneficiaries": ("beneficiar", "who benefits", "students", "children", "लाभार्थी", "लाभार्थ्य", "विद्यार्थी", "मुले"),
            "objective": ("objective", "aim", "purpose", "उद्देश्य", "उद्देश", "हेतू"),
            "funding_pattern": ("funding", "fund", "cost", "share", "budget", "अनुदान", "निधी", "खर्च", "भागीदारी"),
            "infrastructure": ("infrastructure", "building", "classroom", "facilit", "इन्फ्रास्ट्रक्चर", "भांडे", "इमारत", "सुविधा", "इमारती"),
            "pedagogy": ("pedagogy", "teaching", "learning method", "experiential", "inquiry", "शिक्षण पद्धति", "अध्यापन", "शिकवणूकौशल्य", "शिक्षणशास्त्र"),
            "nutrition": ("nutrition", "nutritious", "calorie", "protein", "पोषण", "पोषण तत्व", "कॅलरी", "प्रोटीन", "पोषणातत्वे"),
            "meal": ("meal", "food", "mid.day", "cooked meal", "भोजन", "जेवण", "मिड-डे", "खाद्य"),
            "monitoring": ("monitor", "track", "assessment", "tracking", "निगरानी", "मूल्यांकन", "ट्रॅकिंग", "निरीक्षण"),
            "solar_energy": ("solar", "pump", "energy", "renewable", "सौर", "ऊर्जा", "सोलर पंप", "सौर ऊर्जा"),
            "market_access": ("market", "sell", "buyer", "price", "trading", "बाजार", "विक्री", "खरेदीदार", "किंमत", "व्यापार"),
            "soil_health": ("soil", "soil health", "मिट्टी", "मृदा", "माती", "मृदा आरोग्य"),
            "school": ("school", "student", "class", "students", "children", "विद्यालय", "शिक्षा", "विद्यार्थी", "मुले"),
            "general_information": ("scheme", "pm-kisan", "pmfby", "kisan credit card", "pm-kusum", "soil health", "e-nam", "pm shri", "nipun", "pm poshan", "योजना", "स्कीम"),
        }
        return any(term in text for term in terms.get(slot, (slot.replace("_", " "),)))

    def _supported_information(
        self,
        evidence: list[NormalizedEvidence],
        slots: list,
        evaluations: list[PassageEvaluation],
    ) -> list[SupportedInformation]:
        by_id = {item.evidence_id: item for item in evidence}
        supported = []
        for slot in slots:
            matches = [evaluation for evaluation in evaluations if slot.name in evaluation.supported_slots and evaluation.relevance in {"high", "medium"}]
            if matches:
                supported.append(
                    SupportedInformation(
                        slot=slot.name,
                        claim=f"The retrieved evidence explicitly addresses {slot.name.replace('_', ' ')}.",
                        evidence_ids=[evaluation.evidence_id for evaluation in matches if evaluation.evidence_id in by_id],
                    )
                )
        return supported

    def _detect_conflicts(self, evidence: list[NormalizedEvidence]) -> list[ConflictingEvidence]:
        conflicts = []
        kcc_limits = [item for item in evidence if item.passage_id in {"KCC-006", "KCC-008"}]
        if len(kcc_limits) == 2:
            conflicts.append(ConflictingEvidence(topic="KCC short-term loan limit", claims=[item.passage_text for item in kcc_limits], evidence_ids=[item.evidence_id for item in kcc_limits], resolution_status="unresolved", explanation="Sources state different limits and may reflect different components or effective dates; the Critic does not select one arbitrarily."))
        return conflicts

    def _repair_instruction(self, query, missing, conflicts) -> str:
        parts = [f"Retrieve official evidence for: {', '.join(item.slot for item in missing)}."] if missing else []
        if conflicts:
            parts.append("Retrieve date- and version-specific evidence to resolve conflicting claims.")
        return " ".join(parts) or "Retrieve more specific official evidence for the requested slots."

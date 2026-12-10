import re

from src.knowledge_base.loader import load_schemes
from src.schemas.query import InformationSlot, QueryUnderstanding
from src.utils.language import detect_language
from src.utils.locations import detect_state

SLOT_PATTERNS = {
    "eligibility": r"eligib|who can|entitled|पात्रता|पात्र|लाभार्थी|कोण|कोणाला|कोणते",
    "financial_assistance": r"financial assistance|assistance|subsidy|amount|payment|सब्सिडी|अनुदान|सहायता|रक्कम|मदत|सबसिडी",
    "benefit_amount": r"benefit|amount|installment|payment|रक्कम|लाभ",
    "coverage": r"cover|coverage|crop insurance|बीमा|कवर|पीक",
    "premium": r"premium|शुल्क|प्रीमियम",
    "interest": r"interest|rate|व्याज|दर|व्याजदर",
    "credit_limit": r"credit limit|loan limit|credit|limit|loan|मर्यादा|कर्ज|ऋण",
    "risks": r"risk|damage|loss|प्राकृतिक|जोखिम|नुकसान|हानि",
    "application_process": r"how to apply|application process|apply for|registration process|register|online application|अर्ज|प्रक्रिया|नोंदणी|नोंदणी",
    "beneficiaries": r"beneficiar|who benefits|लाभार्थी|लाभार्थ्य",
    "objective": r"objective|aim|purpose|उद्देश्य|उद्देश|हेतू",
    "funding_pattern": r"funding|fund|cost|share|budget|अनुदान|निधी|खर्च|भागीदारी",
    "infrastructure": r"infrastructure|building|classroom|facilit|इन्फ्रास्ट्रक्चर|भांडे|इमारत|सुविधा",
    "pedagogy": r"pedagogy|teaching|learning method|शिक्षण पद्धति|अध्यापन|शिकवणूकौशल्य",
    "nutrition": r"nutrition|nutritious|calorie|protein|पोषण|पोषण तत्व|कॅलरी|प्रोटीन",
    "meal": r"meal|food|mid.day|cooked meal|भोजन|जेवण|मिड-डे",
    "monitoring": r"monitor|track|assessment|निगरानी|मूल्यांकन|ट्रॅकिंग",
    "solar_energy": r"solar|pump|energy|सौर|ऊर्जा|सोलर पंप",
    "market_access": r"market|sell|buyer|price|बाजार|विक्री|खरेदीदार|किंमत",
    "soil_health": r"soil|soil health|मिट्टी|मृदा|माती",
    "school": r"school|student|class|विद्यालय|शिक्षा|विद्यार्थी",
}


SCHEME_CUES = ("scheme", "yojana", "योजना", "sarkari", "government", "सारकारी", "सरकारी")
DOMAIN_SLOTS = {
    "eligibility",
    "financial_assistance",
    "benefit_amount",
    "coverage",
    "premium",
    "interest",
    "credit_limit",
    "risks",
    "application_process",
    "beneficiaries",
    "objective",
    "funding_pattern",
    "infrastructure",
    "pedagogy",
    "nutrition",
    "meal",
    "monitoring",
    "solar_energy",
    "market_access",
    "soil_health",
}


def understand_query(query: str) -> QueryUnderstanding:
    language = detect_language(query)
    detected_state = detect_state(query)
    scheme = None
    scheme_id = None
    scheme_aliases = []
    lowered = query.lower()
    for candidate in load_schemes():
        if candidate.name.lower() in lowered or any(alias.lower() in lowered for alias in candidate.aliases):
            scheme = candidate.name
            scheme_id = candidate.scheme_id
            scheme_aliases = candidate.aliases
            break
    slots = [
        InformationSlot(name=name, description=name.replace("_", " "))
        for name, pattern in SLOT_PATTERNS.items()
        if re.search(pattern, query, flags=re.IGNORECASE)
    ]
    has_scheme_context = (
        scheme is not None
        or any(cue in lowered for cue in SCHEME_CUES)
        or any(slot.name in DOMAIN_SLOTS for slot in slots)
    )
    if not has_scheme_context:
        slots = []
        intent = "out_of_scope_information_request"
    elif not slots:
        slots = [InformationSlot(name="general_information", description="general scheme information")]
        intent = "information_request"
    else:
        intent = "information_request"
    return QueryUnderstanding(
        original_query=query,
        detected_language=language,
        detected_state=detected_state,
        scheme_name=scheme,
        scheme_id=scheme_id,
        scheme_aliases=scheme_aliases,
        intent=intent,
        required_slots=slots,
        normalized_query=query.strip(),
    )

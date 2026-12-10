from pydantic import BaseModel, ConfigDict


class LanguageProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    name: str
    script_ranges: tuple[tuple[int, int], ...]


PROFILES = (
    LanguageProfile(code="hi", name="Hindi", script_ranges=((0x0900, 0x097F),)),
    LanguageProfile(code="mr", name="Marathi", script_ranges=((0x0900, 0x097F),)),
    LanguageProfile(code="en", name="English", script_ranges=()),
)

SHARED_DEVANAGARI_KEYWORDS = ("योजना", "अनुदान", "सब्सिडी", "सबसिडी", "पात्रता", "लाभ", "सहायता", "विद्यार्थी")
HINDI_UNIQUE_KEYWORDS = ("क्या", "कितना", "कौन", "किसान", "छात्र", "है", "के", "की", "में")
MARATHI_UNIQUE_KEYWORDS = ("काय", "किती", "कोण", "शेतकरी", "शाळा", "पाहिजे", "करावे", "आहे", "च्या", "ला")
ENGLISH_KEYWORDS = ("what", "how", "eligibility", "assistance", "scheme", "benefit")


def _score(text: str, keywords: tuple[str, ...], weight: int) -> int:
    return sum(text.count(keyword) * weight for keyword in keywords)


def detect_language(text: str) -> str:
    lowered = text.lower()
    devanagari = any(0x0900 <= ord(char) <= 0x097F for char in text)
    if devanagari:
        shared = _score(text, SHARED_DEVANAGARI_KEYWORDS, 1)
        hindi_score = shared + _score(text, HINDI_UNIQUE_KEYWORDS, 2)
        marathi_score = shared + _score(text, MARATHI_UNIQUE_KEYWORDS, 2)
        return "mr" if marathi_score > hindi_score else "hi"
    if any(keyword in lowered for keyword in ENGLISH_KEYWORDS) or text.isascii():
        return "en"
    return "unknown"

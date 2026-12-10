import re
from functools import lru_cache

STATE_ALIASES = {
    "All India": ("All India", "all india", "pan india", "nationwide", "전국", "संपूर्ण भारत"),
    "Andaman & Nicobar Islands": ("Andaman & Nicobar Islands", "Andaman and Nicobar Islands", "Andaman Nicobar", "andaman", "nicobar", "अंडमान और निकोबार", "अंडमान निकोबार"),
    "Andhra Pradesh": ("Andhra Pradesh", "andhra", "andhra pradesh", "ఆంధ్రప్రదేశ్", "आंध्र प्रदेश"),
    "Arunachal Pradesh": ("Arunachal Pradesh", "arunachal", "अरुणाचल प्रदेश"),
    "Assam": ("Assam", "assam", "অসম", "असम"),
    "Bihar": ("Bihar", "bihar", "बिहार"),
    "Chandigarh": ("Chandigarh", "chandigarh", "चंडीगढ़", "ਚੰਡੀਗੜ੍ਹ"),
    "Chhattisgarh": ("Chhattisgarh", "chhattisgarh", "chattisgarh", "छत्तीसगढ़"),
    "Dadra & Nagar Haveli and Daman & Diu": ("Dadra & Nagar Haveli and Daman & Diu", "Dadra and Nagar Haveli and Daman and Diu", "Dadra Nagar Haveli", "Daman and Diu", "Daman Diu", "दादरा और नगर हवेली", "दमन और दीव", "दादरा नगर हवेली दमन दीव"),
    "Delhi": ("Delhi", "New Delhi", "delhi", "new delhi", "dilli", "दिल्ली", "নতুন দিল্লি"),
    "Goa": ("Goa", "goa", "गोवा", "গোয়া"),
    "Gujarat": ("Gujarat", "gujarat", "गुजरात", "ગુજરાત"),
    "Haryana": ("Haryana", "haryana", "हरियाणा", "ਹਰਿਆਣਾ"),
    "Himachal Pradesh": ("Himachal Pradesh", "himachal", "हिमाचल प्रदेश"),
    "Jammu & Kashmir": ("Jammu & Kashmir", "Jammu and Kashmir", "jammu kashmir", "kashmir", "जम्मू और कश्मीर", "कश्मीर"),
    "Jharkhand": ("Jharkhand", "jharkhand", "jharakhand", "झारखंड", "ঝাড়খণ্ড"),
    "Karnataka": ("Karnataka", "karnataka", "bangalore", "bengaluru", "bangaluru", "कर्नाटक"),
    "Kerala": ("Kerala", "kerala", "kochi", "trivandrum", "thiruvananthapuram", "केरल", " कोईज़कोड"),
    "Ladakh": ("Ladakh", "ladakh", "leh", "लद्दाख", "लद्दाख़"),
    "Lakshadweep": ("Lakshadweep", "lakshadweep", "laccadive", "लक्षद्वीप"),
    "Madhya Pradesh": ("Madhya Pradesh", "madhya pradesh", "indore", "bhopal", "मध्य प्रदेश"),
    "Maharashtra": ("Maharashtra", "maharashtra", "mumbai", "pune", "nagpur", "महाराष्ट्र", "mahārāshtra"),
    "Manipur": ("Manipur", "manipur", "imphal", "मणिपुर", "মণিপুর"),
    "Meghalaya": ("Meghalaya", "meghalaya", "shillong", "मेघालय", "মেঘালয়"),
    "Mizoram": ("Mizoram", "mizoram", "aizawl", "मिज़ोरम", "মিজোরাম"),
    "Nagaland": ("Nagaland", "nagaland", "kohima", "नागालैंड", "নাগাল্যান্ড"),
    "Odisha": ("Odisha", "odisha", "orissa", "bhubaneswar", "ओडिशा", "ଓଡ଼ିଶା"),
    "Puducherry": ("Puducherry", "Pondicherry", "puducherry", "pondicherry", "पुडुचेरी", "पुडुचेरी"),
    "Punjab": ("Punjab", "punjab", "ludhiana", "amritsar", "पंजाब", "ਪੰਜਾਬ"),
    "Rajasthan": ("Rajasthan", "rajasthan", "jaipur", "jodhpur", "राजस्थान"),
    "Sikkim": ("Sikkim", "sikkim", "gangtok", "सिक्किम", "সিক্কিম"),
    "Tamil Nadu": ("Tamil Nadu", "tamil nadu", "tamilnadu", "madras", "chennai", "coimbatore", "तमिलनाडु", "तमिळनाडु", "தமிழ்நாடு"),
    "Telangana": ("Telangana", "telangana", "hyderabad", "telegana", "తెలంగాణ", "तेलंगाना"),
    "Tripura": ("Tripura", "tripura", "agartala", "त्रिपुरा", "ত্রিপুরা"),
    "Uttar Pradesh": ("Uttar Pradesh", "uttar pradesh", "lucknow", "kanpur", "उत्तर प्रदेश"),
    "Uttarakhand": ("Uttarakhand", "uttarakhand", "uttaranchal", "dehradun", "haridwar", "उत्तराखंड", "উত্তরাখণ্ড"),
    "West Bengal": ("West Bengal", "west bengal", "bengal", "kolkata", "पश्चिम बंगाल", "পশ্চিমবঙ্গ"),
}

AREA_TO_STATE = {
    "mumbai": "Maharashtra",
    "pune": "Maharashtra",
    "nagpur": "Maharashtra",
    "thane": "Maharashtra",
    "nashik": "Maharashtra",
    "aurangabad": "Maharashtra",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "bengaluru": "Karnataka",
    "bangalore": "Karnataka",
    "mysuru": "Karnataka",
    "mangaluru": "Karnataka",
    "chennai": "Tamil Nadu",
    "coimbatore": "Tamil Nadu",
    "madurai": "Tamil Nadu",
    "hyderabad": "Telangana",
    "kolkata": "West Bengal",
    "ahmedabad": "Gujarat",
    "surat": "Gujarat",
    "vadodara": "Gujarat",
    "rajkot": "Gujarat",
    "jaipur": "Rajasthan",
    "jodhpur": "Rajasthan",
    "udaipur": "Rajasthan",
    "lucknow": "Uttar Pradesh",
    "kanpur": "Uttar Pradesh",
    "varanasi": "Uttar Pradesh",
    "noida": "Uttar Pradesh",
    "ghaziabad": "Uttar Pradesh",
    "chandigarh": "Chandigarh",
    "kochi": "Kerala",
    "thiruvananthapuram": "Kerala",
    "kozhikode": "Kerala",
    "indore": "Madhya Pradesh",
    "bhopal": "Madhya Pradesh",
    "gwalior": "Madhya Pradesh",
    "raipur": "Chhattisgarh",
    "ranchi": "Jharkhand",
    "dehradun": "Uttarakhand",
    "haridwar": "Uttarakhand",
    "shimla": "Himachal Pradesh",
    "gangtok": "Sikkim",
    "agartala": "Tripura",
    "imphal": "Manipur",
    "aizawl": "Mizoram",
    "kohima": "Nagaland",
    "shillong": "Meghalaya",
    "itanagar": "Arunachal Pradesh",
    "dispur": "Assam",
    "guwahati": "Assam",
    "bhubaneswar": "Odisha",
    "cuttack": "Odisha",
    "patna": "Bihar",
    "gaya": "Bihar",
    "muzaffarpur": "Bihar",
    "srinagar": "Jammu & Kashmir",
    "leh": "Ladakh",
    "port blair": "Andaman & Nicobar Islands",
    "pondicherry": "Puducherry",
    "ludhiana": "Punjab",
    "amritsar": "Punjab",
    "jalandhar": "Punjab",
}


def state_key(text: str) -> str:
    normalized = text.lower().replace("&", " and ")
    normalized = re.sub(r"[^\w]+", " ", normalized)
    return " ".join(normalized.split())


@lru_cache(maxsize=1)
def _alias_entries() -> tuple[tuple[str, str], ...]:
    entries = []
    for canonical, aliases in STATE_ALIASES.items():
        for alias in {canonical, *aliases}:
            entries.append((alias, canonical))
    for area, canonical in AREA_TO_STATE.items():
        entries.append((area, canonical))
    return tuple(sorted(entries, key=lambda item: len(item[0]), reverse=True))


@lru_cache(maxsize=1)
def _alias_to_state() -> dict[str, str]:
    mapping = {}
    for alias, canonical in _alias_entries():
        mapping.setdefault(state_key(alias), canonical)
    return mapping


@lru_cache(maxsize=1)
def _canonical_by_key() -> dict[str, str]:
    return {state_key(canonical): canonical for canonical in STATE_ALIASES}


def canonical_state(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    key = state_key(text)
    if key in _canonical_by_key():
        return _canonical_by_key()[key]
    return _alias_to_state().get(key, text)


def state_matches(left: str | None, right: str | None) -> bool:
    left_canonical = canonical_state(left)
    right_canonical = canonical_state(right)
    if not left_canonical or not right_canonical:
        return False
    return state_key(left_canonical) == state_key(right_canonical)


def _alias_present(alias: str, text: str, lowered: str) -> bool:
    if alias.isascii() and alias.replace(" ", "").isalpha():
        pattern = rf"(?<!\w){re.escape(alias.lower())}(?!\w)"
        return re.search(pattern, lowered) is not None
    if alias.isascii():
        return alias.lower() in lowered
    return alias in text


def detect_state(text: str) -> str | None:
    lowered = text.lower()
    for alias, canonical in _alias_entries():
        if _alias_present(alias, text, lowered):
            return canonical
    return None


def aliases_for_state(state: str | None) -> tuple[str, ...]:
    canonical = canonical_state(state)
    if not canonical:
        return ()
    aliases = STATE_ALIASES.get(canonical, (canonical,))
    return tuple(dict.fromkeys((canonical, *aliases)))

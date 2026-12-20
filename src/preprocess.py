"""Text normalization and token-level language-mix detection for Telugu-English text."""

import re
from typing import Dict, List, Tuple

TELUGU_CHAR_PATTERN = re.compile(r"[\u0C00-\u0C7F]")
LATIN_CHAR_PATTERN = re.compile(r"[A-Za-z]")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
ELONGATION_PATTERN = re.compile(r"(.)\1{2,}")
TRANSLITERATION_VARIANTS = {
    "chaala": "chala",
    "chalaa": "chala",
    "bagundhi": "bagundi",
    "bagundii": "bagundi",
    "bagoledu": "bagoledu",
    "bagoledhu": "bagoledu",
    "undhi": "undi",
    "ledhu": "ledu",
    "leduu": "ledu",
    "endhuku": "enduku",
    "manchidhi": "manchidi",
    "kaadu": "kadu",
    "kaadhu": "kadu",
    "avnu": "avunu",
    "chethha": "chetha",
    "masthu": "mastu",
    "superr": "super",
}
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000027BF"
    "]",
    flags=re.UNICODE,
)


def normalize_text(text: str) -> Tuple[str, List[str]]:
    """Normalize code-mixed text while preserving Telugu script.

    Lowercases English characters, collapses 3+ repeated characters, removes
    URLs and @mentions, and extracts emojis into a separate list.

    Args:
        text: Raw social media text.

    Returns:
        Tuple of (cleaned_text, extracted_emojis).
    """
    extracted_emojis = EMOJI_PATTERN.findall(text)
    cleaned = EMOJI_PATTERN.sub(" ", text)
    cleaned = URL_PATTERN.sub("", cleaned)
    cleaned = MENTION_PATTERN.sub("", cleaned)
    cleaned = ELONGATION_PATTERN.sub(r"\1\1", cleaned)
    cleaned = "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in cleaned)
    cleaned = re.sub(
        r"\b(" + "|".join(re.escape(k) for k in TRANSLITERATION_VARIANTS) + r")\b",
        lambda m: TRANSLITERATION_VARIANTS[m.group(0)],
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, extracted_emojis


def detect_token_language(token: str) -> str:
    """Detect whether a token is Telugu script, Latin script, or other.

    Args:
        token: A single whitespace-separated token.

    Returns:
        One of ``"telugu"``, ``"latin"``, or ``"other"``.
    """
    has_telugu = bool(TELUGU_CHAR_PATTERN.search(token))
    has_latin = bool(LATIN_CHAR_PATTERN.search(token))

    if has_telugu and not has_latin:
        return "telugu"
    if has_latin and not has_telugu:
        return "latin"
    return "other"


def compute_language_mix_ratio(text: str) -> Dict[str, float]:
    """Compute the language-mix ratio for a text sample.

    Classifies each whitespace-separated token as Telugu script, Latin script,
    or other, and returns the proportion of each.

    Args:
        text: Input text sample.

    Returns:
        Dictionary with keys ``"telugu_ratio"``, ``"latin_ratio"``, and
        ``"other_ratio"``. All values are ``0.0`` if the text has no tokens.
    """
    tokens = text.split()
    total = len(tokens)
    if total == 0:
        return {"telugu_ratio": 0.0, "latin_ratio": 0.0, "other_ratio": 0.0}

    counts = {"telugu": 0, "latin": 0, "other": 0}
    for token in tokens:
        lang = detect_token_language(token)
        counts[lang] += 1

    return {
        "telugu_ratio": counts["telugu"] / total,
        "latin_ratio": counts["latin"] / total,
        "other_ratio": counts["other"] / total,
    }


def build_model_input(text: str) -> str:
    """Return normalized text with extracted emojis appended as explicit tokens."""
    cleaned, emojis = normalize_text(text)
    if emojis:
        return f"{cleaned} {' '.join(emojis)}".strip()
    return cleaned

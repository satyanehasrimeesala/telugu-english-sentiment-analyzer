"""Text normalization and token-level language-mix detection for Telugu-English text."""

import re
from typing import Dict, List, Tuple

TELUGU_CHAR_PATTERN = re.compile(r"[\u0C00-\u0C7F]")
LATIN_CHAR_PATTERN = re.compile(r"[A-Za-z]")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")


def normalize_text(text: str) -> Tuple[str, List[str]]:
    """Normalize code-mixed text while preserving Telugu script.

    Lowercases English characters, removes URLs and @mentions, and extracts
    emojis into a separate list.

    Args:
        text: Raw social media text.

    Returns:
        Tuple of (cleaned_text, extracted_emojis).
    """
    # TODO: Implement emoji extraction into a separate feature and full normalization.
    cleaned = URL_PATTERN.sub("", text)
    cleaned = MENTION_PATTERN.sub("", cleaned)
    cleaned = "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    extracted_emojis: List[str] = []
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

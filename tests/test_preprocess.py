"""Unit tests for src/preprocess.py."""

import pytest

from src.preprocess import compute_language_mix_ratio, normalize_text


def test_language_mix_ratio_mixed_telugu_and_english() -> None:
    """Mixed Telugu-script and Latin-script tokens produce proportional ratios."""
    text = "ఈ movie చాలా super"
    ratios = compute_language_mix_ratio(text)

    assert ratios["telugu_ratio"] == pytest.approx(0.5)
    assert ratios["latin_ratio"] == pytest.approx(0.5)
    assert ratios["other_ratio"] == pytest.approx(0.0)


def test_language_mix_ratio_pure_latin_and_numbers() -> None:
    """Romanized Telugu / English with numeric tokens classifies Latin vs other."""
    text = "Ee movie 100 percent super"
    ratios = compute_language_mix_ratio(text)

    assert ratios["telugu_ratio"] == pytest.approx(0.0)
    assert ratios["latin_ratio"] == pytest.approx(0.8)
    assert ratios["other_ratio"] == pytest.approx(0.2)


def test_language_mix_ratio_empty_text() -> None:
    """Empty or whitespace-only text returns zero ratios."""
    ratios = compute_language_mix_ratio("   ")

    assert ratios == {"telugu_ratio": 0.0, "latin_ratio": 0.0, "other_ratio": 0.0}


def test_normalize_text_extracts_emojis_and_collapses_elongations() -> None:
    """normalize_text extracts emojis, removes URLs/mentions, and collapses elongations."""
    raw = "@user Ee movie bagundiiii 😍🔥 https://example.com"
    cleaned, emojis = normalize_text(raw)

    assert cleaned == "ee movie bagundii"
    assert emojis == ["😍", "🔥"]

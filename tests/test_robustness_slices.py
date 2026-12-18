"""Tiny offline fixtures for deterministic headline and character-noise slices."""

import math
import random

import pytest

from src.data.robustness import headline_only, typo_edits, typo_noise


@pytest.mark.parametrize(
    ("article", "first"),
    [
        ("", ""),
        ("Goal", "Goal"),
        ("No title boundary here", "No title boundary here"),
        ("Markets gained. Oil fell.", "Markets gained."),
        (
            "Dr. J. Smith says U.S. GDP rose 2.5%. More later.",
            "Dr. J. Smith says U.S. GDP rose 2.5%.",
        ),
        ("Exports to the U.S. They rose.", "Exports to the U.S."),
        ("“Who won?” The crowd roared.", "“Who won?”"),
        ('He yelled "Goal!" Then he ran.', 'He yelled "Goal!"'),
        ("News (just in!) More details.", "News (just in!)"),
        ("A surprise?! Really?", "A surprise?!"),
    ],
)
def test_first_sentence(article: str, first: str) -> None:
    assert headline_only(article) == first
    assert headline_only(first) == first


@pytest.mark.parametrize("article", ["", "123 - !", "🔥", "  \n"])
def test_no_letters(article: str) -> None:
    result = typo_edits(article, 1.0, 42)
    assert result.eligible == result.affected == 0
    assert result.text == article


def test_single_letter_and_single_word() -> None:
    for seed in range(16):
        result = typo_edits("É", 1.0, seed)
        assert result.affected == result.substitutions == 1
        assert result.text != "É" and result.text.isupper()
        assert typo_noise("Fresh", 0.0, seed) == "Fresh"
        assert typo_noise("aaaaaa", 1.0, seed)


@pytest.mark.parametrize("rate", [0.01, 0.03, 0.05])
def test_character_budgets_and_seed_isolation(rate: float) -> None:
    # Each article includes enough letters for a swap even at the 1% rate.
    articles = [("Storm hits coastal towns near Cape Verde. " * 8) + f"{i}%" for i in range(24)]
    before = random.getstate()
    results = [typo_edits(t, rate, 42) for t in articles]
    assert results == [typo_edits(t, rate, 42) for t in reversed(articles)][::-1]
    assert any(r.swaps for r in results)
    assert any(r.deletions for r in results)
    assert any(r.substitutions for r in results)
    for text, result in zip(articles, results, strict=True):
        assert result.text == typo_noise(text, rate, 42)
        assert result.text != typo_noise(text, rate, 43)
        assert result.eligible == sum(c.isalpha() for c in text)
        expected = result.eligible * rate
        assert result.affected in {math.floor(expected), math.ceil(expected)}
        assert len(result.text) == len(text) - result.deletions
        assert [c for c in result.text if not c.isalpha()] == [c for c in text if not c.isalpha()]
    assert random.getstate() == before


@pytest.mark.parametrize("rate", [-0.01, 1.5, math.nan, math.inf])
def test_invalid_rate(rate: float) -> None:
    with pytest.raises(ValueError, match="rate"):
        typo_noise("Sample", rate, 42)

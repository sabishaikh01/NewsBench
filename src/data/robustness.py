"""Pure English news text perturbations. No dataset, network or global RNG state."""

from __future__ import annotations

import hashlib
import random
import re
import string
from dataclasses import dataclass

_END = re.compile(r"""[.!?…]+["'”’)\]}]*(?=\s|$)""")
_TITLE = re.compile(
    r"(?<![\w.])(?:[A-Z]|(?i:mr|mrs|ms|dr|prof|sen|rep|gov|gen|rev|capt|st|no|vs))\.$"
)
_ABBREVIATION = re.compile(r"(?<!\w)(?:(?:[A-Za-z]\.){2,}|(?i:inc|ltd|corp|co|jr|sr|etc)\.)$")
_NEW_SENTENCE = re.compile(r"\s+(?:A|An|The|He|She|It|They|We|This|That|These|Those|But|However)\b")


def headline_only(text: str) -> str:
    """Extract the first sentence as a title proxy, retaining terminal punctuation.

    AG News supplies no title boundary. Skip initials, common titles and dotted
    abbreviations. Decimal points have no following whitespace and are ignored.
    """
    for boundary in _END.finditer(text):
        end = boundary.end()
        if boundary.group() == ".":
            prefix = text[:end]
            if _TITLE.search(prefix):
                continue
            if _ABBREVIATION.search(prefix) and not _NEW_SENTENCE.match(text, end):
                continue
        return text[:end].strip()
    return text.strip()


@dataclass(frozen=True)
class TypoResult:
    """Operation counts use original character positions, before any deletions."""

    text: str
    swaps: int
    deletions: int
    substitutions: int
    eligible: int

    @property
    def affected(self) -> int:
        return 2 * self.swaps + self.deletions + self.substitutions


def typo_edits(text: str, rate: float, seed: int) -> TypoResult:
    """Corrupt a seeded fraction of Unicode letters, keeping all other characters.

    Stochastic rounding avoids systematically over- or under-editing short texts.
    Each rate starts with the same random ordering for a given seed and article.
    Adjacent swaps cost two positions and edits never reuse an original position.
    """
    if type(rate) not in (float, int) or not 0 <= rate <= 1:
        raise ValueError("Typo rate must be a fraction between 0 and 1")
    if type(seed) is not int:
        raise ValueError("Typo seed must be an integer")
    positions = [i for i, char in enumerate(text) if char.isalpha()]
    rng = random.Random(hashlib.sha256(f"{seed}\0{text}".encode()).digest())
    budget = int(len(positions) * rate + rng.random())
    if not budget:
        return TypoResult(text, 0, 0, 0, len(positions))

    rng.shuffle(positions)
    chars = list(text)
    used: set[int] = set()
    swaps = deletions = substitutions = 0
    for i in positions:
        remaining = budget - len(used)
        if not remaining:
            break
        if i in used:
            continue
        used.add(i)
        j = i + 1
        if (
            remaining >= 2
            and j < len(text)
            and j not in used
            and text[j].isalpha()
            and text[i] != text[j]
            and rng.randrange(3) == 0
        ):
            chars[i], chars[j] = text[j], text[i]
            used.add(j)
            swaps += 1
        elif deletions + 1 < len(positions) and rng.randrange(2) == 0:
            chars[i] = ""
            deletions += 1
        else:
            alphabet = string.ascii_uppercase if text[i].isupper() else string.ascii_lowercase
            chars[i] = rng.choice(alphabet.replace(text[i], ""))
            substitutions += 1
    return TypoResult("".join(chars), swaps, deletions, substitutions, len(positions))


def typo_noise(text: str, rate: float, seed: int) -> str:
    """Return the perturbed article without its audit counters."""
    return typo_edits(text, rate, seed).text

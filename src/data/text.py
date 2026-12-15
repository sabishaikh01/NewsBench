"""Shared training and serving normalization with no ML dependencies."""

import html
import unicodedata


def clean_text(text: str) -> str:
    """Undo HTML escaping and normalize Unicode and whitespace, preserving case."""
    normalized = unicodedata.normalize("NFKC", html.unescape(text))
    return " ".join(normalized.replace("\\", " ").split())

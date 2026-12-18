"""Linear classifiers over sparse text features or frozen sentence embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

if TYPE_CHECKING:
    from src.models.embeddings import SentenceEncoder


def make_baseline(seed: int, c: float = 4.0, *, encoder: SentenceEncoder | None = None) -> Pipeline:
    """Keep the same logistic solver and split handling for both feature types."""
    clf = LogisticRegression(C=c, max_iter=400, random_state=seed)
    if encoder is not None:
        return Pipeline([("encoder", FunctionTransformer(encoder)), ("clf", clf)])
    vectorizer = TfidfVectorizer(
        sublinear_tf=True, ngram_range=(1, 2), max_features=120000, strip_accents="unicode"
    )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])

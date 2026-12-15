"""Strong sparse linear baseline and shared cross-validation estimator."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def make_baseline(seed: int, c: float = 4.0) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    sublinear_tf=True,
                    ngram_range=(1, 2),
                    max_features=120000,
                    strip_accents="unicode",
                ),
            ),
            ("clf", LogisticRegression(C=c, max_iter=400, random_state=seed)),
        ]
    )

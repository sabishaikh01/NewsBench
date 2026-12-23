"""Minimal TF-IDF inference for the frozen news vocabulary, with no pickle dependency."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from itertools import chain, pairwise
from pathlib import Path

import numpy as np

WORDS = re.compile(r"(?u)\b\w\w+\b")


class SparseEncoder:
    """Replicate the fitted lowercase, Unicode, sublinear unigram/bigram vectorizer."""

    def __init__(self, source: Path) -> None:
        obj = json.loads(source.read_text(encoding="utf-8"))
        self.vocab = {word: i for i, word in enumerate(obj["terms"])}
        self.idf = np.asarray(obj["idf"], dtype=np.float64)
        if self.idf.shape != (len(self.vocab),) or not np.isfinite(self.idf).all():
            raise ValueError("Invalid IDF or vocabulary")

    def _row(self, text: str) -> dict[int, float]:
        norm = unicodedata.normalize("NFKD", text.lower())
        words = WORDS.findall("".join(c for c in norm if not unicodedata.combining(c)))
        terms = chain(words, (a + " " + b for a, b in pairwise(words)))
        counts = Counter(self.vocab[t] for t in terms if t in self.vocab)
        return {i: (1 + math.log(count)) * float(self.idf[i]) for i, count in counts.items()}

    def encode(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        rows = [self._row(text) for text in texts]
        shape = (len(rows), max(1, max(map(len, rows))))
        indices = np.zeros(shape, dtype=np.int64)
        values = np.zeros(shape, dtype=np.float64)
        for j, row in enumerate(rows):
            if row:
                indices[j, : len(row)] = list(row)
                v = np.asarray(list(row.values()))
                values[j, : len(row)] = v / np.linalg.norm(v)
        return {"input_ids": indices, "tfidf": values}

"""Model-native article budgets. Never feed decoded encoder previews back into a tokenizer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from omegaconf import DictConfig
from transformers import AutoTokenizer, BertTokenizerFast, PreTrainedTokenizerBase

from src.inference.sparse import WORDS
from src.models import neural
from src.models.assets import (
    DEBERTA_REVISION,
    DEBERTA_TOKENIZER_SHA,
    MINILM_REVISION,
    QWEN_FILES,
    QWEN_REVISION,
    REVISIONS,
    SPM_SHA,
    VOCAB_SHA,
    assets,
)
from src.models.classical import make_baseline
from src.training.batches import encode
from src.utils.config import LLM_VARIANTS, NEURAL_MODELS, ROOT, digest

# Members share the same tokenizer and length policy in the NewsBench registry.
GROUPS = {
    "baseline": ("baseline",),
    "wordpiece": tuple(model for model in NEURAL_MODELS if model != "deberta"),
    "deberta": ("deberta",),
    "embed_lr": ("embed_lr",),
    "qwen": LLM_VARIANTS,
}


@dataclass(frozen=True)
class Cut:
    """For encoders use the padded IDs and mask. Otherwise text is the model input."""

    text: str
    changed: bool
    input_ids: tuple[int, ...] = ()
    attention_mask: tuple[int, ...] = ()


@lru_cache(maxsize=1)
def _vectorizer_preprocessor() -> Callable[[str], str]:
    return make_baseline(0)["tfidf"].build_preprocessor()


def _words(text: str, limit: int) -> Cut:
    """Count TF-IDF unigrams before vocabulary lookup or bigram construction."""
    preprocess = _vectorizer_preprocessor()
    normalized = preprocess(text)
    tokens = list(WORDS.finditer(normalized))
    if len(tokens) <= limit:
        return Cut(text, False)
    end = tokens[limit - 1].end()
    # Usually the original offset is valid. Compatibility characters can expand.
    prefix = text[:end]
    if preprocess(prefix) != normalized[:end]:
        prefix = normalized[:end]
    return Cut(prefix, True)


def _article(text: str, limit: int, chars: int, tok: PreTrainedTokenizerBase) -> Cut:
    """Cut the Qwen article before prompt_for, never the prompt or demonstrations."""
    article = text[:chars]
    encoded = tok(article, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if len(ids) <= limit:
        return Cut(article, article != text)
    end = encoded["offset_mapping"][limit - 1][1]
    # A UTF-8 character may span several byte tokens. Never emit a partial character.
    while end:
        check = tok.encode(article[:end], add_special_tokens=False)
        if len(check) <= limit and check == ids[: len(check)]:
            break
        end -= 1
    return Cut(article[:end], True)


def _require_local(spec: DictConfig) -> None:
    """Guard the shared asset resolver against automatic network fallback."""
    revision = spec.revision
    files = {"config.json": REVISIONS[revision][0]}
    if revision == QWEN_REVISION:
        files.update(QWEN_FILES)
    elif revision == DEBERTA_REVISION:
        files.update({"spm.model": SPM_SHA, "tokenizer_config.json": DEBERTA_TOKENIZER_SHA})
    else:
        files["vocab.txt"] = VOCAB_SHA
    for name, sha in files.items():
        path = ROOT / ".cache/hf" / revision / name
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"Missing or unverified local tokenizer asset {path}")


@dataclass(frozen=True)
class Truncator:
    """Instantiate once per model group. No weights, inference or global RNG."""

    group: str
    tokenizer: PreTrainedTokenizerBase | None = None
    max_length: int | None = None
    article_chars: int | None = None
    revision: str | None = None

    @classmethod
    def for_model(cls, cfg: DictConfig, model: str) -> Truncator:
        name = "llm_zero" if model == "llm" else model
        group = next((k for k, names in GROUPS.items() if name in names), None)
        if group is None:
            raise ValueError(f"Unsupported tokenizer for {model}")
        if group == "baseline":
            return cls(group)
        if group == "qwen":
            if cfg.llm.revision != QWEN_REVISION:
                raise ValueError("Expected the pinned Qwen tokenizer")
            _require_local(cfg.llm)
            tok = AutoTokenizer.from_pretrained(
                assets(cfg.llm, weights=False), local_files_only=True
            )
            return cls(group, tok, article_chars=cfg.llm.article_chars, revision=QWEN_REVISION)
        if group == "embed_lr":
            if cfg.embed_lr.revision != MINILM_REVISION:
                raise ValueError("Expected the pinned MiniLM tokenizer")
            _require_local(cfg.embed_lr)
            tok = BertTokenizerFast.from_pretrained(
                assets(cfg.embed_lr, weights=False), local_files_only=True, do_lower_case=True
            )
            return cls(group, tok, cfg.embed_lr.max_length, revision=MINILM_REVISION)
        spec = cfg.deberta if group == "deberta" else cfg.bert
        _require_local(spec)
        return cls(group, neural.tokenizer(cfg, name), cfg.train.max_length, revision=spec.revision)

    def effective_limit(self, level: int) -> int:
        if type(level) is not int or level <= 0:
            raise ValueError("Token level must be a positive integer")
        return min(self.max_length, level) if self.max_length is not None else level

    def batch(self, texts: list[str], level: int) -> list[Cut]:
        """Return source-aligned cuts, independent of batch size and text order."""
        limit = self.effective_limit(level)
        if not texts:
            return []
        if self.group == "baseline":
            return [_words(text, limit) for text in texts]
        tok = self.tokenizer
        if tok is None:
            raise ValueError(f"Missing tokenizer for {self.group}")
        if self.group == "qwen":
            if self.article_chars is None:
                raise ValueError("Missing article_chars")
            return [_article(text, limit, self.article_chars, tok) for text in texts]
        if limit <= tok.num_special_tokens_to_add(pair=False):
            raise ValueError("No room for content after encoder special tokens")
        ids, masks = encode(tok, texts, limit)
        # The native tokenizer decides the boundary, even inside a WordPiece.
        lengths = tok(texts, padding=False, truncation=False, return_length=True)["length"]
        cuts = []
        for text, row, mask, length in zip(
            texts, ids.tolist(), masks.tolist(), lengths, strict=True
        ):
            changed = length > limit
            preview = text
            if changed:
                # All current encoders put one special token on either end.
                preview = tok.decode(row[1 : sum(mask) - 1], clean_up_tokenization_spaces=False)
            cuts.append(Cut(preview, changed, tuple(row), tuple(mask)))
        return cuts

    def truncate(self, text: str, level: int) -> Cut:
        return self.batch([text], level)[0]

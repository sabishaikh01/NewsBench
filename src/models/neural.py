"""Text CNN, distillation student and pretrained transformer classifiers."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor, nn
from transformers import (
    BertForSequenceClassification,
    BertTokenizerFast,
    DebertaV2ForSequenceClassification,
    DebertaV2Tokenizer,
    DistilBertForSequenceClassification,
    PreTrainedTokenizerBase,
)

from src.models.assets import (
    DEBERTA_ID,
    DEBERTA_REVISION,
    DISTILBERT_ID,
    DISTILBERT_REVISION,
    assets,
)

_BACKBONES = {
    "deberta": (DEBERTA_ID, DEBERTA_REVISION),
    "distilbert": (DISTILBERT_ID, DISTILBERT_REVISION),
}


class TextCNN(nn.Module):
    """Learn width 3/5/7 phrase filters from scratch, ignoring padding positions."""

    def __init__(self, vocab: int, dropout: float) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, 96, padding_idx=0)
        self.filters = nn.ModuleList([nn.Conv1d(96, 64, k, padding=k // 2) for k in (3, 5, 7)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(192, 4))

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        x = self.emb(input_ids).transpose(1, 2)
        mask = attention_mask.unsqueeze(1).bool()
        feats = [conv(x).relu().masked_fill(~mask, 0).amax(dim=-1) for conv in self.filters]
        return self.head(torch.cat(feats, dim=1))


class Student(nn.Module):
    """Order-independent WordPiece pooling with a compact nonlinear projection."""

    def __init__(self, vocab: int, dropout: float) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, 48, padding_idx=0)
        self.head = nn.Sequential(
            nn.Linear(48, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 4)
        )

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        x = self.emb(input_ids)
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        return self.head((x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1))


def _check_backbone(name: str, spec: DictConfig) -> None:
    if name in _BACKBONES and (spec.id, spec.revision) != _BACKBONES[name]:
        raise ValueError(f"{name} requires the pinned model ID and revision in assets.py")


def tokenizer(cfg: DictConfig, name: str = "bert") -> PreTrainedTokenizerBase:
    """Keep the original WordPiece path for the student, export and BERT models."""
    if name == "deberta":
        _check_backbone(name, cfg.deberta)
        # Native SentencePiece preserves byte fallback for previously unseen characters.
        return DebertaV2Tokenizer.from_pretrained(
            assets(cfg.deberta, weights=False), local_files_only=True
        )
    return BertTokenizerFast.from_pretrained(
        assets(cfg.bert, weights=False), local_files_only=True, do_lower_case=True
    )


def build(name: str, cfg: DictConfig, vocab: int, *, explain: bool = False) -> nn.Module:
    if name == "cnn":
        return TextCNN(vocab, cfg.train.dropout)
    if name == "student":
        return Student(vocab, cfg.train.dropout)
    if name not in ("bert", "lora", "distilbert", "deberta"):
        raise ValueError(name)
    spec = cfg[name]
    _check_backbone(name, spec)
    # Transformers implements DeBERTa-v3 with the v2 architecture and relative attention.
    classifier = {
        "distilbert": DistilBertForSequenceClassification,
        "deberta": DebertaV2ForSequenceClassification,
    }.get(name, BertForSequenceClassification)
    model = classifier.from_pretrained(
        assets(spec),
        local_files_only=True,
        num_labels=4,
        weights_only=True,
        attn_implementation="eager" if explain or name == "deberta" else "sdpa",
    )
    if name in ("lora", "distilbert", "deberta"):
        from peft import LoraConfig, TaskType, get_peft_model

        # Keep all newly initialized layers trainable when PEFT freezes the encoder.
        heads = {
            "lora": ["classifier"],
            "distilbert": ["pre_classifier", "classifier"],
            "deberta": ["pooler", "classifier"],
        }
        adapter = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=spec.rank,
            lora_alpha=spec.alpha,
            target_modules=["query", "value"] if name == "lora" else list(spec.targets),
            modules_to_save=heads[name],
            lora_dropout=0.1,
            bias="none",
        )
        model = get_peft_model(model, adapter)
    if cfg.train.gradient_checkpointing and not explain:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def forward(model: nn.Module, ids: Tensor, mask: Tensor) -> Tensor:
    out = model(input_ids=ids, attention_mask=mask)
    return out if isinstance(out, Tensor) else out.logits

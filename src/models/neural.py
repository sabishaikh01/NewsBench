"""A text CNN, a small distillation student and pretrained BERT classifiers."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor, nn
from transformers import BertForSequenceClassification, BertTokenizerFast

from src.models.assets import assets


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


def tokenizer(cfg: DictConfig) -> BertTokenizerFast:
    return BertTokenizerFast.from_pretrained(
        assets(cfg.bert, weights=False), local_files_only=True, do_lower_case=True
    )


def build(name: str, cfg: DictConfig, vocab: int, *, explain: bool = False) -> nn.Module:
    if name == "cnn":
        return TextCNN(vocab, cfg.train.dropout)
    if name == "student":
        return Student(vocab, cfg.train.dropout)
    if name not in ("bert", "lora"):
        raise ValueError(name)
    model = BertForSequenceClassification.from_pretrained(
        assets(cfg[name]),
        local_files_only=True,
        num_labels=4,
        weights_only=True,
        attn_implementation="eager" if explain else "sdpa",
    )
    if name == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        adapter = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=cfg.lora.rank,
            lora_alpha=cfg.lora.alpha,
            target_modules=["query", "value"],
            modules_to_save=["classifier"],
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

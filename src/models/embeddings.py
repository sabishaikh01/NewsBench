"""Frozen MiniLM sentence features for the logistic regression pipeline."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig
from torch import Tensor
from torch.nn.functional import normalize
from transformers import BertModel, BertTokenizerFast

from src.models.assets import MINILM_ID, MINILM_REVISION, assets
from src.training.batches import encode


def pool(hidden: Tensor, attention_mask: Tensor) -> Tensor:
    """Apply MiniLM's mean pooling over non-padding tokens, then L2 normalization."""
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return normalize(mean, p=2, dim=1)


class SentenceEncoder:
    """Batch raw articles in input order without learning from any split."""

    def __init__(self, spec: DictConfig) -> None:
        if (spec.id, spec.revision) != (MINILM_ID, MINILM_REVISION):
            raise ValueError("embed_lr requires the pinned MiniLM ID and revision in assets.py")
        directory = assets(spec)
        self.tokenizer = BertTokenizerFast.from_pretrained(
            directory, local_files_only=True, do_lower_case=True
        )
        self.model = BertModel.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, add_pooling_layer=False
        )
        self.model.requires_grad_(False).eval()
        self.batch_size = int(spec.batch_size)
        self.max_length = int(spec.max_length)

    @torch.inference_mode()
    def __call__(self, texts: Iterable[str]) -> NDArray[np.float32]:
        """Return one fixed-width CPU vector per article, bounding GPU memory by batch."""
        articles = list(texts)
        vectors: list[Tensor] = []
        device = self.model.device
        for start in range(0, len(articles), self.batch_size):
            batch = articles[start : start + self.batch_size]
            ids, mask = encode(self.tokenizer, batch, self.max_length)
            mask = mask.to(device)
            hidden = self.model(input_ids=ids.to(device), attention_mask=mask).last_hidden_state
            vectors.append(pool(hidden, mask).cpu())
        if not vectors:
            return np.empty((0, self.model.config.hidden_size), dtype=np.float32)
        return torch.cat(vectors).numpy()

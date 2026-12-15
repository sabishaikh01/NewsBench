"""Inspect the final attention layer on a held-out article."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import torch
from omegaconf import DictConfig
from safetensors.torch import load_file

from src.models.neural import build, tokenizer
from src.utils.config import model_dir


@torch.inference_mode()
def explain(cfg: DictConfig, splits: dict[str, pd.DataFrame]) -> Path:
    """Attention is a visualization of internal weights, not causal attribution."""
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    tok = tokenizer(cfg)
    net = build("bert", cfg, len(tok), explain=True).eval()
    net.load_state_dict(load_file(str(model_dir(cfg, "bert") / "best.safetensors")))
    batch = tok(
        splits["test"].text.iloc[0],
        max_length=min(24, cfg.train.max_length),
        truncation=True,
        return_tensors="pt",
    )
    out = net(**batch, output_attentions=True)
    attention = out.attentions[-1][0].mean(0).float().numpy()
    words = tok.convert_ids_to_tokens(batch["input_ids"][0].tolist())
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    im = ax.imshow(attention, cmap="viridis")
    ax.set_xticks(range(len(words)), words, rotation=70, ha="right")
    ax.set_yticks(range(len(words)), words)
    ax.set(
        xlabel="Key token",
        ylabel="Query token",
        title="BERT · final attention layer averaged across heads",
    )
    fig.colorbar(im, ax=ax, label="Attention weight")
    path = Path(cfg.output) / "attention.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

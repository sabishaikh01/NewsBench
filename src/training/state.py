"""EMA weights, atomic snapshots and safe epoch-level recovery."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from safetensors.torch import save_file
from torch import Tensor, nn

from src.utils.config import read_json, save_json


class EMA:
    """Track only trainable weights, leaving frozen pretrained tensors untouched."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.avg = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.avg:
                self.avg[name].lerp_(p.detach(), 1 - self.decay)

    def state_dict(self) -> dict[str, Tensor]:
        return self.avg

    def load_state_dict(self, values: dict[str, Tensor]) -> None:
        for key in self.avg:
            self.avg[key].copy_(values[key])

    @contextmanager
    def applied(self, model: nn.Module) -> Iterator[None]:
        current = {n: p.detach().clone() for n, p in model.named_parameters() if n in self.avg}
        model.load_state_dict(self.avg, strict=False)
        try:
            yield
        finally:
            model.load_state_dict(current, strict=False)


def best_weights(model: nn.Module, path: Path) -> None:
    values = {k: v.detach().contiguous().cpu().clone() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    save_file(values, str(tmp))
    os.replace(tmp, path)


def checkpoint(acc: Accelerator, directory: Path, state: dict[str, Any]) -> None:
    """Publish last.json only after all ranks have persisted their RNG states."""
    root = directory / "checkpoints"
    folder = root / f"epoch-{state['epoch']}"
    acc.save_state(str(folder), safe_serialization=False)
    acc.wait_for_everyone()
    if acc.is_main_process:
        save_json(root / "last.json", state)
        old = root / f"epoch-{state['epoch'] - 1}"
        if old.is_dir():
            shutil.rmtree(old)
    acc.wait_for_everyone()


def restore(acc: Accelerator, directory: Path, signature: str) -> dict[str, Any]:
    root = directory / "checkpoints"
    state = read_json(root / "last.json")
    if state["signature"] != signature:
        raise ValueError("Resume requires the same data, model, world size and training config")
    acc.load_state(str(root / f"epoch-{state['epoch']}"))
    return state

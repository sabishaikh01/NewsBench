"""Exercise the DistilBERT LoRA path with a tiny local backbone and no downloads."""

from pathlib import Path

import pytest
import torch
from omegaconf import DictConfig
from safetensors.torch import load_file
from transformers import DistilBertConfig, DistilBertModel

from src.cli import parser
from src.models import neural
from src.training.engine import signature
from src.training.state import best_weights
from src.utils.config import MODELS, config, save_json


def test_distilbert_smoke_config() -> None:
    args = parser().parse_args(["train", "--smoke", "--model", "distilbert"])
    assert args.model == "distilbert" and args.model in MODELS
    cfg = config(args.smoke)
    assert (cfg.distilbert.rank, cfg.distilbert.alpha) == (4, 8)
    assert set(cfg.distilbert.targets) == {"q_lin", "v_lin"}
    assert cfg.train.teacher == "lora"
    custom = config(True, ["distilbert.rank=2", "train.lr.distilbert=0.00015"])
    assert custom.distilbert.rank == 2 and custom.train.lr.distilbert == 0.00015
    assert custom.lora.rank == cfg.lora.rank


@pytest.mark.parametrize(
    "override",
    ["distilbert.rank=0", "distilbert.targets=[query,value]", "train.lr.distilbert=-0.01"],
)
def test_distilbert_invalid_settings(override: str) -> None:
    with pytest.raises(ValueError):
        config(True, [override])


def test_distilbert_rank_invalidates_checkpoint(tmp_path: Path) -> None:
    cfg = config(True)
    cfg.data.root = str(tmp_path)
    save_json(tmp_path / "processed/manifest.json", {"version": "offline-fixture"})
    original = signature(cfg, "distilbert", 1)
    cfg.distilbert.rank = 2
    assert signature(cfg, "distilbert", 1) != original


def test_distilbert_lora_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Train only the adapters and both head layers, then restore the validation snapshot."""
    cfg = config(True)
    tiny = DistilBertConfig(vocab_size=32, dim=16, hidden_dim=32, n_heads=2, n_layers=1)
    source = tmp_path / "backbone"

    def local_assets(spec: DictConfig, *, weights: bool = True) -> Path:
        assert spec == cfg.distilbert and weights
        return source

    monkeypatch.setattr(neural, "assets", local_assets)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        DistilBertModel(tiny).save_pretrained(source)
        model = neural.build("distilbert", cfg, tiny.vocab_size).train()
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        adapters = {
            name.split(".lora_")[0].split(".")[-1] for name in trainable if ".lora_" in name
        }
        assert adapters == {"q_lin", "v_lin"}
        heads = {name for name in trainable if ".lora_" not in name}
        for layer in ("pre_classifier", "classifier"):
            assert any(f".{layer}." in name for name in heads)
        assert all(".pre_classifier." in name or ".classifier." in name for name in heads)

        ids = torch.tensor([[2, 5, 3, 0], [2, 7, 8, 3]])
        mask = ids.ne(0).long()
        logits = neural.forward(model, ids, mask)
        assert logits.shape == (2, 4)
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3])).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable.values())
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        torch.optim.AdamW(trainable.values(), lr=cfg.train.lr.distilbert).step()

        checkpoint = tmp_path / "best.safetensors"
        best_weights(model, checkpoint)
        restored = neural.build("distilbert", cfg, tiny.vocab_size)
        restored.load_state_dict(load_file(str(checkpoint)))
        with torch.inference_mode():
            expected = neural.forward(model.eval(), ids, mask)
            torch.testing.assert_close(neural.forward(restored.eval(), ids, mask), expected)

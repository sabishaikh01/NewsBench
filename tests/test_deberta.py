"""Offline DeBERTa-v3 LoRA tests using local SentencePiece and a tiny DeBERTa-v2 backbone."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import sentencepiece as spm
import torch
from omegaconf import DictConfig
from safetensors.torch import load_file
from transformers import DebertaV2Config, DebertaV2Model, DebertaV2Tokenizer

from src.cli import parser
from src.models import neural
from src.training import engine
from src.training.batches import encode
from src.training.state import best_weights
from src.utils.config import MODELS, config, save_json


def test_deberta_smoke_config() -> None:
    args = parser().parse_args(["train", "--smoke", "--model", "deberta"])
    assert args.model == "deberta" and args.model in MODELS
    cfg = config(args.smoke)
    assert cfg.deberta.id == "microsoft/deberta-v3-small"
    assert (cfg.deberta.rank, cfg.deberta.alpha) == (4, 8)
    assert set(cfg.deberta.targets) == {"query_proj", "value_proj"}
    assert cfg.train.teacher == "lora"
    custom = config(True, ["deberta.rank=2", "train.lr.deberta=0.00015"])
    assert custom.deberta.rank == 2 and custom.train.lr.deberta == 0.00015
    assert custom.distilbert == cfg.distilbert


@pytest.mark.parametrize(
    "override",
    [
        "deberta.rank=0",
        "deberta.alpha=-1",
        "deberta.targets=[q_lin,v_lin]",
        "deberta.targets=[query_proj,query_proj]",
        "train.lr.deberta=0",
    ],
)
def test_deberta_invalid_settings(override: str) -> None:
    with pytest.raises(ValueError):
        config(True, [override])


@pytest.mark.parametrize("override", ["deberta.id=other/model", "deberta.revision=main"])
def test_deberta_rejects_unpinned_assets(override: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = config(True, [override])
    download = Mock(side_effect=AssertionError("Unexpected asset access"))
    monkeypatch.setattr(neural, "assets", download)
    with pytest.raises(ValueError, match="pinned"):
        neural.tokenizer(cfg, "deberta")
    with pytest.raises(ValueError, match="pinned"):
        neural.build("deberta", cfg, 32)
    download.assert_not_called()


def test_deberta_checkpoint_isolation(tmp_path: Path) -> None:
    cfg = config(True)
    cfg.data.root = str(tmp_path)
    save_json(tmp_path / "processed/manifest.json", {"version": "offline-fixture"})
    original = engine.signature(cfg, "deberta", 1)
    distil = engine.signature(cfg, "distilbert", 1)
    cfg.deberta.rank = 2
    changed = engine.signature(cfg, "deberta", 1)
    assert changed != original
    cfg.train.lr.deberta *= 2
    assert engine.signature(cfg, "deberta", 1) != changed
    assert engine.signature(cfg, "distilbert", 1) == distil


def test_deberta_oom_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Force repeated OOMs through the shared trainer without allocating a GPU."""
    cfg = config(True, ["train.batch_size=4", "train.accumulation=2"])
    cfg.output = str(tmp_path)
    retry = Mock(side_effect=[torch.cuda.OutOfMemoryError, torch.cuda.OutOfMemoryError, 0.6])
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("NEWSBENCH_OOM", raising=False)
    monkeypatch.setattr(engine, "_fit", retry)
    assert engine.fit(cfg, "deberta", {}) == 0.6
    assert all(call.args[1] == "deberta" for call in retry.call_args_list)
    assert [call.args[4:6] for call in retry.call_args_list] == [(4, 2), (2, 4), (1, 8)]


def test_deberta_lora_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the actual tokenizer, relative attention, PEFT gradients and snapshot restore."""
    cfg = config(True)
    texts = ["World", "New tech stocks rise " * 5]
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(texts),
        model_prefix=str(tmp_path / "spm"),
        vocab_size=64,
        hard_vocab_limit=False,
        num_threads=1,
        shuffle_input_sentence=False,
        pad_id=0,
        pad_piece="[PAD]",
        bos_id=1,
        bos_piece="[CLS]",
        eos_id=2,
        eos_piece="[SEP]",
        unk_id=3,
        unk_piece="[UNK]",
        user_defined_symbols=["[MASK]"],
        minloglevel=2,
    )

    def local_assets(spec: DictConfig, *, weights: bool = True) -> Path:
        assert spec == cfg.deberta
        assert weights == (tmp_path / "model.safetensors").exists()
        return tmp_path

    monkeypatch.setattr(neural, "assets", local_assets)
    tok = neural.tokenizer(cfg, "deberta")
    assert isinstance(tok, DebertaV2Tokenizer)
    ids, mask = encode(tok, texts, 16)
    assert ids.shape == mask.shape == (2, 16)
    assert torch.equal(mask.bool(), ids.ne(0))
    assert ids[0, 0] == 1 and ids[0, -1] == 0 and ids[1, -1] == 2
    tiny = DebertaV2Config(
        vocab_size=len(tok),
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=1,
        max_position_embeddings=64,
        relative_attention=True,
        position_buckets=16,
        pos_att_type=["p2c", "c2p"],
        share_att_key=True,
        position_biased_input=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        DebertaV2Model(tiny).save_pretrained(tmp_path)
        model = neural.build("deberta", cfg, len(tok)).train()
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        adapters = {
            name.split(".lora_")[0].split(".")[-1] for name in trainable if ".lora_" in name
        }
        assert adapters == {"query_proj", "value_proj"}
        heads = {name for name in trainable if ".lora_" not in name}
        for layer in ("pooler", "classifier"):
            assert any(f".{layer}." in name for name in heads)
        assert all(".pooler." in name or ".classifier." in name for name in heads)

        logits = neural.forward(model, ids, mask)
        assert logits.shape == (2, 4)
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 3])).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable.values())
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        torch.optim.AdamW(trainable.values(), lr=cfg.train.lr.deberta).step()

        checkpoint = tmp_path / "best.safetensors"
        best_weights(model, checkpoint)
        restored = neural.build("deberta", cfg, len(tok))
        restored.load_state_dict(load_file(str(checkpoint)))
        with torch.inference_mode():
            expected = neural.forward(model.eval(), ids, mask)
            torch.testing.assert_close(neural.forward(restored.eval(), ids, mask), expected)

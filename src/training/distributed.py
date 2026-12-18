"""Launch local DDP jobs and coordinate OOM recovery outside the process group."""

from __future__ import annotations

import logging
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import DictConfig

from src.utils.config import model_dir, read_json, save_json

LOG = logging.getLogger(__name__)


def report_oom(batch: int, accumulation: int) -> None:
    """Signal a retry to the local supervisor before torchrun tears down the other ranks."""
    signal = os.getenv("NEWSBENCH_OOM")
    if signal:
        save_json(Path(signal), {"batch": batch, "accumulation": accumulation})


def launch(
    cfg: DictConfig,
    name: str,
    replicas: int,
    smoke: bool,
    resume: bool,
    overrides: list[str],
    *,
    multiseed: bool = False,
) -> None:
    """Relaunch all ranks together only after a worker reports a CUDA OOM."""
    args = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={replicas}",
        "--module",
        "src.cli",
        "multiseed" if multiseed else "train",
        "--worker",
        "--model",
        name,
    ]
    if smoke:
        args.append("--smoke")
    for setting in overrides:
        args.extend(["--set", setting])
    last = model_dir(cfg, name) / "checkpoints/last.json"
    before = last.stat().st_mtime_ns if last.is_file() else None
    env = os.environ.copy()
    with TemporaryDirectory(prefix="newsbench-") as tmp:
        signal = Path(tmp) / "oom.json"
        env["NEWSBENCH_OOM"] = str(signal)
        while True:
            result = subprocess.run(
                [*args, *(["--resume"] if resume else [])], env=env, check=False
            )
            if result.returncode == 0:
                return
            if not signal.exists():
                result.check_returncode()
            failed = read_json(signal)
            signal.unlink()
            if failed["batch"] <= 1:
                result.check_returncode()
            size = max(1, failed["batch"] // 2)
            steps = math.ceil(failed["batch"] * failed["accumulation"] / size)
            resume = resume or (last.is_file() and last.stat().st_mtime_ns != before)
            LOG.warning(
                "Restarting %d DDP ranks with batch=%d and accumulation=%d", replicas, size, steps
            )
            env.update(NEWSBENCH_BATCH=str(size), NEWSBENCH_ACCUMULATION=str(steps))

"""Run the isolated eight-classifier benchmark, or resume its last saved root."""

from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock

from src.utils.config import ROOT

LOG = logging.getLogger(__name__)


def choose_root(smoke: bool, resume: bool) -> Path:
    """Keep smoke and full resume pointers separate across terminal sessions."""
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    prefix = "expanded-smoke" if smoke else "expanded"
    pointer = runs / ("last_expanded_smoke_path.txt" if smoke else "last_expanded_path.txt")
    if resume:
        root = Path(pointer.read_text("utf-8").strip())
        if not (
            root.parent == runs
            and re.fullmatch(rf"{prefix}-\d{{8}}-\d{{6}}", root.name)
            and root.resolve() == runs.resolve() / root.name
            and root.is_dir()
        ):
            raise ValueError(f"Invalid {prefix} resume path in {pointer}")
        return root
    root = runs / f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}"
    root.mkdir(exist_ok=False)
    with NamedTemporaryFile(mode="w", dir=runs, encoding="utf-8", delete=False) as f:
        f.write(root.as_posix() + "\n")
    os.replace(f.name, pointer)
    return root


def _run(module: str, *args: str) -> None:
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def _calibrate(root: Path, smoke: bool) -> None:
    """C and D must use the suite's ordered rows, including in smoke mode."""
    import torch
    from threadpoolctl import threadpool_limits

    from scripts.combine_expanded import load_suite
    from src.evaluation.report import evaluate
    from src.training.multiseed import _completed, _finish
    from src.training.records import baseline

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    cfg, frames, _ = load_suite(root, smoke)
    for seed in cfg.multiseed.seeds:
        folder = root / "neural" / f"seed-{seed}"
        cfg.output = folder.as_posix()
        cfg.run_seed = seed
        if seed == cfg.seed:
            embed = folder / "models" / "embed_lr"
            if not _completed(embed):
                baseline(cfg, frames, "embed_lr")
                _finish(embed)
            LOG.info("C passed: seed %d embed_lr", seed)
        with threadpool_limits(limits=2):
            evaluate(cfg, frames)
        LOG.info("D passed: validation calibration for seed %d", seed)


def run(root: Path, smoke: bool) -> None:
    """Run each long-lived stage only after its prerequisites have succeeded."""
    flags = ["--smoke"] if smoke else []
    suite = root / "neural"
    profile = "smoke" if smoke else "full"
    resume = ["--resume"] if (suite / "manifest.json").is_file() else []
    _run(
        "src.cli",
        "multiseed",
        "--model",
        "neural",
        *flags,
        *resume,
        "--set",
        f"output={suite.as_posix()}",
    )
    LOG.info("B passed: neural suite")
    _calibrate(root, smoke)
    _run("scripts.combine_expanded", root.as_posix(), *flags)
    LOG.info("E passed: combined scores and Pareto chart")

    from scripts.combine_expanded import verified_robustness

    if not verified_robustness(root, smoke):
        output = root / f"robustness-{datetime.now():%Y%m%d-%H%M%S}"
        output.mkdir(exist_ok=False)
        _run(
            "src.cli",
            "robustness",
            "--model",
            "all",
            *flags,
            "--set",
            "device=cpu",
            "--set",
            f"robustness.model_root={suite.as_posix()}/seed-42",
            "--set",
            f"robustness.multiseed_root={suite.as_posix()}",
            "--set",
            f"output={output.as_posix()}",
        )
        if not verified_robustness(root, smoke):
            raise ValueError(f"Incomplete robustness output at {output}")
    LOG.info("F passed: verified robustness for all classifier runs")
    _run("scripts.report", profile, "--run-dir", root.as_posix())
    LOG.info("G passed: %s", root / "report.html")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use CPU and the fixed smoke view")
    parser.add_argument(
        "--resume", action="store_true", help="Read the saved path for this profile"
    )
    parser.add_argument("--init-only", action="store_true", help="Stop after choosing the root")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the NewsBench repository root")
    if args.smoke:
        os.environ.update(CUDA_VISIBLE_DEVICES="-1", ACCELERATE_USE_CPU="true", HF_HUB_OFFLINE="1")
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    os.environ.update(
        MLFLOW_ENABLE_TELEMETRY="false", MPLBACKEND="Agg", TOKENIZERS_PARALLELISM="false"
    )
    root = choose_root(args.smoke, args.resume)
    LOG.info("A passed: %s", root)
    if not args.init_only:
        with FileLock(root / "expanded.lock", timeout=0):
            run(root, args.smoke)


if __name__ == "__main__":
    main()

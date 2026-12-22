"""NewsBench command line. Run from the repository root with python -m src.cli."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from omegaconf import DictConfig

from src.utils.config import LLM_VARIANTS, MODELS, config, model_dir

LOG = logging.getLogger("newsbench")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "command",
        choices=[
            "prepare",
            "train",
            "multiseed",
            "evaluate",
            "robustness",
            "conformal",
            "ood",
            "audit",
            "explain",
            "tune",
            "export",
            "reliability-sidecar",
            "monitor",
            "serve",
            "pipeline",
            "smoke",
            "verify",
        ],
    )
    cli.add_argument("--model", choices=["all", "neural", *MODELS, *LLM_VARIANTS], default="all")
    cli.add_argument("--set", dest="overrides", action="append", default=[], metavar="key=value")
    cli.add_argument("--smoke", action="store_true", help="Use the small, isolated smoke profile")
    cli.add_argument("--semantic", action="store_true", help="Run both drift checks with monitor")
    cli.add_argument(
        "--resume", action="store_true", help="Continue from the most recent complete epoch"
    )
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return cli


def verify(bundle: Path) -> None:
    from fastapi.testclient import TestClient

    from src.inference.api import create_app

    article = "The team won the championship after a thrilling final."
    app = create_app(bundle)
    with TestClient(app) as client:
        health = client.get("/health")
        health.raise_for_status()
        one = client.post("/predict", json={"text": article})
        one.raise_for_status()
        batch = client.post(
            "/batch", json={"texts": [article, "Global markets rallied on Monday."]}
        )
        batch.raise_for_status()
        pred = one.json()
        predictions = batch.json()["predictions"]
        thresholds = app.state.predictor.thresholds
        for item in [pred, *predictions]:
            expected = (
                thresholds.signals(item["probabilities"]).model_dump() if thresholds else None
            )
            if "reliability" not in item or item["reliability"] != expected:
                raise RuntimeError("API reliability contract check failed")
        if (
            pred["version"] != health.json()["version"]
            or abs(sum(pred["probabilities"].values()) - 1) > 1e-5
            or len(predictions) != 2
            or client.post("/predict", json={"text": " "}).status_code != 422
        ):
            raise RuntimeError("API contract check failed")
        LOG.info("API health, single, batch and rejection checks passed for %s", pred["version"])
        LOG.info("API reliability contract passed (sidecar active=%s)", thresholds is not None)


def train(cfg: DictConfig, args: argparse.Namespace, smoke: bool) -> None:
    import torch

    from src.data.pipeline import load_splits
    from src.training.distributed import launch
    from src.training.records import baseline

    targets = list(MODELS) if args.model == "all" else [args.model]
    if (
        args.model == "student"
        and not (model_dir(cfg, cfg.train.teacher) / "soft_targets.npy").exists()
    ):
        targets.insert(0, cfg.train.teacher)
    splits = load_splits(cfg)
    for name in targets:
        if name == "llm":
            from src.training.llm import run_llm

            run_llm(cfg, splits)
            continue
        if name in ("baseline", "embed_lr"):
            baseline(cfg, splits, name)
            continue
        last = model_dir(cfg, name) / "checkpoints/last.json"
        resume = args.resume and (args.model != "all" or last.is_file())
        if torch.cuda.device_count() > 1 and not args.worker:
            launch(cfg, name, torch.cuda.device_count(), smoke, resume, args.overrides)
        else:
            from src.training.engine import fit

            fit(cfg, name, splits, resume=resume)


def main() -> None:
    args = parser().parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for name in ("accelerate", "alembic", "httpx", "httpcore", "matplotlib", "datasets"):
        logging.getLogger(name).setLevel(logging.WARNING)
    smoke = args.command == "smoke" or args.smoke
    if args.command == "audit":
        from src.evaluation.audit_run import run as audit_run

        if args.model != "all" or args.semantic or args.resume:
            raise ValueError("audit always uses both views and a fresh output")
        options = [
            f"robustness.{item}" if item.startswith("audit.") else item for item in args.overrides
        ]
        audit_run(config(smoke, ["output=null", *options]), smoke=smoke)
        return
    if args.semantic:
        if args.command != "monitor":
            raise ValueError("--semantic is only available with monitor")
        from src.evaluation.drift_run import run as semantic_run

        # Keep the full test pool and pinned encoder in smoke mode. Only reduce the experiment.
        options = ["output=null"]
        if smoke:
            settings = config(True).robustness.semantic
            options.extend(f"robustness.semantic.{k}={v}" for k, v in settings.items())
        options.extend(
            f"robustness.{item}" if item.startswith("semantic.") else item
            for item in args.overrides
        )
        semantic_run(config(overrides=options), smoke=smoke)
        return
    if args.command == "ood":
        # Scoring only. Never dispatch to preparation, inference or training.
        from src.evaluation.ood_run import run as ood_run

        options = [
            f"robustness.{item}" if item.startswith("ood.") else item for item in args.overrides
        ]
        ood_run(config(smoke, ["output=null", *options]), model=args.model, smoke=smoke)
        return
    if args.command == "conformal":
        # A null output selects a fresh child of the expanded run, never the training output.
        from src.evaluation.conformal_run import run as conformal_run

        options = [
            f"robustness.{item}" if item.startswith("conformal.") else item
            for item in args.overrides
        ]
        conformal_run(config(smoke, ["output=null", *options]), model=args.model, smoke=smoke)
        return
    if args.command == "robustness":
        # Never enter prepare(), training, calibration, or cross-validation for this command.
        from src.evaluation.robustness import run

        overrides = [
            f"robustness.{item}" if item.startswith("device=") else item for item in args.overrides
        ]
        run(config(smoke, overrides), model=args.model, smoke=smoke)
        return
    if args.model in LLM_VARIANTS:
        raise ValueError("Individual LLM variants are only available for robustness")
    if args.command == "multiseed":
        # Dispatch before prepare(): a seed comparison must never regenerate a split.
        from src.training.multiseed import run_suite

        run_suite(args)
        return
    if args.model == "neural":
        raise ValueError("--model neural requires multiseed, robustness, conformal or ood")
    cfg = config(smoke, args.overrides)
    command = args.command
    root = Path(cfg.output)
    bundle = Path(os.environ.get("BUNDLE_DIR", str(root / "bundle")))
    if command == "reliability-sidecar":
        from src.evaluation.reliability_sidecar import generate

        if args.model not in ("all", "baseline") or args.resume:
            raise ValueError("reliability-sidecar only supports the saved TF-IDF baseline")
        generate(bundle, model_dir(cfg, "baseline"), Path(cfg.data.root) / "processed")
        return
    if command == "serve":
        import uvicorn

        from src.inference.api import create_app

        uvicorn.run(
            create_app(bundle),
            host="127.0.0.1",
            port=args.port,
        )
        return
    if command == "verify":
        verify(bundle)
        return
    from src.data.pipeline import load_splits, prepare

    if not args.worker:
        prepare(cfg)
    if command == "prepare":
        return
    import torch

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    if command in ("smoke", "pipeline") and args.model != "all":
        raise ValueError("Use train --model for individual models")
    if command in ("smoke", "pipeline", "train"):
        train(cfg, args, smoke)
    if command == "train":
        return
    splits = load_splits(cfg)
    if command in ("tune", "smoke"):
        from src.training.tune import tune

        tune(cfg, splits)
    if command in ("evaluate", "pipeline", "smoke"):
        from threadpoolctl import threadpool_limits

        from src.evaluation.report import evaluate

        with threadpool_limits(limits=2):
            results = evaluate(cfg, splits)
        LOG.info(
            "Results\n%s",
            results[
                ["model", "macro_f1", "accuracy", "params", "train_seconds", "latency_ms"]
            ].to_string(index=False),
        )
    if command in ("explain", "pipeline", "smoke"):
        from src.evaluation.explain import explain

        explain(cfg, splits)
    if command in ("export", "pipeline", "smoke"):
        from src.inference.export import export

        verify(export(cfg, splits))
        verify(root / "bundle-fp32")
        verify(root / "bundle-int8")
    if command in ("monitor", "pipeline", "smoke"):
        from src.inference.monitor import monitor

        monitor(cfg, splits)
    if command in ("pipeline", "smoke"):
        from scripts.report import render

        (root / "report.html").write_text(render(root), encoding="utf-8")
    LOG.info("Finished %s. Artifacts in %s", command, root.resolve())


if __name__ == "__main__":
    main()

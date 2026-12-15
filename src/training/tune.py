"""Validation-only hyperparameter search. Trials never score the test set."""

import copy
from pathlib import Path

import optuna
import pandas as pd
from omegaconf import DictConfig

from src.training.engine import fit, signature
from src.utils.config import save_json


def tune(cfg: DictConfig, splits: dict[str, pd.DataFrame]) -> None:
    root = Path(cfg.output) / "tuning"
    root.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=f"cnn-{signature(cfg, 'cnn', 1)[:16]}-{cfg.tune.epochs}",
        direction="maximize",
        storage=f"sqlite:///{(root / 'optuna.db').resolve().as_posix()}",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=1, n_warmup_steps=0),
    )

    def objective(trial: optuna.Trial) -> float:
        params = copy.deepcopy(cfg)
        params.output = str(root / f"trial-{trial.number}")
        params.train.epochs = cfg.tune.epochs
        params.train.lr.cnn = trial.suggest_float("train.lr.cnn", 1e-4, 5e-3, log=True)
        params.train.dropout = trial.suggest_float("train.dropout", 0.1, 0.5)
        params.train.weight_decay = trial.suggest_float("train.weight_decay", 1e-5, 0.05, log=True)
        return fit(params, "cnn", {"train": splits["train"], "val": splits["val"]}, trial=trial)

    study.optimize(objective, n_trials=cfg.tune.trials, gc_after_trial=True)
    save_json(
        root / "best.json", {"val_macro_f1": study.best_value, "overrides": study.best_params}
    )

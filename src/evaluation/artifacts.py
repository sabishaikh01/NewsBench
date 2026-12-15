"""Write readable diagnostics without a graphical backend or hosted service."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import ConfusionMatrixDisplay

from src.evaluation.metrics import LABELS, Floats, Ints
from src.utils.config import read_json


def plot_diagnostics(path: Path, matrix: Ints, bins: pd.DataFrame) -> None:
    """Plot absolute confusion counts and confidence against empirical accuracy."""
    fig = Figure(figsize=(10, 4.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
        ax=left, cmap="Blues", colorbar=False, values_format="d"
    )
    left.set_title("Test predictions", pad=12)
    right.plot([0, 1], [0, 1], "--", color="0.6", label="Perfect calibration")
    for stage, color in (("Raw", "#7f4593"), ("Calibrated", "#006960")):
        points = bins[bins["stage"] == stage]
        right.plot(points["confidence"], points["accuracy"], "o-", color=color, label=stage)
    right.set(
        xlabel="Mean confidence",
        ylabel="Accuracy",
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
        aspect="equal",
    )
    right.set_title("Reliability by confidence bin", pad=12)
    right.grid(alpha=0.15)
    right.legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=140)


def write_errors(folder: Path, test: pd.DataFrame, predicted: Ints, confidence: Floats) -> None:
    """Store every error with a stable row index and summarize frequent confusions."""
    names = np.asarray(LABELS)
    labels = test["label"].to_numpy(dtype=int)
    examples = pd.DataFrame(
        {
            "row": np.arange(len(labels)),
            "true": names[labels],
            "predicted": names[predicted],
            "confidence": confidence,
            "text": test["text"].to_numpy(),
        }
    )
    errors = examples[labels != predicted].sort_values("confidence", ascending=False)
    # Keep free-form news text out of CSV spreadsheets.
    errors.to_json(folder / "errors.jsonl", orient="records", lines=True, force_ascii=False)
    pairs = errors.groupby(["true", "predicted"], as_index=False).agg(
        count=("row", "size"), mean_confidence=("confidence", "mean")
    )
    pairs.sort_values("count", ascending=False).to_csv(folder / "error_pairs.csv", index=False)


def model_card(
    cfg: DictConfig,
    results: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    cv: pd.DataFrame,
) -> None:
    """Document scope, measurements, uncertainty and release caveats for this run."""
    root = Path(cfg.output)
    seed, target, draws = int(cfg.seed), float(cfg.eval.target), int(cfg.eval.bootstrap)
    provenance = ""
    data_root = OmegaConf.select(cfg, "data.root")
    if data_root:
        manifest = Path(data_root) / "processed" / "manifest.json"
        if manifest.is_file():
            version = read_json(manifest)
            provenance = (
                f"Data version {version['version']} from dataset revision "
                f"{version['inputs']['revision']}."
            )
    techniques = {
        "baseline": "TF-IDF word unigrams and bigrams with logistic regression.",
        "cnn": "Text CNN trained from scratch with width 3, 5 and 7 filters.",
        "bert": "BERT fine-tuned for sequence classification.",
        "lora": "Low-rank adaptation of BERT query and value projections.",
        "student": "Distilled classifier with mean pooling over WordPiece embeddings.",
    }
    for key in ("bert", "lora"):
        if key in cfg:
            techniques[key] += f" Weights from {cfg[key].id} at {cfg[key].revision}."
    architectures = "\n".join(f"- **{name}** {techniques[name]}" for name in results["model"])
    fields = [
        "model",
        "macro_f1",
        "accuracy",
        "ece",
        "params",
        "trainable_params",
        "train_seconds",
        "latency_ms",
    ]
    table = results[fields].to_markdown(index=False, floatfmt=".4f")
    counts = ", ".join(f"{key} {len(splits[key]):,}" for key in ("train", "val", "test"))
    small = len(splits["train"]) < 1000 or root.name == "smoke"
    if small:
        verdict = "Small-sample check only. Do not use these scores to make a release decision."
    else:
        passing = results.loc[results["macro_f1"] > target, "model"].tolist()
        verdict = (
            "Models above target include " + ", ".join(passing) + "."
            if passing
            else "No evaluated model exceeded the target."
        )
    details = "\n".join(
        f"- [{name} diagnostics](models/{name}/diagnostics.png) · "
        f"[per-class report](models/{name}/classes.csv) · "
        f"[error counts](models/{name}/error_pairs.csv)"
        for name in results["model"]
    )
    body = f"""# AG News topic classification

## Scope

These models assign English news text to one of four topics ({", ".join(LABELS)}).
Use them to assist topic routing and search. Topic scores do not establish factual accuracy.
The source is [AG News](https://huggingface.co/datasets/fancyzhx/ag_news).
Check usage rights for the dataset and any pretrained weights before redistribution.
{provenance}

## Model families

{architectures}

## Test results

The fixed split used seed {seed} and these row counts — {counts}.
The target is test macro F1 above {target:.3f}. {verdict}

{table}

Training time is in seconds. Inference latency is in milliseconds on the run hardware.
Compare timings only when hardware, batching and preprocessing match.
See [all measures](results.csv) for weighted F1, macro precision and recall, MCC,
one-vs-rest ROC AUC, negative log likelihood and the multiclass Brier score.

{details}

## Validation and uncertainty

Temperature scaling minimizes validation negative log likelihood while preserving class
rankings. ECE measures the weighted absolute accuracy gap across ten equal-width
confidence bins on test predictions. Small bins can give unstable estimates.

The [TF-IDF logistic regression benchmark](baseline_cv.csv) used {len(cv)} stratified
folds within the training split, fitting the vocabulary in each fold. Its mean validation
macro F1 was {cv["macro_f1"].mean():.4f} (sample standard deviation {cv["macro_f1"].std():.4f}).

[Pairwise estimates](comparisons.csv) use {draws:,} paired bootstrap resamples of test
rows for 95% pointwise intervals on macro F1 differences (A minus B). Exact two-sided
McNemar tests compare correctness, with Holm adjustment across all model pairs.
These estimates omit variation across training seeds. Select models on validation
data and reserve fresh examples for further iterations.

## Limitations and monitoring

Historical English news can overrepresent particular topics, sources and regions.
Short, multilingual and mixed-topic articles can be ambiguous. Review high-confidence
errors before deployment, monitor input and prediction drift and re-evaluate calibration
on recent labeled traffic. Recheck exported and quantized models separately.
"""
    (root / "MODEL_CARD.md").write_text(body, encoding="utf-8")

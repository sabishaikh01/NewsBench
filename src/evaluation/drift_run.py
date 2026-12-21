"""Offline semantic and descriptor drift monitoring with a single fixed reference."""

from __future__ import annotations

import csv
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from threadpoolctl import threadpool_limits

from src.data import pipeline
from src.data.external import evaluation_output, load_huffpost
from src.data.robustness import headline_only, typo_noise
from src.data.text import clean_text
from src.evaluation.drift_semantic import Embeddings, classifier_test, mmd_test
from src.evaluation.metrics import Ints
from src.evaluation.ood_cache import shuffle_words
from src.evaluation.robustness_models import _check_backbone
from src.inference.monitor import _features, descriptor_test
from src.models.assets import MINILM_ID, MINILM_REVISION
from src.models.embeddings import SentenceEncoder
from src.utils.config import ROOT, digest, save_json

LOG = logging.getLogger(__name__)
Record = dict[str, Any]
MIXES = (5, 10, 25, 50)
TESTS = ("evidently", "any_ks", "mmd", "classifier")


@dataclass(frozen=True)
class Draw:
    scenario: str
    number: int
    indices: Ints
    seed: int


def _seed(seed: int, stream: int, draw: int = 0) -> int:
    """Separate sampling from the test randomization and fix streams across shifts."""
    return int(np.random.SeedSequence([seed, stream, draw]).generate_state(1)[0])


def _validate(opts: DictConfig, incoming: bool) -> None:
    for key in ("sample_size", "draws", "null_draws", "n_permutations"):
        if type(opts[key]) is not int or opts[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if opts.sample_size < 2 or (not incoming and opts.sample_size % 20):
        raise ValueError("Use at least two rows and multiples of 20 for the mixture experiment")
    if type(opts.seed) is not int or not 0 <= opts.seed < 2**32:
        raise ValueError("semantic.seed must be an unsigned 32-bit integer")
    if type(opts.alpha) not in (int, float) or not 0 < opts.alpha < 1:
        raise ValueError("semantic.alpha must be a probability strictly between 0 and 1")
    if opts.device not in ("cpu", "cuda", "auto"):
        raise ValueError("semantic.device must be cpu, cuda or auto")


def _plan(labels: Ints, external_size: int, opts: DictConfig) -> list[Draw]:
    """Pair the clean draw with its styles and nested replacement mixtures.

    The pool contains four aligned AG News views followed by the HuffPost rows.
    Only the sports scenario uses labels, exclusively to construct its cohort.
    """
    n, size = opts.sample_size, len(labels)
    sports = np.flatnonzero(labels == pipeline.LABELS.index("Sports"))
    other = np.flatnonzero(labels != pipeline.LABELS.index("Sports"))
    count = 7 * n // 10
    if n > min(size, external_size) or count > len(sports) or n - count > len(other):
        raise ValueError("Insufficient held-out rows for sampling without replacement")
    result = []
    for i in range(max(opts.null_draws, opts.draws)):
        rng = np.random.default_rng(_seed(opts.seed, 1, i))
        clean = rng.choice(size, n, replace=False)
        seed = _seed(opts.seed, 2, i)
        if i < opts.null_draws:
            result.append(Draw("no_shift", i, clean, seed))
        if i >= opts.draws:
            continue
        external = 4 * size + rng.choice(external_size, n, replace=False)
        biased = np.concatenate(
            [rng.choice(sports, count, replace=False), rng.choice(other, n - count, replace=False)]
        )
        result.append(Draw("huffpost", i, external, seed))
        result.append(Draw("sports_70", i, rng.permutation(biased), seed))
        for offset, name in enumerate(("headline", "typos_0.05", "word_shuffle"), start=1):
            result.append(Draw(name, i, clean + offset * size, seed))
        for pct in MIXES:
            k = pct * n // 100
            mix = clean.copy()
            mix[:k] = external[:k]
            result.append(Draw(f"huffpost_{pct}pct", i, mix, seed))
    return result


def _inputs(cfg: DictConfig, manifest: Record) -> tuple[list[str], list[str], list[Draw]]:
    """Read verified sources without invoking data preparation or writing a split."""
    opts = cfg.robustness.semantic
    data = pipeline.load_splits(cfg)
    train = data["train"]
    if len(train) < opts.sample_size:
        raise ValueError("Insufficient AG News training rows for the fixed reference")
    rng = np.random.default_rng(_seed(opts.seed, 0))
    ref = train.iloc[rng.choice(len(train), opts.sample_size, replace=False)].text.tolist()
    if cfg.monitor.current_csv:
        path = Path(cfg.monitor.current_csv)
        if not path.is_file():
            raise FileNotFoundError("Expected a local monitor.current_csv file")
        users = pd.read_csv(path, usecols=["text"], dtype=str, keep_default_na=False)
        pool = users.text.map(clean_text).tolist()
        if len(pool) < opts.sample_size or any(not text for text in pool):
            raise ValueError("Incoming CSV needs at least sample_size rows and no blank articles")
        draws = []
        for i in range(opts.draws):
            rng = np.random.default_rng(_seed(opts.seed, 1, i))
            ids = rng.choice(len(pool), opts.sample_size, replace=False)
            draws.append(Draw("incoming", i, ids, _seed(opts.seed, 2, i)))
        return ref, pool, draws

    hp = load_huffpost(cfg, offline=True)
    test = data["test"]
    original = test.text.tolist()
    draws = _plan(test.label.to_numpy(dtype=np.int64), len(hp.frame), opts)
    typo_seed = cfg.robustness.slices.seed
    shuffle_seed = cfg.robustness.ood.shuffle_seed
    manifest.update(typo_seed=typo_seed, shuffle_seed=shuffle_seed)
    pool = [
        *original,
        *(headline_only(t) for t in original),
        *(typo_noise(t, 0.05, typo_seed) for t in original),
        *shuffle_words(original, shuffle_seed),
        *hp.frame.text.tolist(),
    ]
    return ref, pool, draws


def _encode(texts: list[str], cfg: DictConfig, device: str) -> Embeddings:
    """Preflight every pinned asset before invoking the embed_lr resolver."""
    if (cfg.embed_lr.id, cfg.embed_lr.revision) != (MINILM_ID, MINILM_REVISION):
        raise ValueError("The pinned MiniLM encoder is required")
    _check_backbone(cfg.embed_lr)
    encoder = SentenceEncoder(cfg.embed_lr)
    encoder.model.to(device).eval()
    return encoder(texts)


def _hash(values: Embeddings) -> str:
    return hashlib.sha256(values.astype("<f4", copy=False).tobytes()).hexdigest()


def _experiment(cfg: DictConfig, manifest: Record) -> list[Record]:
    opts = cfg.robustness.semantic
    ref, pool, draws = _inputs(cfg, manifest)
    # Embed each selected source row once, then recover exactly the same rows for all three tests.
    indices = np.stack([d.indices for d in draws])
    selected, inverse = np.unique(indices, return_inverse=True)
    texts = ref + [pool[i] for i in selected]
    LOG.info(
        "Encoding %d reference and %d current rows in memory on %s",
        len(ref),
        len(selected),
        manifest["device"],
    )
    vectors = _encode(texts, cfg, manifest["device"])
    if len(vectors) != len(texts) or not np.isfinite(vectors).all():
        raise ValueError("Invalid MiniLM output")
    # _features caps any individual call at 10,000 rows. Chunk first to preserve alignment.
    descriptors = pd.concat(
        [
            _features(pd.DataFrame({"text": texts[start : start + 10000]}), cfg.seed)
            for start in range(0, len(texts), 10000)
        ],
        ignore_index=True,
    )
    n = len(ref)
    reference = vectors[:n]
    manifest["reference_embedding_sha256"] = _hash(reference)
    rows: list[Record] = []
    for draw, positions in zip(draws, inverse.reshape(indices.shape), strict=True):
        ix = n + positions
        current = vectors[ix]
        desc = descriptor_test(descriptors.iloc[:n], descriptors.iloc[ix].reset_index(drop=True))
        mmd = mmd_test(reference, current, n_permutations=opts.n_permutations, seed=draw.seed)
        classifier = classifier_test(
            reference, current, n_permutations=opts.n_permutations, seed=draw.seed
        )
        rows.append(
            {
                "scenario": draw.scenario,
                "draw": draw.number,
                "test_seed": draw.seed,
                "current_embedding_sha256": _hash(current),
                **desc,
                **mmd,
                **classifier,
                "evidently": desc["evidently_count"] >= 3,
                "any_ks": desc["evidently_count"] >= 1,
                "mmd": mmd["mmd_p"] <= opts.alpha,
                "classifier": classifier["classifier_p"] <= opts.alpha,
            }
        )
        if len(rows) % 10 == 0 or len(rows) == len(draws):
            LOG.info("Compared %d/%d samples", len(rows), len(draws))
    return rows


def summarize(rows: list[Record]) -> list[Record]:
    """Report observed detection frequencies and between-draw sample standard deviations."""
    results = []
    for name in dict.fromkeys(row["scenario"] for row in rows):
        group = [row for row in rows if row["scenario"] == name]
        result: Record = {"scenario": name, "draws": len(group)}
        for key in TESTS:
            hits = sum(row[key] for row in group)
            result[key + "_hits"] = hits
            result[key + "_rate"] = hits / len(group)
        for key in ("evidently_count", "mmd2", "bandwidth", "cv_auc"):
            values = [row[key] for row in group]
            result[key + "_mean"] = mean(values)
            result[key + "_std"] = stdev(values) if len(group) > 1 else None
        for key in ("mmd_p", "classifier_p"):
            result[key + "_median"] = median(row[key] for row in group)
        results.append(result)
    return results


def _html(manifest: Record, summary: list[Record]) -> str:
    """Render a standalone drift table without article content or client scripts."""

    def estimate(row: Record, name: str) -> str:
        spread = row[name + "_std"]
        return f"{row[name + '_mean']:.5g}" + (f" ± {spread:.3g}" if spread is not None else "")

    body = []
    for row in summary:
        cells = "".join(f"<td>{row[k + '_hits']}/{row['draws']}</td>" for k in TESTS)
        body.append(
            f"<tr><th>{escape(row['scenario'])}</th>{cells}"
            f"<td>{estimate(row, 'mmd2')}</td><td>{estimate(row, 'cv_auc')}</td></tr>"
        )
    opts = manifest["settings"]
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NewsBench | Drift monitoring</title>
<style>html{{color-scheme:light dark}}body{{font:16px/1.55 system-ui;margin:5% auto;max-width:76rem;padding:0 1rem}}
div{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:.7rem;white-space:nowrap;border-bottom:1px solid #8886}}
th:first-child{{text-align:left}}tr:nth-child(even){{background:#8881}}</style>
<main><h1>Drift monitoring · {manifest["profile"]}</h1>
<p>Each comparison uses a fixed training reference and {opts["sample_size"]:,} articles per side.
Cells show alerts / draws. The last two columns show mean ± sample SD across draws.</p>
<div><table><thead><tr><th>Current sample</th><th>Evidently</th><th>Any KS</th>
<th>MMD</th><th>Classifier</th><th>MMD²</th><th>CV AUROC</th></tr></thead>
<tbody>{"".join(body)}</tbody></table></div>
<p>Evidently requires three of five KS alerts at p ≤ 0.01. Any KS counts one or more.
The embedding tests use {opts["n_permutations"]} permutations and α = {opts["alpha"]}.
The classifier uses a two-fold Bonferroni correction.</p>
<p>Draws may overlap. The clean alert rate estimates false alarms conditional on this reference.
A shift can reflect topic, writing style or source. A missed shift does not establish equivalence.</p></main></html>"""


def _publish(cfg: DictConfig, manifest: Record, rows: list[Record]) -> Path:
    import mlflow

    output = evaluation_output(cfg, offline=True)
    summary = summarize(rows)
    csv_path, report, html = (output / name for name in ("drift.csv", "drift.json", "drift.html"))
    with mlflow.start_run(run_name="semantic-drift") as active:
        manifest["mlflow_run"] = active.info.run_id
        mlflow.log_params(
            {
                **manifest["settings"],
                "profile": manifest["profile"],
                "encoder_revision": MINILM_REVISION,
                "reference_embedding_sha256": manifest["reference_embedding_sha256"],
            }
        )
        mlflow.log_metrics(
            {
                f"{r['scenario']}.{k}": v
                for r in summary
                for k, v in r.items()
                if k != "scenario" and v is not None
            }
        )
        with csv_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        html.write_text(_html(manifest, summary), encoding="utf-8")
        manifest["files"] = {p.name: digest(p) for p in (csv_path, html)}
        save_json(report, {"manifest": manifest, "summary": summary, "draws": rows})
        for path in (csv_path, html, report):
            mlflow.log_artifact(str(path))
    LOG.info("Saved %d semantic drift comparisons under %s", len(rows), output)
    return report


def run(cfg: DictConfig, *, smoke: bool) -> Path:
    """Run in a fresh folder with a verified local encoder and no article-level output."""
    opts = cfg.robustness.semantic
    _validate(opts, bool(cfg.monitor.current_csv))
    profile = "smoke" if smoke else "full"
    output = (
        Path(cfg.output)
        if cfg.output
        else Path("runs") / f"semantic-{profile}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    target = output.resolve()
    protected = (
        Path("runs/full"),
        ROOT / "runs/full",
        ROOT / "reports",
        ROOT / "data",
        Path(cfg.data.root),
        Path(cfg.robustness.external_root),
    )
    if any(target.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("Choose a separate drift output outside protected artifacts")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError("Refusing to overwrite a nonempty drift output")
    device = opts.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested CUDA but no device is available")
    manifest: Record = {
        "profile": profile,
        "settings": OmegaConf.to_container(opts, resolve=True),
        "encoder": MINILM_ID,
        "revision": MINILM_REVISION,
        "max_length": cfg.embed_lr.max_length,
        "device": device,
        "hash_format": "SHA-256 of ordered little-endian float32 embeddings",
        "evidently": "5 KS tests at 0.01, dataset alert at 3 or more",
        "mmd": "biased MMD squared, RBF with pooled median pairwise distance",
        "classifier": "two-fold mean AUROC, Bonferroni-adjusted held-out permutation p",
    }
    cfg = cfg.copy()
    cfg.output = str(target)
    with threadpool_limits(limits=4):
        rows = _experiment(cfg, manifest)
    return _publish(cfg, manifest, rows)

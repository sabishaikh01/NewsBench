"""Build an offline slice preview and manifest. No classifier, tuning or predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from difflib import SequenceMatcher
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import DictConfig

from src.data import pipeline
from src.data.external import evaluation_output, load_huffpost
from src.data.periods import Periods, balanced_periods, load_exclusions
from src.data.pipeline import LABELS
from src.data.robustness import headline_only, typo_edits
from src.data.truncation import GROUPS, Cut, Truncator
from src.utils.config import config, digest, read_json, save_json

LOG = logging.getLogger(__name__)
Record = dict[str, Any]


def _official(cfg: DictConfig) -> tuple[pd.DataFrame, str, str]:
    """Read only the original test parquet after verifying its provenance."""
    root = Path(cfg.data.root) / "processed"
    path = root / "manifest.json"
    manifest = read_json(path)
    if manifest["inputs"] != pipeline._inputs(cfg) or any(manifest["inputs"]["limits"].values()):
        raise ValueError("Expected the complete AG News snapshot")
    source = root / "test.parquet"
    sha = digest(source)
    if sha != manifest["splits"]["test"]["sha256"]:
        raise ValueError("AG News test SHA-256 mismatch")
    frame = pd.read_parquet(source)
    pipeline._validate(frame, "test")
    return frame, digest(path), sha


def input_sha256(outputs: list[Cut]) -> str:
    """Hash ordered model inputs, including encoder IDs and masks instead of previews."""
    checksum = hashlib.sha256()
    for output in outputs:
        inputs = [output.input_ids, output.attention_mask] if output.input_ids else output.text
        checksum.update(json.dumps(inputs, ensure_ascii=False).encode() + b"\n")
    return checksum.hexdigest()


def _inspect(
    frame: pd.DataFrame, cfg: DictConfig
) -> tuple[dict[str, Record], dict[str, list[Record]]]:
    """Hash actual model inputs and retain just three examples per slice."""
    settings = cfg.robustness.slices
    texts = frame["text"].tolist()
    labels = frame["label"].tolist()
    summaries: dict[str, Record] = {}
    examples: dict[str, list[Record]] = {}

    def capture(name: str, title: str, outputs: list[Cut], **extra: Any) -> None:
        changed = [i for i, output in enumerate(outputs) if output.changed]
        summaries[name] = dict(
            title=title,
            rows=len(outputs),
            changed=len(changed),
            sha256=input_sha256(outputs),
            **extra,
        )
        # Prefer changed rows and reuse the same example order across levels.
        priority = long_first if name.startswith("truncate_") else order
        changed_set = set(changed)
        picked = sorted(priority, key=lambda i: i not in changed_set)[:3]
        examples[name] = [
            dict(
                row=i,
                label=LABELS[labels[i]],
                before=texts[i],
                after=outputs[i].text,
                changed=outputs[i].changed,
            )
            for i in picked
        ]

    order = sorted(
        range(len(texts)), key=lambda i: hashlib.sha256(f"{settings.seed}:{i}".encode()).digest()
    )
    long_first = sorted(order, key=lambda i: len(texts[i].split()) < max(settings.token_limits) + 6)
    first = [headline_only(t) for t in texts]
    capture(
        "headline", "First sentence", [Cut(s, s != t) for s, t in zip(first, texts, strict=True)]
    )
    for rate in settings.typo_rates:
        edits = [typo_edits(t, rate, settings.seed) for t in texts]
        counts = {
            k: sum(getattr(e, k) for e in edits)
            for k in ("eligible", "affected", "swaps", "deletions", "substitutions")
        }
        capture(
            f"typos_{rate:g}",
            f"Typos · {rate:.0%} of eligible letters",
            [Cut(e.text, e.text != t) for e, t in zip(edits, texts, strict=True)],
            rate=rate,
            **counts,
        )

    for group, names in GROUPS.items():
        cutter = Truncator.for_model(cfg, names[0])
        LOG.info("Checking %s on %d articles", group, len(texts))
        for limit in settings.token_limits:
            outputs = cutter.batch(texts, limit)
            capture(
                f"truncate_{group}_{limit}",
                f"{limit} tokens · {', '.join(names)}",
                outputs,
                models=list(names),
                tokenizer=group,
                revision=cutter.revision,
                requested=limit,
                effective=cutter.effective_limit(limit),
                max_length=cutter.max_length,
                article_chars=cutter.article_chars,
            )
    return summaries, examples


def _period_examples(periods: Periods) -> dict[str, list[Record]]:
    """Compare dated articles of the same class, never imply text was rewritten."""
    examples = {}
    for cohort, rows in periods.rows.groupby("cohort", sort=False):
        pairs = []
        for label in range(3):
            group = rows[rows.label == label]
            early = group[group.period == "earlier"].iloc[0]
            late = group[group.period == "later"].iloc[0]
            pairs.append(
                dict(
                    label=LABELS[label],
                    before=early.text,
                    after=late.text,
                    earlier=early.date,
                    later=late.date,
                    earlier_id=early.huffpost_id,
                    later_id=late.huffpost_id,
                )
            )
        examples[f"time_{cohort}"] = pairs
    return examples


STYLE = """
:root{color-scheme:light dark;--bg:#f2f5f8;--card:white;--ink:#152d40;--muted:#496074;
--line:#d8e1e7;--teal:#00675e;--tint:#e2f5ef;--change:#ffe3a6}
@media(prefers-color-scheme:dark){:root{--bg:#0c1924;--card:#162835;--ink:#eef6ff;
--muted:#bdccde;--line:#364c5f;--teal:#76e2cf;--tint:#153f42;--change:#724718}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.55 system-ui,sans-serif}main{width:min(1100px,96%);margin:auto;padding:28px 0}
header{background:#103247;color:white;padding:32px;border-radius:18px}
h1,h2{line-height:1.2;letter-spacing:-.03em}h1{font-size:clamp(2rem,5vw,3rem);margin:.35em 0}
header b,header a{color:#8fe8d8}a{color:var(--teal)}nav{display:flex;flex-wrap:wrap;gap:16px}
section{margin:36px 0}section>p,footer,small{color:var(--muted)}summary{cursor:pointer;
font-weight:650;padding:16px 20px}summary span{float:right;color:var(--muted);font-weight:400}
details,.scroll{border:1px solid var(--line);background:var(--card);border-radius:12px;margin:10px 0}
article{padding:18px 20px;border-top:1px solid var(--line)}small{font-weight:650}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:8px}
.pair div{padding:14px;background:var(--bg);border-radius:8px;overflow-wrap:anywhere}
.pair div+div{background:var(--tint)}.pair b{display:block;color:var(--teal);font-size:.8rem;margin-bottom:6px}
mark{background:var(--change);color:var(--ink);border-radius:3px}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:10px 16px;white-space:nowrap;border-bottom:1px solid var(--line)}
@media(max-width:730px){.pair{grid-template-columns:1fr}summary span{float:none;display:block}
header,article{padding:16px}}@media print{details{break-inside:auto}article{break-inside:avoid}}
"""


def _highlight(before: str, after: str) -> tuple[str, str]:
    left: list[str] = []
    right: list[str] = []
    for tag, i, j, a, b in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        for out, piece in ((left, before[i:j]), (right, after[a:b])):
            if piece:
                value = escape(piece)
                out.append(value if tag == "equal" else f"<mark>{value}</mark>")
    return "".join(left), "".join(right)


def _panel(name: str, examples: list[Record], title: str, count: str) -> str:
    cards = []
    for e in examples:
        left, right = escape(e["before"]), escape(e["after"])
        if name.startswith("typos"):
            left, right = _highlight(e["before"], e["after"])
        if "row" in e:
            meta = f"AG News · test row {e['row']:,}"
            a, b = "Before", "After"
        else:
            meta = "HuffPost · separate articles"
            a, b = f"Earlier · {e['earlier']}", f"Later · {e['later']}"
        cards.append(f"""<article><small>{meta} · {escape(e["label"])}</small>
        <div class="pair"><div><b>{a}</b>{left}</div><div><b>{b}</b>{right}</div></div></article>""")
    return f"""<details open id="{escape(name)}"><summary>{escape(title)}
    <span>{escape(count)}</span></summary>{"".join(cards)}</details>"""


def _html(manifest: Record, examples: dict[str, list[Record]], periods: Periods) -> str:
    chunks = []
    for prefix, heading, description in [
        (
            "headline",
            "First sentence",
            "AG News merges headlines and descriptions. A single sentence can remain unchanged.",
        ),
        (
            "typos",
            "Typo noise",
            "Highlighted letters show edits. A swap uses two character positions. Deletions appear on the left.",
        ),
        (
            "truncate",
            "Token budgets",
            "The longest examples make the cuts visible. CNN uses WordPiece. Encoder text is decoded for inspection only. Token IDs and masks define the slice. Qwen cuts just the article.",
        ),
    ]:
        panels = "".join(
            _panel(
                name,
                examples[name],
                info["title"],
                f"{info['changed']:,} of {info['rows']:,} changed",
            )
            for name, info in manifest["slices"].items()
            if name.startswith(prefix)
        )
        chunks.append(
            f'<section id="group-{prefix}"><h2>{heading}</h2><p>{description}</p>{panels}</section>'
        )
    times = "".join(
        _panel(f"time_{key}", examples[f"time_{key}"], title, "Earlier / later")
        for key, title in [
            ("full", "Full mapped pool"),
            ("deduplicated", "After Step 2 exclusions"),
        ]
    )
    counts = periods.counts.to_html(index=False, border=0, justify="left")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <link rel="icon" href="data:,"><title>NewsBench · Slice examples</title><style>{STYLE}</style></head>
    <body><main><header><b>NEWSBENCH &nbsp; / &nbsp; INPUT CHECK &nbsp; / &nbsp; SEED {manifest["seed"]}</b>
    <h1>How the articles change</h1><p>Three examples per slice. Expand or collapse any group to compare the text.</p>
    <nav><a href="#group-headline">First sentence</a><a href="#group-typos">Typos</a>
    <a href="#group-truncate">Truncation</a><a href="#periods">Time shift</a></nav></header>
    {"".join(chunks)}<section id="periods"><h2>HuffPost across time</h2>
    <p>The later period starts on {manifest["cutoff"]}. Each period is balanced separately.
    Each pair shows two different articles on the same topic. The source text is unchanged.
    Step 2 excluded {manifest["excluded"]} IDs.</p><div class="scroll">{counts}</div>{times}</section>
    <footer>AG News · HuffPost, News Category Dataset by Rishabh Misra (CC BY 4.0).
    Joined headlines and descriptions. These are input examples without predictions.</footer></main></body></html>"""


def run(cfg: DictConfig) -> Path:
    """Generate deterministic views in memory and persist only audit outputs."""
    import mlflow

    opts = cfg.robustness.slices
    limits, rates = list(opts.token_limits), list(opts.typo_rates)
    if type(opts.seed) is not int or not limits or not rates:
        raise ValueError("Specify an integer seed and nonempty token limits and typo rates")
    if any(type(n) is not int or n < 3 for n in limits) or len(set(limits)) != len(limits):
        raise ValueError("Token limits must be distinct integers >= 3")
    if any(type(r) not in (float, int) or not 0 < r <= 1 for r in rates) or len(set(rates)) != len(
        rates
    ):
        raise ValueError("Typo rates must be distinct fractions in (0, 1]")
    frame, dataset, test_sha = _official(cfg)
    data = load_huffpost(cfg, offline=True)
    folder = Path(opts.leakage_dir)
    excluded = load_exclusions(
        data, folder, ag_manifest_sha256=dataset, primary=cfg.robustness.leakage.primary
    )
    periods = balanced_periods(data, excluded, cutoff=opts.cutoff, seed=opts.seed)
    summaries, examples = _inspect(frame, cfg)
    examples.update(_period_examples(periods))
    root = evaluation_output(cfg, offline=True)
    counts = root / "period_counts.csv"
    ids = root / "period_ids.csv"
    periods.counts.to_csv(counts, index=False)
    periods.rows.drop(columns="text").to_csv(ids, index=False)
    params = dict(
        seed=opts.seed,
        cutoff=opts.cutoff,
        dataset=dataset,
        test_sha256=test_sha,
        huffpost_sha256=data.manifest["raw_sha256"],
        mapping_sha256=data.manifest["mapping_sha256"],
        leakage_sha256=digest(folder / "leakage.json"),
        primary=cfg.robustness.leakage.primary,
    )
    manifest: Record = dict(
        **params,
        rows=len(frame),
        excluded=len(excluded),
        token_limits=limits,
        typo_rates=rates,
        slices=summaries,
        periods=periods.counts.to_dict(orient="records"),
    )
    preview = root / "slice_examples.html"
    preview.write_text(_html(manifest, examples, periods), encoding="utf-8")
    samples = root / "slice_examples.json"
    save_json(samples, examples)
    path = root / "slices_manifest.json"
    manifest["files"] = {p.name: digest(p) for p in (counts, ids, preview, samples)}
    with mlflow.start_run(run_name="robustness-slices") as active:
        manifest["mlflow_run"] = active.info.run_id
        save_json(path, manifest)
        mlflow.log_params(params)
        metrics = {f"{name}.changed": float(item["changed"]) for name, item in summaries.items()}
        for row in periods.counts.itertuples(index=False):
            metrics[f"{row.cohort}.{row.period}.{row.label.replace('/', '_')}"] = float(
                row.selected
            )
        mlflow.log_metrics(metrics)
        for artifact in (path, counts, ids):
            mlflow.log_artifact(str(artifact))
    LOG.info("Preview saved to %s\n%s", preview, periods.counts.to_string(index=False))
    return path


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--set", dest="overrides", action="append", default=[], metavar="key=value")
    args = cli.parse_args()
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(config(False, ["output=runs/slices", *args.overrides]))


if __name__ == "__main__":
    main()

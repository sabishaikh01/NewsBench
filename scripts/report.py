"""Create a self-contained offline comparison report from one completed NewsBench run."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
from html import escape
from pathlib import Path
from statistics import mean
from typing import Any

if __package__ in (None, ""):
    # Keep the documented "python scripts/report.py full" invocation working.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import pareto, reliability_report, robustness_report
from src.evaluation import reliability
from src.evaluation import robustness_report as robustness
from src.evaluation.pareto import Row, card_section, complete, profile_of, timing_metadata
from src.evaluation.pareto import read_rows as rows
from src.utils.config import read_json

ROOT = Path(__file__).resolve().parents[1]
RobustnessReport = robustness.Results | robustness.NotRun
NAMES = {
    "baseline": "TF-IDF + logistic regression",
    "cnn": "Text CNN",
    "bert": "Fine-tuned BERT",
    "lora": "BERT with LoRA",
    "distilbert": "DistilBERT with LoRA",
    "deberta": "DeBERTa-v3-small with LoRA",
    "embed_lr": "MiniLM embeddings + logistic regression",
    "student": "Distilled student",
    "llm_zero": "Zero-shot LLM",
    "llm_few": "Few-shot LLM",
}

STYLE = (
    """
:root {--ink:#142f40;--muted:#496175;--sea:#006e67;--rule:#dce4e6;--pale:#e5f6f1}
*{box-sizing:border-box}
body{margin:0;background:#f4f7f8;color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1140px;margin:auto;padding:32px 24px 64px}
header{background:#102f40;color:white;border-radius:16px;padding:32px 38px}
header p{color:#cee3ed}header h1{letter-spacing:-.04em;font-size:clamp(2rem,4vw,3.3rem);
line-height:1.15;margin:12px 0}
.tag{letter-spacing:.14em;font-size:.78rem;font-weight:750;text-transform:uppercase;color:#71e2cc}
section{margin-top:22px;border:1px solid var(--rule);padding:26px 32px;border-radius:16px;background:white}
h2,h3{letter-spacing:-.025em;margin:0 0 8px;line-height:1.25}
p{margin:8px 0 14px;color:var(--muted)}p:last-child{margin-bottom:0}
.row{display:grid;gap:18px;grid-template-columns:repeat(3,minmax(0,1fr))}
.row div{padding:16px 0 0;margin-top:14px;border-top:1px solid #48606f}
.row strong{font-size:1.85rem;display:block;color:#a3f1dd;line-height:1.25}
.row span{font-size:.9rem;color:#e4edf1}
.scroll{max-width:100%;overflow:auto}
table{width:100%;border-collapse:collapse;font-size:.9rem;font-variant-numeric:tabular-nums}
td,th{padding:12px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--rule)}
thead th{color:var(--muted);font-size:.82rem;background:#f3f7f9;font-weight:600}
th:first-child,td:first-child{text-align:left}
td b{color:var(--sea)}
button,summary{color:var(--sea);font:inherit;font-weight:650;cursor:pointer}
button{border:1px solid #96bcb8;border-radius:20px;padding:6px 13px;background:white}
button[aria-pressed=true]{background:var(--sea);border-color:var(--sea);color:white}
button:hover{border-color:var(--ink)}
button:focus-visible,summary:focus-visible,.scroll:focus-visible{outline:3px solid #dc8100;outline-offset:2px}
#controls{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0 24px}
img{max-width:100%;height:auto;display:block;margin:14px auto}
.note{background:var(--pale);color:#164b46;border-left:4px solid var(--sea);padding:12px 16px}
small,footer{display:block;color:var(--muted);font-size:.84rem;margin-top:16px}
summary{padding:12px 0}
@media(max-width:690px){main{padding:10px}header,section{padding:18px}.row{grid-template-columns:1fr;
gap:0}.row strong{font-size:1.5rem}.row div{margin-top:10px;padding-top:10px}}
@media print{body{background:white}header,header p,.row strong,.row span,.tag{background:white;color:black}
#controls{display:none}.panel[hidden]{display:block}.panel{break-before:page}table{font-size:10px}}
"""
    + pareto.STYLE
    + robustness_report.STYLE
)
SCRIPT = """
const controls=document.getElementById('controls');
const panels=[...document.querySelectorAll('.panel')];
function choose(id){
  for(const panel of panels)panel.hidden=panel.id!==id;
  for(const b of controls.children)b.setAttribute('aria-pressed',String(b.getAttribute('aria-controls')===id));
}
for(const panel of panels){
  const button=document.createElement('button');
  button.textContent=panel.querySelector('h3').textContent;
  button.setAttribute('aria-controls',panel.id);
  button.addEventListener('click',()=>choose(panel.id));
  controls.appendChild(button);
}
choose(panels[0].id);
"""


def png(path: Path, description: str) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img loading="lazy" alt="{escape(description)}" src="data:image/png;base64,{payload}">'


def table(columns: list[str], body: str) -> str:
    headings = "".join(f'<th scope="col">{col}</th>' for col in columns)
    return (
        '<div class="scroll" tabindex="0"><table><thead><tr>'
        f"{headings}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def model_name(row: Row) -> str:
    """Keep simulated scores visibly distinct from actual model results."""
    name = NAMES[row["model"]]
    return f"{name} ({escape(row['backend'])})" if row.get("backend") else name


def summary(values: list[Row]) -> str:
    body = ""
    for row in values:
        name = model_name(row)
        params = f"{int(float(row['params'])):,}" if row["params"] else "—"
        latency = f"{float(row['latency_ms']):.3f}" if row["latency_ms"] else "—"
        body += f"""<tr><th scope="row">{name}</th>
          <td>{float(row["val_macro_f1"]):.5f}</td><td><b>{float(row["macro_f1"]):.5f}</b></td>
          <td>{float(row["accuracy"]):.2%}</td><td>{params}</td>
          <td>{int(row["trainable_params"]):,}</td><td>{float(row["train_seconds"]):.2f}</td>
          <td>{latency}</td></tr>"""
    return table(
        [
            "Model",
            "Val F1",
            "Test F1",
            "Accuracy",
            "Parameters",
            "Trainable",
            "Train (s)",
            "CPU (ms)",
        ],
        body,
    )


def llm_usage(values: list[Row]) -> str:
    """Show prompt costs and parse failures for both prompting strategies."""
    body = ""
    for row in values:
        if not row.get("backend"):
            continue
        counts = (
            "shots",
            "val_unparseable",
            "test_unparseable",
            "input_tokens",
            "output_tokens",
            "cache_hits",
        )
        cells = "".join(f"<td>{int(float(row[k])):,}</td>" for k in counts)
        body += f"""<tr><th scope="row">{model_name(row)}</th>
        {cells}<td>{float(row["cost_usd"]):.8f}</td></tr>"""
    if not body:
        return ""
    headers = [
        "Model",
        "Shots",
        "Unparseable (val)",
        "Unparseable (test)",
        "Input tokens",
        "Output tokens",
        "Cache hits",
        "Cost (USD)",
    ]
    caveat = ""
    if any(row.get("backend") == "mock" for row in values):
        caveat = '<p class="note">Mock responses test the pipeline only and do not measure LLM quality.</p>'
    return f"""<section><h2>LLM responses and usage</h2>{caveat}
    <p>Unparseable answers count as errors. Few-shot examples come from training only.</p>
    {table(headers, body)}</section>"""


def detail(root: Path, row: Row) -> str:
    key = row["model"]
    folder = root / "models" / key
    classes = rows(folder / "classes.csv")
    counts = rows(folder / "confusion.csv")
    by_topic = ""
    for topic, count in zip(classes, counts, strict=True):
        label = topic["topic"]
        other = max(
            (name for name in count if name not in {"true", label}), key=lambda n: int(count[n])
        )
        mistake = f"{escape(other)} ({count[other]})" if int(count[other]) else "None"
        by_topic += f"""<tr><th scope="row">{escape(label)}</th>
        <td>{int(float(topic["support"])):,}</td><td>{float(topic["precision"]):.3f}</td>
        <td>{float(topic["recall"]):.3f}</td><td>{float(topic["f1-score"]):.3f}</td>
        <td>{mistake}</td></tr>"""
    topics = table(
        ["Topic", "Articles", "Precision", "Recall", "F1", "Most frequent error"], by_topic
    )
    if row.get("backend"):
        description = f"""{escape(row["model_id"])} at revision {escape(row["revision"])}.
        Hard answers have no probability or calibration metrics."""
    else:
        description = f"""Expected calibration error changed from <b>{float(row["raw_ece"]):.2%}</b>
        to <b>{float(row["ece"]):.2%}</b> after scaling logits with a temperature of
        {float(row["temperature"]):.3f} fitted on validation data. Lower error is better."""
    image = png(folder / "diagnostics.png", f"{NAMES[key]} test diagnostics")
    return f"""<article class="panel" id="model-{key}">
    <h3>{model_name(row)}</h3>
    <p>{description}</p>
    {topics}{image}</article>"""


def paired(root: Path) -> str:
    path = root / "comparisons.csv"
    if not path.exists() or not (pairs := rows(path)):
        return ""
    body = ""
    for pair in pairs:
        body += f"""<tr><th scope="row">{NAMES[pair["model_a"]]} − {NAMES[pair["model_b"]]}</th>
        <td>{float(pair["macro_f1_delta"]):+.5f}</td>
        <td>[{float(pair["ci_low"]):+.5f}, {float(pair["ci_high"]):+.5f}]</td>
        <td>{float(pair["holm_p"]):.3g}</td></tr>"""
    report = table(["Models", "Macro F1 difference", "95% interval", "Adjusted p"], body)
    return f"""<details><summary>Compare paired test predictions</summary>
    <p>Each difference subtracts the second model’s macro F1 from the first.
    A paired bootstrap interval spanning zero leaves the ranking uncertain.
    The p-values use McNemar’s exact test of correctness with Holm adjustment.
    These comparisons cover test sampling uncertainty for a single training seed.</p>
    {report}</details>"""


def serving(root: Path, target: float) -> str:
    path = root / "benchmark.json"
    if not path.is_file():
        return ""
    bench = json.loads(path.read_text(encoding="utf-8"))
    score = bench["int8_macro_f1"]
    status = "above" if score > target else "at or below"
    shrink = 1 - bench["int8_bytes"] / bench["fp32_bytes"]
    latency = bench["int8_end_to_end"]
    fp = ""
    if "fp32_macro_f1" in bench:
        fp = (
            f"The FP32 ONNX export scored <b>{bench['fp32_macro_f1']:.5f}</b> test macro F1 "
            f"with a median latency of {bench['fp32_end_to_end']['latency_ms']:.3f} ms. "
        )
    active = ""
    if bench.get("default") == "linear":
        active = (
            "<section><h2>Default API model</h2><p>TF-IDF and logistic regression matched "
            "the original classifier on every validation and test article. "
            f"The ONNX model scored <b>{bench['linear_test_macro_f1']:.5f}</b> test macro F1. "
            f"Median CPU time was {bench['linear_end_to_end']['latency_ms']:.3f} ms "
            "per article including preprocessing, excluding HTTP.</p></section>"
        )
    return (
        active
        + f"""<section><h2>Student model · ONNX exports</h2>
    <p class="note">The quantized model scored <b>{score:.5f}</b> test macro F1,
    {status} the {target:.3f} target. The comparison table uses the original student.</p>
    <p>{fp}Quantization reduced the ONNX file from {bench["fp32_bytes"] / 1e6:.2f} MB
    to {bench["int8_bytes"] / 1e6:.2f} MB ({shrink:.1%} smaller).
    The two versions agreed on {bench["label_agreement"]:.2%} of test labels.</p>
    <p>Single-article INT8 inference including tokenization took {latency["latency_ms"]:.3f} ms
    at the median and {latency["p95_ms"]:.3f} ms at the 95th percentile.
    These local CPU timings exclude HTTP overhead.</p></section>"""
    )


def single_results(root: Path) -> list[Row]:
    """Support pre-chart runs using evidence from each original training directory."""
    records = rows(root / "results.csv")
    first = next(row for row in records if row.get("status") != "not run")
    profile = profile_of(read_json(root / "models" / first["model"] / "config.json"))
    for row in records:
        if row.get("status") == "not run":
            continue
        folder = root / "models" / row["model"]
        if "profile" not in row:
            stats = read_json(folder / "stats.json")
            timing = timing_metadata(folder, stats, profile)
            if all(float(row[k]) == stats[k] for k in ("latency_ms", "params") if row[k]):
                row.update({k: str(v) for k, v in timing.items() if v is not None})
    return complete(records, profile)


def render(root: Path, *, saved: RobustnessReport | None = None) -> str:
    records = single_results(root)
    profile = records[0]["profile"]
    if saved is None:
        saved = robustness.load(root, profile)
    elif saved.profile != profile:
        raise ValueError("Training report and robustness profile differ")
    available = [row for row in records if row["status"] != "not run"]
    values = sorted(
        (row for row in available if row["status"] == "measured"),
        key=lambda row: -float(row["val_macro_f1"]),
    )
    folder = root / "models" / available[0]["model"]
    lead = "Mock-only run. No models ranked."
    leader_f1 = "—"
    if values:
        lead = f"<b>{model_name(values[0])}</b> had the highest validation macro F1."
        leader_f1 = f"{float(values[0]['macro_f1']):.5f}"
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    target = float(cfg["eval"]["target"])
    total = sum(int(float(row["support"])) for row in rows(folder / "classes.csv"))
    note = (
        "Small-sample smoke check. Scores cannot establish release quality."
        if profile == "smoke"
        else "Models are ordered by validation macro F1."
    )
    diagnostic = "".join(detail(root, row) for row in available)
    folds = rows(root / "baseline_cv.csv")
    cv = mean(float(x["macro_f1"]) for x in folds)
    embedding_timing = (
        "MiniLM timing includes encoding the training articles and fitting logistic regression."
        if any(row["model"] == "embed_lr" for row in values)
        else ""
    )
    attention = ""
    if (root / "attention.png").exists():
        attention = (
            "<details><summary>Inspect BERT attention on one article</summary>"
            "<p>These weights describe internal token interactions. They cannot establish "
            "which tokens caused a prediction.</p>"
            + png(root / "attention.png", "BERT final layer attention averaged over heads")
            + "</details>"
        )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <link rel="icon" href="data:,">
    <title>AG News · NewsBench model comparison</title><style>{STYLE}</style></head>
    <body><main><header><div class="tag">NewsBench &nbsp; / &nbsp; {escape(profile)} run</div>
    <h1>AG News topic classification</h1>
    <p>Four English news topics · Seed {int(cfg["seed"])} · {note}</p>
    <div class="row"><div><strong>{total:,}</strong><span>Held-out articles</span></div>
    <div><strong>{leader_f1}</strong><span>Test macro F1 for the validation leader</span></div>
    <div><strong>{target:.3f}</strong><span>Macro F1 target to exceed</span></div></div></header>
    <section><h2>Model comparison</h2><p>{lead} This metric gives each topic equal weight.</p>
    {summary(values) if values else ""}
    <small>CPU latency is the median for one article including text processing.
    Neural training times include epoch validation and exclude tokenization and teacher inference.
    TF-IDF timing includes fitting the vocabulary. {embedding_timing}</small>
    <p>The TF-IDF pipeline averaged <b>{cv:.5f}</b> macro F1 across
    {len(folds)} stratified training folds.</p>{paired(root)}</section>
    {pareto.section(records, profile)}{llm_usage(available)}
    {robustness_report.section(saved)}
    <section><h2>Topic errors and calibration</h2>
    <div id="controls" role="group" aria-label="Select model diagnostics"></div>
    {diagnostic}{attention}</section>{serving(root, target)}
    <footer>AG News · Historical English news · Topic classification does not verify article claims.</footer>
    </main><script>{SCRIPT}</script></body></html>"""


def _seed_row(row: Row) -> list[str]:
    """Show sampling variability only for models with repeated measurements."""
    once = int(row["n_runs"]) == 1
    seeds = ", ".join(str(int(seed)) for seed in row["seeds"].split(","))

    def score(metric: str) -> str:
        value = f"{float(row[metric + '_mean']):.5f}"
        return value if once else f"{value} ± {float(row[metric + '_std']):.5f}"

    reference = row["model"] == "baseline"
    return [
        model_name(row),
        f"{seeds} (run once)" if once else seeds,
        score("val_macro_f1"),
        score("macro_f1"),
        "Reference" if reference else f"{float(row['delta_vs_baseline']):+.5f}",
        "—" if reference else f"[{float(row['ci_low']):+.5f}, {float(row['ci_high']):+.5f}]",
    ]


def write_multiseed(
    root: Path, manifest: dict[str, Any], *, saved: RobustnessReport | None = None
) -> None:
    """Publish matching HTML and Markdown from the validation-ranked results."""
    profile = "smoke" if manifest["smoke"] else "full"
    if saved is None:
        saved = robustness.load(root, profile)
    elif profile != saved.profile:
        raise ValueError("Multi-seed run and robustness profile differ")
    records = complete(rows(root / "results.csv"), profile)
    values = sorted(
        (row for row in records if row["status"] == "measured"),
        key=lambda row: -float(row["val_macro_f1_mean"]),
    )
    columns = ["Model", "Seeds", "Validation F1", "Test F1", "Δ vs baseline", "Paired 95% CI"]
    cells = [_seed_row(row) for row in values]
    title = "AG News · Multi-seed comparison"
    counts = {part: int(manifest["splits"][part]["rows"]) for part in ("train", "val", "test")}
    source = (
        f"All runs share split seed {int(manifest['split_seed'])} and the same ordered articles "
        "from data/processed."
    )
    caveats = []
    if manifest["smoke"]:
        caveats.append("Smoke check only. Each split uses a fixed, class-balanced subset.")
    if any(row["status"] == "mock" for row in records):
        caveats.append("Mock LLM responses check the pipeline and are excluded from rankings.")
    warning = " ".join(caveats)
    notes = [
        "Models are ranked by mean validation macro-F1. Repeated runs show the arithmetic "
        "mean ± sample standard deviation across seeds. Models run once have no estimated "
        "seed variation.",
        "Δ is mean test macro-F1 minus the TF-IDF baseline score. Positive values favor the "
        "listed model. An interval containing zero leaves the direction uncertain.",
        f"The paired bootstrap uses {int(values[0]['resamples']):,} resamples and fixed seed "
        f"{int(values[0]['bootstrap_seed'])}. Each draw samples test rows with replacement "
        "and uses those same indices for every model, seed and the baseline. The 2.5th and "
        "97.5th percentiles of the mean differences give pointwise 95% confidence intervals. "
        "These intervals measure test sampling uncertainty conditional on the fitted runs.",
    ]
    hashes = {
        "Source manifest SHA-256": escape(manifest["dataset"]),
        "Test file SHA-256": escape(manifest["splits"]["test"]["sha256"]),
        "Evaluated test rows SHA-256": escape(manifest["splits"]["test"]["view_sha256"]),
    }
    body = "".join(
        f'<tr><th scope="row">{name}</th>' + "".join(f"<td>{x}</td>" for x in scores) + "</tr>"
        for name, *scores in cells
    )
    stats = "".join(
        f"<div><strong>{size:,}</strong><span>{label} articles</span></div>"
        for size, label in zip(counts.values(), ("Training", "Validation", "Test"), strict=True)
    )
    notice = f'<p class="note">{warning}</p>' if warning else ""
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <link rel="icon" href="data:,">
    <title>{title}</title><style>{STYLE}code{{overflow-wrap:anywhere}}</style></head>
    <body><main><header><div class="tag">NewsBench &nbsp; / &nbsp; {profile} profile</div>
    <h1>{title}</h1><p>{source}</p><div class="row">{stats}</div></header>
    <section><h2>Macro-F1 across training seeds</h2>{notice}<p>{notes[0]}</p>
    {table(columns, body)}<small>{notes[1]}</small></section>
    {pareto.section(records, profile)}
    {robustness_report.section(saved)}
    <section><h2>Paired test comparison</h2><p>{notes[2]}</p>
    <details><summary>Verify the fixed dataset</summary>
    {"".join(f"<p>{key}<br><code>{value}</code></p>" for key, value in hashes.items())}
    </details></section></main></body></html>"""
    lines = [
        f"# {title}",
        "",
        source,
        f"Training {counts['train']:,} · Validation {counts['val']:,} · Test {counts['test']:,}",
        "",
        f"**{warning}**" if warning else "",
        "",
        notes[0],
        "",
        "| " + " | ".join(columns) + " |",
        "|---|---|---:|---:|---:|---:|",
        *("| " + " | ".join(row) + " |" for row in cells),
        "",
        notes[1],
        "",
        notes[2],
        "",
        "[Summary CSV](results.csv) · [Individual runs CSV](per_seed.csv) · "
        "[Run manifest](manifest.json)",
        "",
        card_section(records),
        "",
        robustness.card_section(saved),
        "",
        "## Fixed dataset",
        "",
        *(f"- {key} `{value}`" for key, value in hashes.items()),
        "",
    ]
    markdown = "\n".join(lines)
    if manifest.get("kind") == "combined-fitted-model-comparison" and profile == "full":
        # combine_expanded renders in a temporary child of the expanded run.
        source_dir = root
        parent = root.parent / "manifest.json"
        if parent.is_file() and read_json(parent) == manifest:
            source_dir = root.parent
        html, markdown = reliability_report.attach(html, markdown, reliability.load(source_dir))
    (root / "report.html").write_text(html, encoding="utf-8")
    (root / "MODEL_CARD.md").write_text(markdown, encoding="utf-8")


def write_robustness(
    root: Path, profile: str, leakage_path: Path | None = None, *, discover: bool = False
) -> tuple[Path, Path]:
    """Refresh a completed benchmark or publish a standalone evaluation directory."""
    saved = (
        robustness.latest(root, profile, leakage_path)
        if discover
        else robustness.load(root, profile, leakage_path)
    )
    if saved is None:
        raise FileNotFoundError(root / "robustness.json")
    html, card = root / "report.html", root / "MODEL_CARD.md"
    if (root / "per_seed.csv").is_file() and (root / "manifest.json").is_file():
        write_multiseed(root, read_json(root / "manifest.json"), saved=saved)
        return html, card
    if (root / "results.csv").is_file() and (root / "baseline_cv.csv").is_file():
        page = render(root, saved=saved)
    else:
        # A separate robustness output has no comparison charts or model diagnostics.
        page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <link rel="icon" href="data:,">
        <title>NewsBench · {profile.capitalize()} robustness</title><style>{STYLE}</style></head>
        <body><main><header><div class="tag">NewsBench &nbsp; / &nbsp; {profile} profile</div>
        <h1>AG News topic classification</h1>
        <p>Test articles, text perturbations and external news sources</p></header>
        {robustness_report.section(saved)}</main></body></html>"""
    markdown = robustness.update_card(card, saved)
    html.write_text(page, encoding="utf-8")
    card.write_text(markdown, encoding="utf-8")
    return html, card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["full", "smoke"], nargs="?", default="full")
    parser.add_argument("--run-dir", type=Path, help="Existing output folder to render")
    parser.add_argument(
        "--reliability-only",
        action="store_true",
        help="Refresh just the latest expanded full report and card reliability sections",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Also update reports/full if its eight-model comparison matches",
    )
    parser.add_argument(
        "--leakage-dir", type=Path, help="Step 2 folder for a legacy robustness JSON"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.reliability_only:
        from scripts.expanded import choose_root

        root = choose_root(False, resume=True)
        if args.profile != "full" or (args.run_dir and args.run_dir.resolve() != root.resolve()):
            parser.error("--reliability-only requires the latest full expanded run")
        reliability_report.refresh(root, ROOT / "reports/full" if args.publish else None)
        return
    if args.publish:
        parser.error("--publish requires --reliability-only")
    root = args.run_dir or ROOT / "runs" / args.profile
    direct = (root / "robustness.json").is_file()
    suite = (root / "per_seed.csv").is_file() and (root / "manifest.json").is_file()
    discover = (args.profile == "full" and args.run_dir is None) or (
        not direct and (args.profile == "full" or suite)
    )
    if discover or direct:
        audit = args.leakage_dir / "leakage.json" if args.leakage_dir else None
        page, card = write_robustness(root, args.profile, audit, discover=discover)
        logging.info("Updated %s and %s", page, card)
        return
    output = root / "report.html"
    output.write_text(render(root), encoding="utf-8")
    logging.info("Saved offline report to %s", output)


if __name__ == "__main__":
    main()

"""Create a self-contained offline comparison report from one completed NewsBench run."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "baseline": "TF-IDF + logistic regression",
    "cnn": "Text CNN",
    "bert": "Fine-tuned BERT",
    "lora": "BERT with LoRA",
    "student": "Distilled student",
}
Row = dict[str, str]

STYLE = """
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


def rows(path: Path) -> list[Row]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def png(path: Path, description: str) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img loading="lazy" alt="{escape(description)}" src="data:image/png;base64,{payload}">'


def table(columns: list[str], body: str) -> str:
    headings = "".join(f'<th scope="col">{col}</th>' for col in columns)
    return (
        '<div class="scroll" tabindex="0"><table><thead><tr>'
        f"{headings}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def summary(values: list[Row]) -> str:
    body = ""
    for row in values:
        name = NAMES[row["model"]]
        body += f"""<tr><th scope="row">{name}</th>
          <td>{float(row["val_macro_f1"]):.5f}</td><td><b>{float(row["macro_f1"]):.5f}</b></td>
          <td>{float(row["accuracy"]):.2%}</td><td>{int(row["params"]):,}</td>
          <td>{int(row["trainable_params"]):,}</td><td>{float(row["train_seconds"]):.2f}</td>
          <td>{float(row["latency_ms"]):.3f}</td></tr>"""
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
    image = png(
        folder / "diagnostics.png", f"{NAMES[key]} confusion counts and accuracy by confidence bin"
    )
    return f"""<article class="panel" id="model-{key}">
    <h3>{NAMES[key]}</h3>
    <p>Expected calibration error changed from <b>{float(row["raw_ece"]):.2%}</b>
    to <b>{float(row["ece"]):.2%}</b> after scaling logits with a temperature of
    {float(row["temperature"]):.3f} fitted on validation data. Lower error is better.</p>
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


def render(root: Path) -> str:
    values = sorted(rows(root / "results.csv"), key=lambda row: -float(row["val_macro_f1"]))
    best = values[0]
    folder = root / "models" / best["model"]
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    target = float(cfg["eval"]["target"])
    total = sum(int(float(row["support"])) for row in rows(folder / "classes.csv"))
    note = (
        "Small-sample smoke check. Scores cannot establish release quality."
        if root.name == "smoke"
        else "Models are ordered by validation macro F1."
    )
    diagnostic = "".join(detail(root, row) for row in values)
    folds = rows(root / "baseline_cv.csv")
    cv = mean(float(x["macro_f1"]) for x in folds)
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
    <title>AG News · NewsBench model comparison</title><style>{STYLE}</style></head>
    <body><main><header><div class="tag">NewsBench &nbsp; / &nbsp; {escape(root.name)} run</div>
    <h1>AG News topic classification</h1>
    <p>Four English news topics · Seed {int(cfg["seed"])} · {note}</p>
    <div class="row"><div><strong>{total:,}</strong><span>Held-out articles</span></div>
    <div><strong>{float(best["macro_f1"]):.5f}</strong><span>Test macro F1 for the validation leader</span></div>
    <div><strong>{target:.3f}</strong><span>Macro F1 target to exceed</span></div></div></header>
    <section><h2>Model comparison</h2><p><b>{NAMES[best["model"]]}</b> had the highest
    validation macro F1. This metric gives each topic equal weight.</p>
    {summary(values)}
    <small>CPU latency is the median for one article including text processing.
    Neural training times include epoch validation and exclude tokenization and teacher inference.
    The logistic regression time includes fitting the vocabulary.</small>
    <p>The logistic regression pipeline averaged <b>{cv:.5f}</b> macro F1 across
    {len(folds)} stratified training folds.</p>{paired(root)}</section>
    <section><h2>Topic errors and calibration</h2>
    <div id="controls" role="group" aria-label="Select model diagnostics"></div>
    {diagnostic}{attention}</section>{serving(root, target)}
    <footer>AG News · Historical English news · Topic classification does not verify article claims.</footer>
    </main><script>{SCRIPT}</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["full", "smoke"], nargs="?", default="full")
    root = ROOT / "runs" / parser.parse_args().profile
    logging.basicConfig(level=logging.INFO)
    output = root / "report.html"
    output.write_text(render(root), encoding="utf-8")
    logging.info("Saved offline report to %s", output)


if __name__ == "__main__":
    main()

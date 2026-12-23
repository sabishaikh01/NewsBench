"""Standalone, CPU-only NewsBench Space. Importing this module starts no server."""

from __future__ import annotations

import base64
import csv
import io
import os
from functools import partial
from html import escape
from pathlib import Path

from src.inference.predictor import MAX_BATCH, MAX_CHARS, Prediction, Predictor

# Set these before Gradio initializes its telemetry and Hub clients.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr

BUNDLE = Path(__file__).resolve().parent / "bundle"
PREDICTOR = Predictor(BUNDLE)
EXAMPLES = {
    "World": "World leaders met in Geneva to negotiate a ceasefire and discuss the peace agreement.",
    "Sports": "The team scored twice in the second half to win the football championship.",
    "Business": (
        "Shares rose after the company reported stronger quarterly earnings "
        "and raised its profit forecast."
    ),
    "Sci/Tech": (
        "Scientists unveiled a new computer chip that speeds up wireless "
        "communication between devices."
    ),
}


def predict_article(text: str) -> Prediction:
    """Return the same prediction object as the API, including nullable reliability."""
    return PREDICTOR.predict([text.strip()])[0]


def predict_batch(text: str) -> list[Prediction]:
    """Preserve input order. Empty separator lines are not articles."""
    articles = [line.strip() for line in text.splitlines() if line.strip()]
    if not 1 <= len(articles) <= MAX_BATCH:
        raise ValueError(f"Enter 1 to {MAX_BATCH} articles, one per line.")
    return PREDICTOR.predict(articles)


HEADER = """
<header class="mast">
  <div class="brand">
    <svg width="43" height="43" viewBox="0 0 44 44" fill="none" aria-hidden="true">
      <rect width="44" height="44" rx="12" fill="#5146d8"/>
      <g stroke="white" stroke-width="1.8">
        <circle cx="22" cy="22" r="13.3"/><ellipse cx="22" cy="22" rx="6" ry="13.3"/>
        <path d="M9 22h26M12 13.5Q22 19 32 13.5M12 30.5Q22 25 32 30.5"/>
      </g>
    </svg>
    <h1>NewsBench</h1>
  </div>
  <a href="https://github.com/sabishaikh01/NewsBench" target="_blank" rel="noopener noreferrer">
    GitHub <span aria-hidden="true">↗</span>
  </a>
</header>
<p class="intro">A TF-IDF + logistic regression topic classifier trained on AG News
(2004–2005 era news). <strong>Topic labels do not verify facts.</strong></p>
"""
LIMITS = """
<aside class="limits">
  <h3>How to read the flags</h3>
  The reliability flags are measured triage hints, not guarantees. On AG News-like text,
  prediction sets cover about <b>90%</b> of true labels. On a different news source
  (HuffPost), coverage fell to about <b>60%</b>. The out-of-distribution flag does
  not reliably detect a shifted source (AUROC about <b>0.79</b>).
</aside>
"""
UNAVAILABLE = '<p class="unavailable">Reliability unavailable for this bundle.</p>'


def _yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def _panel(prediction: Prediction) -> str:
    r = prediction.reliability
    if r is None:
        return UNAVAILABLE
    fields = (
        ("prediction_set", "Prediction set", ", ".join(r.prediction_set) or "Empty"),
        ("needs_review", "Needs review", _yes_no(r.needs_review)),
        ("ood_score", "OOD score", f"{r.ood_score:.4f}"),
        ("ood_flag", "OOD flag", _yes_no(r.ood_flag)),
    )
    pairs = "".join(
        f'<div title="{key}"><dt>{label}</dt><dd>{escape(value)}</dd></div>'
        for key, label, value in fields
    )
    return f"""
    <section class="signals">
      <h3>Reliability</h3><dl>{pairs}</dl>
      <p>The OOD score is the highest probability. Lower scores are more unusual.</p>
    </section>
    """


def classify(text: str) -> str:
    """Render accessible probability bars with numeric labels for all four topics."""
    try:
        result = predict_article(text)
    except ValueError as exc:
        return f'<p class="invalid" role="alert">{escape(str(exc))}</p>'
    bars = []
    for label, p in result.probabilities.items():
        style = "winner" if label == result.label else "other"
        bars.append(f"""
            <div class="bar {style}">
              <span>{escape(label)}</span>
              <div class="track" aria-hidden="true"><i style="width:{p:.5%}"></i></div>
              <span>{p:.2%}</span>
            </div>""")
    return f"""
    <article class="result" aria-live="polite">
      <div class="eyebrow">Predicted topic</div>
      <h2>{escape(result.label)}<span>{result.confidence:.2%}</span></h2>
      <h3>Calibrated probabilities</h3>
      {"".join(bars)}
      {_panel(result)}
    </article>"""


def classify_batch(text: str) -> str:
    """Build the table and download from the same rows, without saving user text."""
    try:
        results = predict_batch(text)
    except ValueError as exc:
        return f'<p class="invalid" role="alert">{escape(str(exc))}</p>'
    header = ["Article", "Topic", "Confidence"]
    available = all(item.reliability is not None for item in results)
    if available:
        header.extend(["Prediction set", "Needs review", "OOD score", "OOD flag"])
    rows = []
    for i, item in enumerate(results, 1):
        row = [str(i), item.label, f"{item.confidence:.2%}"]
        r = item.reliability
        if available and r is not None:
            row.extend(
                [
                    ", ".join(r.prediction_set) or "Empty",
                    _yes_no(r.needs_review),
                    f"{r.ood_score:.4f}",
                    _yes_no(r.ood_flag),
                ]
            )
        rows.append(row)

    # At most 32 small rows. An inline CSV needs no public file route or temp directory.
    stream = io.StringIO(newline="")
    csv.writer(stream).writerows([header, *rows])
    encoded = base64.b64encode(stream.getvalue().encode()).decode("ascii")
    columns = "".join(f'<th scope="col">{name}</th>' for name in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"""
    <section class="batch-result" aria-live="polite">
      <div class="mast"><h3>Results ({len(rows)})</h3>
        <a href="data:text/csv;charset=utf-8;base64,{encoded}" download="newsbench.csv">
          Download CSV ↓
        </a>
      </div>
      {"" if available else UNAVAILABLE}
      <div class="scroll"><table><thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table></div>
    </section>"""


def _example(text: str) -> tuple[str, str]:
    return text, classify(text)


def build_app() -> gr.Blocks:
    """Create the two views without launching a server or enabling remote services."""
    with gr.Blocks(title="NewsBench · News topic classifier", analytics_enabled=False) as app:
        gr.HTML(HEADER, apply_default_css=False)
        with gr.Tabs():
            with gr.Tab("Single article"), gr.Row(elem_id="workspace"):
                with gr.Column(min_width=300, elem_id="editor"):
                    gr.HTML('<h2 class="section-title">Article text</h2>', apply_default_css=False)
                    text = gr.Textbox(
                        value=EXAMPLES["World"],
                        label="Article text",
                        show_label=False,
                        container=False,
                        lines=6,
                        max_lines=12,
                        placeholder="Paste a news headline or article…",
                    )
                    gr.HTML(
                        f'<p class="caption">Up to {MAX_CHARS:,} characters</p>',
                        apply_default_css=False,
                    )
                    submit = gr.Button("Classify article", variant="primary")
                    gr.HTML('<h3 class="try">Try an example</h3>', apply_default_css=False)
                    with gr.Row(elem_id="samples"):
                        samples = [gr.Button(k, min_width=68, size="sm") for k in EXAMPLES]
                with gr.Column(min_width=300, elem_id="output"):
                    result = gr.HTML(classify(EXAMPLES["World"]), apply_default_css=False)
                submit.click(classify, text, result, show_progress="hidden")
                for button, example in zip(samples, EXAMPLES.values(), strict=True):
                    button.click(
                        partial(_example, example), outputs=[text, result], show_progress="hidden"
                    )
            with gr.Tab("Batch"), gr.Column(elem_id="many"):
                gr.HTML(
                    f'<h2 class="section-title">One article per line</h2>'
                    f'<p class="caption">Up to {MAX_BATCH} articles · {MAX_CHARS:,} characters '
                    "each · Blank lines are skipped</p>",
                    apply_default_css=False,
                )
                articles = gr.Textbox(
                    label="Articles",
                    show_label=False,
                    container=False,
                    lines=6,
                    max_lines=16,
                    placeholder="Paste articles here, one per line…",
                )
                run = gr.Button("Classify batch", variant="primary")
                table = gr.HTML(apply_default_css=False, elem_id="batch-output")
                run.click(classify_batch, articles, table, show_progress="hidden")
        gr.HTML(LIMITS, apply_default_css=False)
    return app


# Hide the previous answer immediately on edits, without sending keystrokes to the server.
ON_LOAD = """
() => {
    document.addEventListener("input", event => {
        if (event.target.matches("textarea")) {
            event.target.closest("#workspace, #many")?.classList.add("edited");
        }
    });
    document.addEventListener("click", event => {
        event.target.closest("button")?.closest("#workspace, #many")?.classList.remove("edited");
    });
}
"""

CSS = """
.gradio-container {
    --ink:#17213a; --muted:#53617b; --accent:#493fca; --edge:#dce1ec; --surface:#fff;
    --tint:#f1f3fc; --rail:#e8ecf4; --minor:#8793b9; --warn:#a63324;
    max-width:min(1080px,100%)!important; min-width:0!important; margin:auto!important;
    padding:0!important;
    color:var(--ink); font-family:system-ui,sans-serif;
}
.gradio-container .main {min-width:0!important;padding:clamp(14px,4vw,36px)!important}
.gradio-container .block:has(.html-container),.gradio-container .html-container {padding:0!important}
.gradio-container button[role=tab] {font-size:15px;font-weight:600}
.gradio-container button[role=tab][aria-selected=true] {color:var(--accent);border-color:var(--accent)}
.dark .gradio-container, .gradio-container.dark {
    --ink:#edf1ff; --muted:#b1bad0; --accent:#b4acff; --edge:#39435b; --surface:#192134;
    --tint:#202b44; --rail:#343f59; --minor:#95a2ce; --warn:#ffa895;
}
.mast,.brand,.result h2 {display:flex; align-items:center; justify-content:space-between; gap:12px}
.mast h1,.section-title,.result h2,.gradio-container h3 {margin:0;color:var(--ink);line-height:1.3}
.mast h1 {font-size:30px;font-weight:760;letter-spacing:-1.25px}
.mast a {color:var(--accent); font-weight:650; text-decoration:none; font-size:14px;white-space:nowrap;
    border:1px solid var(--edge); padding:8px 13px; border-radius:9px; background:var(--surface)}
.mast a:hover {text-decoration:underline}
.intro,.limits,.signals p,.caption,.unavailable {color:var(--muted);line-height:1.55}
.intro {font-size:15px;margin:14px 0 4px}
.section-title {font-size:21px;font-weight:700;letter-spacing:-.4px}
.gradio-container h3 {font-size:15px;font-weight:650}
#workspace {gap:20px;align-items:stretch}
#workspace.edited #output > *,#many.edited #batch-output {display:none}
#workspace.edited #output::after {content:"Select Classify article to see the new result.";
    color:var(--muted);font-size:15px}
#workspace,#many {margin-top:12px}
#editor,#output,#many {border:1px solid var(--edge);padding:24px;border-radius:18px;
    background:var(--surface);box-shadow:0 4px 14px rgba(20,31,61,.045)}
#editor,#many {gap:15px}
#editor .block:has(textarea),#many .block:has(textarea) {border:0;background:transparent}
#editor textarea,#many textarea {background:var(--surface);border:1px solid var(--edge);
    border-radius:12px;font-size:16px;padding:14px;color:var(--ink);line-height:1.6}
#editor textarea:focus,#many textarea:focus {outline:2px solid var(--accent);outline-offset:-2px}
#editor .caption {text-align:right;margin-top:-8px}
.caption,.signals p,.unavailable {font-size:13px;margin:4px 0 0}
#editor button.primary,#many button.primary {background:#5146d8; color:white;min-height:46px;
    border:0;border-radius:10px; font-weight:650;font-size:16px;box-shadow:none}
#editor button.primary:hover,#many button.primary:hover {background:#4036ba}
#samples {gap:8px}
#samples button {color:var(--accent);background:var(--tint);padding:10px 5px;
    border:1px solid transparent;border-radius:9px;font-size:14px;box-shadow:none}
#samples button:hover {border-color:var(--accent)}
.try {padding-top:8px}
.eyebrow {color:var(--muted);font-size:13px;font-weight:650;letter-spacing:.06em;text-transform:uppercase}
.result h2 {letter-spacing:-1px;font-size:31px;margin:3px 0 20px;font-weight:730}
.result h2 span {font-size:23px;color:var(--accent);letter-spacing:-.5px}
.result,.batch-result {font-variant-numeric:tabular-nums;color:var(--ink)}
.bar {display:grid;grid-template-columns:68px 1fr 68px;gap:10px;align-items:center;
    margin-top:12px;font-size:14px;color:var(--muted)}
.bar span:last-child {text-align:right}
.track,.track i {display:block;height:9px;border-radius:6px;background:var(--rail)}
.track i {background:var(--minor)}
.winner {font-weight:700;color:var(--accent)}
.winner i {background:var(--accent)}
.signals,.unavailable {border-top:1px solid var(--edge);margin-top:21px;padding-top:16px}
.signals dl {display:grid;grid-template-columns:1fr 1fr;gap:13px 30px;margin:16px 0}
.signals dl div {display:flex;align-items:center;justify-content:space-between;gap:4px;flex-wrap:wrap}
.signals dt {font-size:13px;color:var(--muted)}
.signals dd {font-size:14px;font-weight:650;margin:0}
.limits {font-size:14px;background:var(--tint);padding:16px 22px;border-radius:14px;margin-top:6px}
.limits h3 {margin-bottom:5px}
.limits b,.intro strong {color:var(--ink);font-weight:620}
.invalid {color:var(--warn);font-weight:600}
.scroll {overflow-x:auto;margin-top:14px;max-height:440px}
.batch-result table {width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}
.batch-result th,.batch-result td {text-align:left;padding:11px;border-bottom:1px solid var(--edge)}
.batch-result th {background:var(--tint);position:sticky;top:0}
@media(max-width:700px) {
    #editor,#output,#many {padding:16px;min-width:0!important;width:100%}
    #workspace {flex-direction:column}
    #samples button {flex-basis:40%!important}
    .signals dl {grid-template-columns:1fr}
    .mast h1 {font-size:24px}
    .mast a {padding:7px 9px}
    .limits {padding:16px}
}
"""


if __name__ == "__main__":
    if os.environ.get("SYSTEM") == "spaces":
        # Gradio 6.33 uses the Space ID to fetch Hub metadata and hosted fonts.
        # Use the standalone frontend in this process while keeping the Space's port.
        os.environ.pop("SPACE_ID", None)
        os.environ.setdefault("GRADIO_SERVER_NAME", "0.0.0.0")
    build_app().launch(
        theme=gr.themes.Base(
            primary_hue="indigo", font=["system-ui", "sans-serif"], font_mono=["monospace"]
        ),
        css=CSS,
        js=ON_LOAD,
        footer_links=[],
        run_history=False,
        share=False,
        ssr_mode=False,
        pwa=False,
        enable_monitoring=False,
    )

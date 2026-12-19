"""Self-contained, progressively disclosed tables for the saved robustness measurements."""

from __future__ import annotations

from html import escape

from src.evaluation.robustness_report import (
    COHORTS,
    TOPICS,
    NotRun,
    Results,
    Row,
    audit_summary,
    score,
)

STYLE = """
#robustness{--loss:184,87,26;--gain:5,129,122;--accent:#975018;scroll-margin-top:14px}
#robustness h2{font-size:1.85rem;letter-spacing:-.04em}
#robustness h3{font-size:1.22rem;margin-top:30px}
#robustness .rb-kicker{color:var(--sea);text-transform:uppercase;letter-spacing:.12em;
font-size:.76rem;font-weight:750;margin-bottom:7px}
#robustness .rb-notice{border-left:4px solid var(--accent);background:rgba(var(--loss),.085);
color:var(--ink);padding:12px 15px;border-radius:3px 9px 9px 3px}
#robustness nav{display:flex;flex-wrap:wrap;gap:10px 22px;margin-top:18px}
#robustness a{color:var(--sea);font-weight:650;text-underline-offset:4px}
#robustness caption{text-align:left;font-weight:650;font-size:.85rem;padding:10px 0;color:var(--muted)}
#robustness .scroll{border-radius:6px;scrollbar-width:thin}
#robustness th,#robustness td{padding:10px 9px;font-size:.84rem}
#robustness tbody th{font-weight:650}
#robustness tbody tr:hover{background:var(--wash)}
#robustness .rb-grid td{border:2px solid var(--paper);padding:9px;border-radius:7px}
#robustness .rb-grid td strong{font-size:.91rem;display:block}
#robustness .rb-grid td span{display:block;font-size:.77rem}
#robustness .rb-grid td:first-of-type{background:var(--wash)}
#robustness .rb-grid tbody th,#robustness .rb-topics tbody th{
position:sticky;left:0;background:var(--paper);z-index:1}
#robustness .rb-grid tr:hover th,#robustness .rb-topics tr:hover th{background:var(--wash)}
#robustness .rb-key{display:flex;gap:10px 20px;flex-wrap:wrap;align-items:center;font-size:.86rem}
#robustness .rb-key span:before{content:"";display:inline-block;width:12px;height:12px;
border-radius:3px;margin-right:6px;vertical-align:-1px;background:rgba(var(--loss),.30)}
#robustness .rb-key span+span:before{background:rgba(var(--gain),.30)}
#robustness .rb-audit{display:grid;grid-template-columns:minmax(220px,.8fr) minmax(420px,1.2fr);
align-items:center;gap:16px 28px;padding:18px 20px;border:1px solid var(--rule);border-radius:12px;margin:16px 0}
#robustness .rb-audit p{font-size:.9rem}
#robustness .rb-audit th,#robustness .rb-audit td{padding:7px 8px}
#robustness details{border-top:1px solid var(--rule)}
#robustness details[open]{padding-bottom:14px}
#robustness summary{padding:13px 3px}
#robustness summary span{float:right;color:var(--muted);font-weight:450;font-size:.88rem}
#robustness .rb-missing{background:var(--wash);padding:11px 15px;border-radius:8px;margin:16px 0 0}
#robustness .rb-missing strong{color:var(--ink)}
#robustness .rb-method{font-size:.89rem}
#robustness .rb-note{padding:16px 20px;border-radius:10px;background:var(--wash);margin-top:22px}
#robustness .rb-note h3{margin-top:0;font-size:1.05rem}
#robustness .rb-note p{font-size:.93rem}
@media screen and (prefers-color-scheme:dark){
#robustness{--loss:248,153,83;--gain:65,213,190;--accent:#f8b376}}
@media(max-width:920px){#robustness .rb-audit{grid-template-columns:minmax(0,1fr)}}
@media(max-width:560px){#robustness summary span{float:none;display:block}
#robustness .rb-audit{padding:12px}#robustness h2{font-size:1.55rem}}
@media print{#robustness .scroll{overflow:visible}#robustness th,#robustness td{font-size:9px;padding:4px}
#robustness tr{break-inside:avoid}#robustness nav{display:none}}
"""


def _table(
    report: Results, caption: str, columns: list[str], rows: list[str], style: str = ""
) -> str:
    heads = "".join(f'<th scope="col">{escape(col)}</th>' for col in columns)
    return f"""<div class="scroll" tabindex="0" role="region" aria-label="{escape(caption)}">
    <table class="{style}"><caption>{report.profile.capitalize()} profile · {escape(caption)}</caption>
    <thead><tr>{heads}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>"""


def _label(key: str) -> str:
    if key == "clean":
        return "Clean"
    if key == "headline":
        return "First sentence"
    if key.startswith("truncate_"):
        return f"{int(key.removeprefix('truncate_'))} tokens"
    if key.startswith("typos_"):
        return f"Typos {float(key.removeprefix('typos_')) * 100:g}%"
    if key.startswith("huffpost_"):
        view = "De-duplicated" if "deduplicated" in key else "Full mapped"
        for period in ("earlier", "later"):
            if key.endswith("_" + period):
                view += " · " + period
        return "HuffPost · " + view
    return key


def _tile(row: Row | None) -> str:
    if row is None:
        return "<td>—</td>"
    if row["slice"] == "clean":
        return f"<td><strong>{row['macro_f1']:.5f}</strong><span>Reference</span></td>"
    drop = float(row["drop"])
    tone = "loss" if drop > 0 else "gain"
    opacity = min(0.30, abs(drop) * 1.5)
    return f"""<td style="background:rgba(var(--{tone}),{opacity:.3f})">
    <strong>{row["macro_f1"]:.5f}</strong><span>{drop:+.5f}</span></td>"""


def _ag(report: Results) -> str:
    keys = list(
        dict.fromkeys(
            key
            for group in report.models.values()
            for key in group
            if not key.startswith("huffpost_")
        )
    )
    keys = ["clean", *(key for key in keys if key != "clean")]
    rows = []
    for name, group in report.models.items():
        cells = "".join(_tile(group.get(k)) for k in keys)
        rows.append(f'<tr><th scope="row">{escape(name)}</th>{cells}</tr>')
    columns = ["Model", *(_label(k) for k in keys)]
    caps = set()
    requested = report.manifest.get("token_limits", [])
    for bundle in report.manifest.get("bundles", []):
        for nominal, actual in zip(
            requested, bundle.get("effective_token_limits", []), strict=False
        ):
            if actual < nominal:
                caps.add((int(nominal), int(actual)))
    limits = " ".join(
        f"The {n}-token view uses a saved {cap}-token cap where applicable."
        for n, cap in sorted(caps)
    )
    n = report.manifest.get("ag_news", {}).get("rows")
    title = "AG News test set" + (f" · {int(n):,} articles" if n else "")
    return f"""<h3 id="rb-ag">AG News perturbations</h3>
    <p>Each cell shows <b>macro-F1</b> above its signed drop from the clean test score.
    A positive drop means the slice scored lower.</p>
    <div class="rb-key"><span>Lower F1</span><span>Higher F1</span>
    Shading reflects the size of the change, up to 0.20.</div>
    {_table(report, title, columns, rows, "rb-grid")}
    <p class="rb-method">{limits} <a href="#rb-intervals">Read the exact scores and intervals</a></p>"""


def _audit(report: Results) -> str:
    external = report.external
    details = ""
    if "dropped" in external and "mapped" in external:
        details = f"The mapping kept {int(external['mapped']):,} articles and dropped {int(external['dropped']):,}."
    rows = []
    names = {"train": "Training", "val": "Validation", "union": "Either split"}
    for item in report.leakage:
        split = names[item["split"]]
        rule = "Primary" if item["rule"] == "primary" else "Sensitivity"
        rows.append(f"""<tr><th scope="row">{split}</th><td>{rule} · {item["threshold"]:.2f}</td>
        <td>{item["exact"]:,}</td><td>{item["near"]:,}</td><td>{item["overlap"]:,}</td></tr>""")
    table = (
        _table(
            report,
            "Step 2 audit · All mapped articles",
            ["AG News", "Jaccard ≥", "Exact", "Near", "Overlap"],
            rows,
        )
        if rows
        else ""
    )
    return f"""<div class="rb-audit"><div><strong>Leakage before sampling</strong>
    <p>{escape(details)}</p><p>{escape(audit_summary(report))}</p>
    <p>Each article counts once in the combined row. The primary cutoff defines the exclusions.</p></div>
    {table}</div>"""


def _topics(report: Results, period: str = "") -> str:
    rows = []
    for name, group in report.models.items():
        for cohort, title in zip(COHORTS, ("Full mapped", "De-duplicated"), strict=True):
            key = cohort + period
            if key not in group:
                continue
            r = group[key]
            classes = "".join(f"<td>{r['per_class_f1'][t]:.5f}</td>" for t in TOPICS)
            rows.append(f"""<tr><th scope="row">{escape(name)}</th><td>{title}</td>
            <td>{r["n"]:,}</td><td><b>{r["macro_f1"]:.5f}</b></td><td>{r["drop"]:+.5f}</td>
            {classes}<td>{r["balanced_macro_f1"]:.5f}</td><td>{r["balanced_n"]:,}</td></tr>""")
    if not rows:
        return ""
    title = "HuffPost · F1 by topic"
    if period:
        title += " · " + period[1:] + " period"
    columns = ["Model", "Cohort", "N", "Macro-F1", "Drop", *TOPICS, "Balanced F1", "Balanced N"]
    return _table(report, title, columns, rows, "rb-topics")


def _external(report: Results) -> str:
    if report.synthetic:
        return "<h3>HuffPost</h3><p>Synthetic smoke inputs were excluded. No HuffPost scores are shown.</p>"
    main = _topics(report)
    if not main:
        return ""
    periods = ""
    cutoff = escape(str(report.manifest["cutoff"]))
    for period, description in [
        ("_earlier", f"Before {cutoff}"),
        ("_later", f"From {cutoff} onward"),
    ]:
        table = _topics(report, period)
        if table:
            periods += (
                f"<details><summary>{description} · balanced period</summary>{table}</details>"
            )
    return f"""<h3 id="rb-huffpost">HuffPost cohorts and publication periods</h3>
    <p>{escape(report.overview)}</p>{_audit(report)}
    <p>Each topic column gives F1 for that class. Balanced F1 uses equal counts from
    all four classes within the cohort. The drop uses the full scored cohort.</p>
    {main}{periods}"""


def _intervals(report: Results) -> str:
    sections: list[str] = []
    for name, group in report.models.items():
        rows = []
        for key, r in group.items():
            drop = interval = method = "—"
            if key != "clean":
                drop = f"{r['drop']:+.5f}"
                interval = f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]"
                method = "Independent" if key.startswith("huffpost_") else "Paired"
            rows.append(f"""<tr><th scope="row">{escape(_label(key))}</th><td>{r["n"]:,}</td>
            <td>{score(r)}</td><td>{drop}</td><td>{interval}</td><td>{method}</td></tr>""")
        columns = ["Slice", "N", "Macro-F1", "Drop", "95% CI for drop", "Bootstrap"]
        table = _table(report, f"{name} · All measured slices", columns, rows)
        seeds = ", ".join(str(int(seed)) for seed in group["clean"].get("seeds", []))
        desc = ("Seeds " + seeds if "," in seeds else "Seed " + seeds) if seeds else ""
        opened = " open" if not sections else ""
        sections.append(f"""<details{opened}><summary>{escape(name)} <span>{desc}</span></summary>
        {table}</details>""")
    manifest = report.manifest
    return f"""<h3 id="rb-intervals">Scores and bootstrap intervals</h3>
    <p>Each interval compares the clean predictions from this run with the slice predictions.
    AG News uses paired articles. HuffPost and AG News use independent samples.
    An interval spanning zero leaves the direction uncertain.</p>
    <p class="rb-method">{int(manifest["resamples"]):,} resamples · Bootstrap seed {int(manifest["bootstrap_seed"])}
    · Slice seed {int(manifest["slice_seed"])}. Repeated runs show mean ± sample standard deviation.</p>
    {"".join(sections)}"""


def section(report: Results | NotRun | None) -> str:
    if report is None:
        return ""
    if isinstance(report, NotRun):
        return f"""<section id="robustness" aria-labelledby="rb-title">
        <h2 id="rb-title">Robustness</h2><p>{escape(report.message)}</p></section>"""
    missing = ""
    if report.missing:
        missing = f'<p class="rb-missing"><strong>Models not run</strong> · {escape(", ".join(report.missing))}</p>'
    content = ""
    if report.models:
        nav = '<a href="#rb-ag">AG News</a>'
        if any("huffpost_full" in g for g in report.models.values()):
            nav += '<a href="#rb-huffpost">HuffPost</a>'
        nav += '<a href="#rb-intervals">95% intervals</a>'
        content = (
            f'<nav aria-label="Robustness tables">{nav}</nav>'
            + _ag(report)
            + _external(report)
            + _intervals(report)
        )
    else:
        content = "<p>No eligible model measurements were recorded.</p>"
    return f"""<section id="robustness" aria-labelledby="rb-title">
    <div class="rb-kicker">Cross-dataset evaluation &nbsp; / &nbsp; {report.profile} profile</div>
    <h2 id="rb-title">Robustness</h2>
    <p class="rb-notice">{escape(report.warning)}</p>{missing}{content}
    <div class="rb-note"><h3>Interpretation and limits</h3><p>{escape(report.limits)}</p></div></section>"""

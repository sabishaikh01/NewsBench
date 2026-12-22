"""One set of verified tables for the offline HTML report and Markdown model card."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from html import escape
from pathlib import Path

from src.evaluation.reliability import Record, Sources, load
from src.utils.config import FITTED_MODELS, NEURAL_MODELS, digest, read_json

MISSING = "not run"
MODELS = dict(
    zip(
        FITTED_MODELS,
        (
            "TF-IDF",
            "Text CNN",
            "BERT",
            "LoRA BERT",
            "Student",
            "DistilBERT",
            "DeBERTa",
            "MiniLM + LR",
        ),
        strict=True,
    )
)
VIEWS = {
    "test": "AG News",
    "huffpost_full": "HuffPost",
    "headline": "First sentence",
    "truncate_16": "16 tokens",
    "typos_0.05": "5% typos",
}
SHIFTS = {
    "no_shift": "Clean AG News",
    "huffpost": "Mapped HuffPost",
    "sports_70": "70% Sports",
    "headline": "First sentence",
    "typos_0.05": "5% typos",
    "word_shuffle": "Word shuffle",
    **{f"huffpost_{n}pct": f"{n}% HuffPost" for n in (5, 10, 25, 50)},
}
TOPICS = ("World", "Sports", "Business", "Sci/Tech")
START = "<!-- NewsBench reliability begin -->"
END = "<!-- NewsBench reliability end -->"
STYLE = """
.reliability{scroll-margin-top:16px}
.reliability h2{font-size:1.85rem}
.reliability h3{margin:24px 0 10px;font-size:1.13rem}
.reliability .scroll{border-radius:7px;scrollbar-width:thin}
.reliability td,.reliability th{padding:9px 10px}
.reliability tbody tr:nth-child(even){background:var(--wash)}
.reliability tbody tr:hover{background:var(--pale)}
.reliability tbody th{position:sticky;left:0;background:var(--paper)}
.reliability .rl-tag{font-size:.78rem;color:var(--sea);font-weight:700;letter-spacing:.1em;text-transform:uppercase}
.reliability .rl-limit{margin-top:20px;border-left:3px solid var(--sea);padding:0 14px}
.reliability .rl-limit b{display:block;color:var(--ink)}
"""


@dataclass(frozen=True)
class Table:
    title: str
    headers: list[str]
    rows: list[list[str]]


@dataclass(frozen=True)
class Section:
    key: str
    title: str
    intro: str
    tables: list[Table]
    limits: str


def _pct(value: float | None) -> str:
    return MISSING if value is None else f"{value:.1%}"


def _range(values: list[float], *, percent: bool = False) -> str:
    if percent:
        return f"{min(values) * 100:.0f}–{max(values) * 100:.0f}%"
    return f"{min(values):.2f}–{max(values):.2f}"


def _conformal(data: Record) -> Section:
    rows = {
        (r["method"], r["model"], r["evaluation"]): r
        for r in data.get("results", [])
        if r["calibration"] == "full"
    }
    title = "Conformal prediction"
    limits = (
        "Validation also informed model selection and temperature scaling. Measured coverage "
        "on these samples does not establish coverage on future sources. The split check "
        "holds out articles only from fitting the conformal cutoff."
    )
    if not rows:
        return Section("conformal", title, MISSING, [], limits)
    meta = data["manifest"]
    intro = (
        f"The coverage target is {1 - meta['alpha']:.0%}. Each cell shows measured coverage / review rate. "
        f"Review includes empty sets and sets larger than {int(meta['max_set_size'])}. "
        "Neural results are means across training seeds. TF-IDF and MiniLM + LR each ran once."
    )
    tables = []
    for method, label in (("lac", "LAC"), ("aps", "Deterministic APS")):
        body = []
        for model, name in MODELS.items():
            cells = [name]
            for view in VIEWS:
                item = rows.get((method, model, view))
                cells.append(
                    f"{_pct(item['coverage'])} / {_pct(item['review_rate'])}" if item else MISSING
                )
            body.append(cells)
        tables.append(Table(label + " · coverage / review", ["Model", *VIEWS.values()], body))
        hp = [
            r["coverage"] for (m, _, v), r in rows.items() if m == method and v == "huffpost_full"
        ]
        clean = [r["coverage"] for (m, _, v), r in rows.items() if m == method and v == "test"]
        if hp and clean:
            action = "falls to" if min(clean) > max(hp) else "is"
            intro += f" {label} coverage {action} about {_range(hp, percent=True)} on HuffPost."
    checks = {(r["model"], r["method"]): r for r in data.get("split_study", [])}
    if checks:
        repeats = int(meta["repeats"])
        body = []
        for model, name in MODELS.items():
            cells = [name]
            for method in ("lac", "aps"):
                check = checks.get((model, method))
                for field in ("val_check", "test"):
                    cells.append(
                        f"{check[field + '_mean']:.2%} ± {check[field + '_split_std']:.2%}"
                        if check
                        else MISSING
                    )
            body.append(cells)
        tables.append(
            Table(
                f"{repeats}-split validation check · mean coverage ± SD across splits",
                ["Model", "LAC held out", "LAC test", "APS held out", "APS test"],
                body,
            )
        )
        intro += (
            " The split check repeatedly fits the cutoff on half the validation rows "
            "and measures coverage on the other half and the unchanged test set."
        )
    else:
        intro += " Validation split check was not run."
    return Section("conformal", title, intro, tables, limits)


def _ood(data: Record) -> Section:
    title = "OOD scoring"
    limits = (
        "HuffPost still contains news. Shuffling words changes their order while preserving "
        "the vocabulary. These comparisons cannot establish detection performance on an "
        "unrelated domain. Error recall measures the share of classification errors flagged."
    )
    rows = {(r["method"], r["model"], r["evaluation"]): r for r in data.get("results", [])}
    if not rows:
        return Section("ood", title, MISSING, [], limits)
    intro = (
        f"The flag targets {data['manifest']['target_fpr']:.0%} false positives on AG News "
        "validation. AUROC compares clean test articles with each shifted view. "
        "Neural results are means across training seeds. The two linear models ran once."
    )
    hp = [
        r["auroc"]
        for (_, _, v), r in rows.items()
        if v == "huffpost_full" and r.get("auroc") is not None
    ]
    rates = [
        r["fpr95"]
        for (_, _, v), r in rows.items()
        if v == "huffpost_full" and r.get("fpr95") is not None
    ]
    if hp:
        intro += f" HuffPost AUROC spans {_range(hp)} across the measured scores."
        if rates and min(rates) > 0.5:
            limits = (
                "Confidence-based scores do not separate HuffPost well in these runs. "
                f"Detecting 95% of HuffPost articles would also flag about {_range(rates, percent=True)} "
                "of clean AG News articles. " + limits
            )
    tables = []
    for method, subtitle in (
        ("msp", "Maximum probability · 1 − max(p)"),
        ("energy", "Energy · neural models"),
    ):
        body = []
        for model in FITTED_MODELS if method == "msp" else NEURAL_MODELS:
            cells = [MODELS[model]]
            for key in ("huffpost_full", "word_shuffle"):
                row = rows.get((method, model, key))
                cells.append(
                    f"{row['auroc']:.4f}" if row and row.get("auroc") is not None else MISSING
                )
            for key in ("test", "huffpost_full", "word_shuffle"):
                row = rows.get((method, model, key))
                cells.append(_pct(row.get("error_recall")) if row else MISSING)
            body.append(cells)
        tables.append(
            Table(
                subtitle,
                [
                    "Model",
                    "HuffPost AUROC",
                    "Shuffle AUROC",
                    "Clean error recall",
                    "HuffPost error recall",
                    "Shuffle error recall",
                ],
                body,
            )
        )
    return Section("ood", title, intro, tables, limits)


def _drift(data: Record) -> Section:
    title = "Semantic drift detection"
    limits = (
        "Repeated draws share a fixed training reference and may overlap. "
        "An alert can reflect topic, style or vocabulary changes. A missed alert does "
        "not establish that the distributions are identical."
    )
    rows = {r["scenario"]: r for r in data.get("summary", [])}
    if not rows:
        return Section("semantic-drift", title, MISSING, [], limits)
    opts = data["manifest"]["settings"]
    intro = (
        f"Alerts per draw on {int(opts['sample_size']):,} articles per side. Evidently requires "
        "three of five descriptor tests to alert. The embedding checks use RBF MMD and "
        f"cross-validated logistic regression with {int(opts['n_permutations'])} permutations "
        f"and a {_pct(opts['alpha'])} significance level."
    )
    methods = ("evidently", "mmd", "classifier")
    clean = rows.get("no_shift")
    if clean:
        intro += (
            " Clean false-positive rates were "
            + ", ".join(
                f"{_pct(clean[k + '_rate'])} for {name}"
                for k, name in zip(methods, ("Evidently", "MMD", "the classifier"), strict=True)
            )
            + "."
        )
    n = int(opts["draws"])
    limits += f" With {n} draws per shift, one alert changes the observed rate by {100 / n:g} percentage points."
    body = []
    for key, name in SHIFTS.items():
        item = rows.get(key)
        cells = (
            [f"{int(item[k + '_hits'])}/{int(item['draws'])}" for k in methods]
            if item
            else [MISSING] * 3
        )
        body.append([name, *cells])
    return Section(
        "semantic-drift",
        title,
        intro,
        [Table("Detection counts", ["Current sample", "Evidently", "MMD", "Classifier"], body)],
        limits,
    )


def _audit(data: Record) -> Section:
    title = "Label-quality audit"
    limits = (
        "The confident joint gives a model-based noise estimate. Both classifiers can "
        "share mistakes or disagree with a reasonable label for a mixed-topic article. "
        "The removal diagnostic does not establish label errors. It selected no model "
        "and changed no stored labels."
    )
    if not data.get("summary"):
        return Section("label-audit", title, MISSING, [], limits)
    stats = data["summary"]
    counts = stats["pair_counts"]
    focus = counts[2][3] + counts[3][2]
    intro = (
        f"TF-IDF and MiniLM + logistic regression flagged {int(stats['flagged']):,} of "
        f"{int(stats['n']):,} training articles using out-of-fold predictions from "
        f"{int(data['folds'])} stratified folds. Business and Sci/Tech accounted for "
        f"{focus:,} flags across both directions. "
    )
    intro += (
        f"The overall model-based noise estimate was {stats['noise_rate']:.2%}."
        if stats.get("noise_rate") is not None
        else "The overall noise estimate was not run."
    )
    body = []
    for i, name in enumerate(TOPICS):
        noise = stats["noise_rate_by_class"][name]
        body.append(
            [
                name,
                *[f"{int(v):,}" if i != j else "—" for j, v in enumerate(counts[i])],
                f"{sum(counts[i]):,}",
                f"{noise:.2%}" if noise is not None else MISSING,
            ]
        )
    tables = [
        Table(
            "Recorded labels by suggested class",
            ["Recorded label", *TOPICS, "Flags", "Est. noise"],
            body,
        )
    ]
    diagnostic = data.get("diagnostic")
    if diagnostic:
        body = []
        for key, name in (
            ("original", "All training rows"),
            ("without_flagged", "Excluding flags in memory"),
        ):
            r = diagnostic[key]
            body.append(
                [
                    name,
                    f"{int(r['n_train']):,}",
                    f"{r['val_macro_f1']:.6f}",
                    f"{r['test_macro_f1']:.6f}",
                    f"{int(r['business_scitech_errors']):,}",
                ]
            )
        tables.append(
            Table(
                "TF-IDF removal diagnostic",
                [
                    "CPU fit",
                    "Training rows",
                    "Validation macro-F1",
                    "Test macro-F1",
                    "Business ↔ Sci/Tech test errors",
                ],
                body,
            )
        )
    else:
        intro += " Removal diagnostic was not run."
    return Section("label-audit", title, intro, tables, limits)


def render(sources: Sources) -> tuple[str, str]:
    """Use identical formatted cells and caveats for both formats. No article fields are read."""
    html = [START]
    md = [START]
    for key, builder in (
        ("conformal", _conformal),
        ("ood", _ood),
        ("drift", _drift),
        ("audit", _audit),
    ):
        block = builder(sources.get(key, {}))
        html.append(
            f'<section class="reliability" id="{block.key}"><div class="rl-tag">Full profile</div>'
            f"<h2>{block.title}</h2><p>{escape(block.intro)}</p>"
        )
        md.extend(["## " + block.title, "Full profile · " + block.intro])
        for t in block.tables:
            html.append(
                f'<h3>{escape(t.title)}</h3><div class="scroll" tabindex="0">'
                f'<table aria-label="{escape(t.title)}"><thead><tr>'
                + "".join(f'<th scope="col">{escape(h)}</th>' for h in t.headers)
                + "</tr></thead><tbody>"
            )
            lines = ["| " + " | ".join(t.headers) + " |", "|---|" + "---:|" * (len(t.headers) - 1)]
            for row in t.rows:
                html.append(
                    f'<tr><th scope="row">{escape(row[0])}</th>'
                    + "".join(f"<td>{escape(value)}</td>" for value in row[1:])
                    + "</tr>"
                )
                lines.append("| " + " | ".join(row) + " |")
            html.append("</tbody></table></div>")
            md.extend(["### " + t.title, "\n".join(lines)])
        html.append(
            '<p class="rl-limit"><b>Interpretation and limits</b>'
            + escape(block.limits)
            + "</p></section>"
        )
        md.append("**Interpretation and limits** " + block.limits)
    return "\n".join([*html, END]), "\n\n".join([*md, END])


def _insert(text: str, block: str, anchors: tuple[str, ...]) -> str:
    """Replace only the generated region so handwritten model card sections survive."""
    if START in text or END in text:
        if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
            raise ValueError("Invalid reliability section markers")
        return text.split(START)[0] + block + text.split(END)[1]
    for anchor in anchors:
        if anchor in text:
            return text.replace(anchor, block + "\n\n" + anchor, 1)
    raise ValueError("Missing expanded report insertion point")


def attach(html: str, card: str, sources: Sources) -> tuple[str, str]:
    page, md = render(sources)
    if 'id="reliability-style"' not in html:
        html = html.replace("</head>", f'<style id="reliability-style">{STYLE}</style></head>', 1)
    return (
        _insert(html, page, ("<section><h2>Paired test comparison", "</main>")),
        _insert(
            card,
            md,
            (
                "## Original five-model benchmark",
                "## Fixed dataset",
                "## Limitations and monitoring",
            ),
        ),
    )


def _eligible(folder: Path) -> bool:
    path = folder / "results.csv"
    if not all((folder / f).is_file() for f in ("report.html", "MODEL_CARD.md", "results.csv")):
        return False
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return all(r.get("profile") == "full" for r in rows) and {
        r["model"] for r in rows if r.get("status") == "measured"
    } == set(FITTED_MODELS)


def refresh(root: Path, published: Path | None = None) -> None:
    """Refresh saved expanded outputs without rerunning evaluation or rebuilding other sections."""
    if not _eligible(root):
        raise ValueError("Expected a full expanded eight-model comparison")
    meta = read_json(root / "manifest.json")
    if meta.get("smoke") is not False or meta.get("kind") != "combined-fitted-model-comparison":
        raise ValueError("Expected a full expanded source")
    sources = load(root)
    targets = [root]
    if published is not None:
        if published.name == "full" and _eligible(published):
            if digest(root / "results.csv") != digest(published / "results.csv"):
                raise ValueError("Published benchmark differs from the selected expanded run")
            targets.append(published)
        else:
            logging.info("Skipped publication. No full eight-model report at %s", published)
    updates = {}
    for target in targets:
        page, card = target / "report.html", target / "MODEL_CARD.md"
        raw = page.read_text(encoding="utf-8")
        if "Multi-seed comparison" not in raw or meta["dataset"] not in raw:
            raise ValueError("Expected the matching expanded HTML benchmark")
        updates[page], updates[card] = attach(raw, card.read_text(encoding="utf8"), sources)
    for path, value in updates.items():
        before = path.read_bytes()
        encoded = value.encode("utf-8")
        if b"\r\n" in before:
            encoded = encoded.replace(b"\n", b"\r\n")
        if encoded != before:
            path.write_bytes(encoded)
            logging.info("Updated %s", path)

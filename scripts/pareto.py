"""Accessible, offline SVG for a single NewsBench profile."""

from __future__ import annotations

import math
from html import escape

from src.evaluation.pareto import (
    HEADINGS,
    INTERPRETATION,
    METHOD,
    Point,
    Row,
    chart_data,
    frontier,
    table_rows,
)

STYLE = """
:root{--paper:white;--neutral:#5057aa;--wash:#f3f7f9}
.pareto svg{min-width:760px;width:100%;display:block;font:13px system-ui,sans-serif}
.pareto .axis{fill:var(--muted);font-variant-numeric:tabular-nums}
.pareto .grid{stroke:var(--rule);stroke-dasharray:4 4}
.pareto .dot{color:var(--neutral)}
.pareto .optimal{color:var(--sea)}
.pareto .label{fill:var(--ink);paint-order:stroke;stroke:var(--paper);stroke-width:5;
stroke-linejoin:round;font-weight:650}
.pareto .leader{stroke:var(--muted);stroke-width:1;opacity:.8}
.pareto .key{display:flex;flex-wrap:wrap;gap:8px 24px;background:var(--wash);border-radius:8px;
padding:12px 16px;font-weight:600;font-size:.9rem}
.pareto .key strong{color:var(--sea)}
.pareto .key b{color:var(--neutral)}
.pareto h3{margin-top:24px}
.pareto .missing{color:var(--muted)}
.pareto .listed{color:var(--sea);font-weight:700}
@media screen and (prefers-color-scheme:dark){
:root{color-scheme:dark;--ink:#f1f6fb;--muted:#bfcede;--sea:#64e4c7;--neutral:#bebdff;
--rule:#3c5061;--pale:#173d3e;--paper:#152532;--wash:#1d3242}
body{background:#0a1721}section,button{background:var(--paper)}
thead th{background:var(--wash)}.note{color:var(--ink)}
button[aria-pressed=true]{color:#0a1721}a{color:var(--sea)}
}
"""

LEFT, RIGHT, TOP, BOTTOM = 86, 944, 44, 378
Box = tuple[float, float, float, float]


def _label(x: float, y: float, radius: float, text: str, occupied: list[Box]) -> str:
    """Move only the text, keeping measured coordinates and error bars exact."""
    width = 7.4 * len(text) + 12
    for offset in (0, -30, 30, -60, 60, -90, 90, -120, 120, -150, 150, -180, 180):
        for side in (1, -1):
            start = x + side * (radius + 15) - (width if side < 0 else 0)
            center = y + offset
            end = start + width
            if start < LEFT or end > RIGHT or not TOP - 10 <= center <= BOTTOM + 10:
                continue
            if any(
                start < right and end > left and top - 13 < center < bottom + 13
                for left, top, right, bottom in occupied
            ):
                continue
            occupied.append((start, center - 13, end, center + 13))
            edge = start if side > 0 else end
            return (
                f'<path class="leader" d="M{x:.2f},{y:.2f} L{edge:.2f},{center:.2f}"/>'
                f'<text class="label" x="{(start + end) / 2:.2f}" y="{center + 4:.2f}" '
                f'text-anchor="middle">{escape(text)}</text>'
            )
    return ""  # Dense clusters still have individual titles and table rows.


def _plot(points: list[Point]) -> str:
    if not points:
        return '<p class="note">No comparable CPU measurements for this profile.</p>'
    leaders = frontier(points)
    logs = [math.log10(p.latency) for p in points]
    pad = max(0.16, (max(logs) - min(logs)) * 0.06)
    left, right = min(logs) - pad, max(logs) + pad
    low = min(p.f1 - (p.std or 0) for p in points)
    high = max(p.f1 + (p.std or 0) for p in points)
    span = max(0.01, high - low)
    low, high = low - span * 0.16, high + span * 0.16
    max_params = max(p.params for p in points)

    def sx(log_ms: float) -> float:
        return LEFT + (log_ms - left) / (right - left) * (RIGHT - LEFT)

    def sy(score: float) -> float:
        return TOP + (high - score) / (high - low) * (BOTTOM - TOP)

    grid = []
    step = (high - low) / 5
    power = 10 ** math.floor(math.log10(step))
    step = min((1, 2, 2.5, 5, 10), key=lambda k: abs(k * power - step)) * power
    for tick in range(math.ceil(low / step), math.floor(high / step) + 1):
        value = tick * step
        y = sy(value)
        grid.append(
            f'<path class="grid" d="M{LEFT},{y:.2f}H{RIGHT}"/>'
            f'<text x="{LEFT - 14}" y="{y + 4:.2f}" text-anchor="end">{value:.5g}</text>'
        )
    ticks = (1, 2, 5) if right - left >= 1 else tuple(range(1, 10))
    last = 0.0
    for exponent in range(math.floor(left), math.ceil(right)):
        for factor in ticks:
            x = sx(exponent + math.log10(factor))
            if LEFT <= x <= RIGHT and x - last >= 66:
                grid.append(
                    f'<path class="grid" d="M{x:.2f},{TOP}V{BOTTOM}"/>'
                    f'<text x="{x:.2f}" y="{BOTTOM + 23}" text-anchor="middle">'
                    f"{factor * 10**exponent:,g}</text>"
                )
                last = x
    occupied: list[Box] = []
    marks = []
    labels = []
    locations = []
    for p in sorted(points, key=lambda p: -p.params):
        x, y = sx(math.log10(p.latency)), sy(p.f1)
        radius = 28 * math.sqrt(p.params / max_params)
        space = max(4, radius) + 5
        occupied.append((x - space, y - space, x + space, y + space))
        optimal = p.model in leaders
        ring = (
            f'<circle r="{space:.3f}" stroke="currentColor" stroke-width="2" fill="none"/>'
            if optimal
            else ""
        )
        bar = ""
        if p.std is not None:
            half = sy(p.f1 - p.std) - y
            occupied.append((x - 8, y - half, x + 8, y + half))
            bar = (
                f'<path class="error-bar" stroke="currentColor" stroke-width="2" '
                f'd="M0,{-half:.3f}V{half:.3f} M-6,{-half:.3f}h12 M-6,{half:.3f}h12"/>'
            )
        kind = "optimal" if optimal else "dot"
        label = f"{p.model} · {p.profile}"
        spread = f" ± {p.std:.5f}" if p.std is not None else " (single-run)"
        title = f"{label} · F1 {p.f1:.5f}{spread} · {p.latency:,.4f} ms · {p.params:,} parameters"
        marks.append(f"""<g class="{kind}" data-model="{p.model}" data-profile="{escape(p.profile)}"
        transform="translate({x:.3f} {y:.3f})"><title>{escape(title)}</title>
        {bar}{ring}<circle r="{radius:.4f}" fill="currentColor" fill-opacity=".28"
        stroke="currentColor" stroke-width="1.5"/><circle r="2.5" fill="currentColor"/></g>""")
        locations.append((x, y, space, label))
    for x, y, space, label in locations:
        labels.append(_label(x, y, space, label, occupied))
    return f"""<div class="scroll" tabindex="0"><svg viewBox="0 0 980 452" role="img"
    aria-labelledby="plot-title plot-desc"><title id="plot-title">Test macro-F1 vs CPU latency</title>
    <desc id="plot-desc">Faster models are left and higher scores are up. Bubble area represents
    total parameters. Rings mark the three-objective Pareto frontier. Values follow in a table.</desc>
    <g class="axis"><text x="{LEFT}" y="21" font-weight="650">Test macro-F1 ↑</text>
    {"".join(grid)}<text x="515" y="439" text-anchor="middle" font-weight="650">
    CPU latency per article (ms, log scale) · faster to the left</text></g>
    {"".join(marks)}{"".join(labels)}</svg></div>"""


def section(rows: list[Row], profile: str) -> str:
    """Include a readable equivalent even with JavaScript disabled."""
    points = chart_data(rows, profile)
    headers = "".join(f'<th scope="col">{title}</th>' for title in HEADINGS)
    body = []
    for name, *cells in table_rows(rows, points):
        kind = {"Yes": "listed", "—": "missing"}.get(cells[-1], "")
        values = "".join(f"<td>{escape(value)}</td>" for value in cells)
        body.append(f'<tr class="{kind}"><th scope="row">{escape(name)}</th>{values}</tr>')
    error_key = (
        "Bars show ±1 seed SD"
        if any(p.std is not None for p in points)
        else "No repeated seeds available for error bars"
    )
    return f"""<section class="pareto" id="pareto">
    <h2>Pareto comparison · {escape(profile)} profile</h2>
    <p>Higher scores and shorter CPU times are better. Bubble area represents total
    parameters, including frozen weights. The center dot marks the measured position.</p>
    <div class="key"><strong>◎ Pareto frontier</strong><b>● Other measured models</b>
    <span>{error_key}</span></div>{_plot(points)}
    <div class="scroll" tabindex="0"><table aria-label="Pareto comparison data">
    <thead><tr>{headers}</tr></thead><tbody>{"".join(body)}</tbody></table></div>
    <small>{METHOD}</small><h3>Interpretation</h3><p>{INTERPRETATION}</p></section>"""

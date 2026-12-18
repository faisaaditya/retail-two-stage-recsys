"""Static evaluation and serving dashboard (demo/dashboard.html).

The page is built by `scripts/make_demo.py --dashboard`. Numbers come from two places:

- recomputed in the same test run as the demo (E07-first and E08 metrics, bootstrap intervals,
  hit rates by group, the example buyer);
- parsed from docs/experiments.md and docs/latency.md when no result file holds them (baselines
  E00 to E06, the upper bound for buyers without history, serving latency). The parsers raise
  `SourceError` when a value is missing or ambiguous, and `cross_check` compares every recomputed
  number that experiments.md also reports.

The HTML uses no JavaScript and no external files: CSS and inline SVG only.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from html import escape

# Colours (dashboard brief): grey and muted blue for data, green only for bought items and rank gains,
# red only for a latency target breach.
INK, INK2, MUTED, LIGHT, BAND1, BAND2 = "#111827", "#1F2937", "#6B7280", "#E5E7EB", "#E5E7EB", "#D1D5DB"
BLUE, GREEN, RED = "#2563EB", "#15803D", "#DC2626"


class SourceError(ValueError):
    """A number the dashboard needs is missing or ambiguous in its source document."""


# --- Markdown parsing -------------------------------------------------------------------------------

def _tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Every Markdown table as (header cells, body rows)."""
    out: list[tuple[list[str], list[list[str]]]] = []
    block: list[list[str]] = []
    for line in [*text.split("\n"), ""]:
        if line.startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        if len(block) >= 2:
            out.append((block[0], [r for r in block[2:] if len(r) == len(block[0])]))
        block = []
    return out


def _num(cell: str) -> float:
    s = cell.replace(",", "").replace("−", "-").replace("+", "").strip()
    try:
        return float(s)
    except ValueError as e:
        raise SourceError(f"not a number: {cell!r}") from e


def _unique(values: set, what: str):
    if not values:
        raise SourceError(f"{what}: not found")
    if len(values) > 1:
        raise SourceError(f"{what}: different values in different tables {sorted(values)}")
    return next(iter(values))


def metric_row(text: str, run: str, segment: str, buyers: str, column: str) -> float:
    """Value of `column` for (run, segment, buyers) in every table with those headers; all must agree."""
    found = set()
    for head, rows in _tables(text):
        if head[:3] != ["Run", "Segment", "Buyers"] or column not in head:
            continue
        j = head.index(column)
        found |= {r[j] for r in rows if r[0] == run and r[1] == segment and r[2] == buyers}
    return _num(_unique(found, f"experiments.md: {run} / {segment} / {buyers} / {column}"))


def bootstrap_row(text: str, run: str, segment: str, metric: str) -> tuple[float, float, float]:
    """(difference, low, high) from a paired-bootstrap table."""
    found = set()
    for head, rows in _tables(text):
        if head[:5] != ["Run", "Segment", "Metric", "Difference", "95% interval"]:
            continue
        found |= {(r[3], r[4]) for r in rows if r[0] == run and r[1] == segment and r[2] == metric}
    diff, interval = _unique(found, f"experiments.md: bootstrap {run} / {segment} / {metric}")
    m = re.fullmatch(r"\[(\S+), (\S+)\]", interval)
    if not m:
        raise SourceError(f"experiments.md: cannot read the interval {interval!r}")
    return _num(diff), _num(m.group(1)), _num(m.group(2))


@dataclass
class ExperimentNumbers:
    """Test-window numbers from docs/experiments.md (1,057 buyers)."""

    recall: dict[str, float]  # run -> Recall@10, all buyers
    ndcg: dict[str, float]  # run -> NDCG@10, all buyers
    segment_recall: dict[tuple[str, str], float]  # (run, segment) -> Recall@10
    e07_recall_at_200: float
    bootstrap: dict[str, tuple[float, float, float]]  # "recall@10" / "ndcg@10" -> E08 vs E07-first
    ceiling: float  # Recall@10 upper bound of one shared list for buyers without history (validation)
    ceiling_base: float  # E07-first Recall@10 for that segment on validation


BASELINES = ("E00", "E01", "E04", "E05", "E06", "E07-first", "E08")


def parse_experiments(text: str, n_all: str = "1,057", n_with: str = "434",
                      n_without: str = "623") -> ExperimentNumbers:
    recall = {r: metric_row(text, r, "all", n_all, "Recall@10") for r in BASELINES}
    ndcg = {r: metric_row(text, r, "all", n_all, "NDCG@10") for r in BASELINES}
    seg = {(r, s): metric_row(text, r, s, n, "Recall@10")
           for r in ("E07-first", "E08") for s, n in (("with history", n_with), ("without history", n_without))}
    rec200 = metric_row(text, "E07-first", "all", n_all, "Candidate recall@200")
    boot = {m: bootstrap_row(text, "E08", "all", m) for m in ("recall@10", "ndcg@10")}
    m = re.search(r"Upper bound of one shared list for all buyers without history[^\n]*?Recall@10 \*\*([0-9.]+)\*\*",
                  text)
    if not m:
        raise SourceError("experiments.md: upper bound for buyers without history not found")
    base = re.search(r"raises Recall@10 for this segment from ([0-9.]+) to at most ([0-9.]+)", text)
    if not base or _num(base.group(2)) != _num(m.group(1)):
        raise SourceError("experiments.md: validation Recall@10 for buyers without history not found next to the bound")
    return ExperimentNumbers(recall, ndcg, seg, rec200, boot, _num(m.group(1)), _num(base.group(1)))


@dataclass
class LatencyNumbers:
    """Serving numbers from docs/latency.md, after options A and B."""

    p95: dict[str, tuple[float, float]]  # "E07-first" / "rerank=true" -> p95 range in ms at concurrency 8
    concurrency: int
    startup_s: float
    rss_gb: tuple[float, float]
    rss_peak_mb: float
    e08_request_ms: float  # median of one E08 request, all stages, in process
    gil_cause: bool  # latency.md names queueing in one process (GIL) as the cause


def _range(cell: str) -> tuple[float, float]:
    m = re.fullmatch(r"([\d.,]+)–([\d.,]+) ms", cell)
    if not m:
        raise SourceError(f"latency.md: not a range in ms: {cell!r}")
    return _num(m.group(1)), _num(m.group(2))


def parse_latency(text: str, concurrency: int = 8) -> LatencyNumbers:
    p95: dict[str, set] = {"E07-first": set(), "rerank=true": set()}
    startup, request = set(), set()
    for head, rows in _tables(text):
        if head == ["Model", "Concurrency", "Before", "After A + B"]:
            for r in rows:
                if r[0] in p95 and r[1] == str(concurrency):
                    p95[r[0]].add(r[3])
        if head == ["", "Before", "After A + B"]:
            startup |= {r[2] for r in rows if r[0] == "Startup"}
        if head[:3] == ["Stage", "Median ms before", "Median ms after"]:
            request |= {r[2] for r in rows if r[0] == "all stages"}
    ranges = {k: _range(_unique(v, f"latency.md: p95 {k} at concurrency {concurrency}")) for k, v in p95.items()}
    s = _unique(startup, "latency.md: startup after A + B")
    if not re.fullmatch(r"[\d.]+ s", s):
        raise SourceError(f"latency.md: startup is not in seconds: {s!r}")
    m = re.search(r"Reference figures after A \+ B: about ([\d.]+) to ([\d.]+) GB RSS \(peak ([\d,]+) MB\)", text)
    if not m:
        raise SourceError("latency.md: reference RSS after A + B not found")
    return LatencyNumbers(ranges, concurrency, _num(s[:-2]), (_num(m.group(1)), _num(m.group(2))), _num(m.group(3)),
                          _num(_unique(request, "latency.md: one E08 request, all stages, median after")),
                          "in one process (GIL)" in text)


# --- Cross-check ------------------------------------------------------------------------------------

def cross_check(recomputed: dict[str, float], documented: dict[str, float], decimals: int = 4) -> list[str]:
    """Names whose values differ after rounding to `decimals`, with both values; empty = all match."""
    out = []
    for name, value in recomputed.items():
        if name not in documented:
            out.append(f"{name}: recomputed {value:.{decimals}f}, not in the documents")
        elif round(value, decimals) != round(documented[name], decimals):
            out.append(f"{name}: recomputed {value:.{decimals}f}, documented {documented[name]:.{decimals}f}")
    return out


# --- Page data --------------------------------------------------------------------------------------

@dataclass
class SegmentRow:
    label: str
    buyers: int
    main_hit: float
    rerank_hit: float | None  # None = reranker not applied
    main_recall: float | None = None
    rerank_recall: float | None = None
    share: float | None = None  # share of all test buyers
    level: int = 0  # 1 = sub-group of the row above


@dataclass
class DashboardData:
    subtitle: str
    provenance: str
    recall: tuple[float, float]  # main model, reranker
    ndcg: tuple[float, float]
    hit_rate: tuple[float, float]
    n_buyers: int
    bootstrap: dict[str, tuple[float, float, float]]
    recall_bands: list[tuple[str, float]]
    ndcg_bands: list[tuple[str, float]]
    segments: list[SegmentRow]
    no_history_note: str
    latency: LatencyNumbers
    candidate_n: int
    ladder: list[tuple[str, float]]  # last entry = main model
    recall_at_200: float
    card_html: str
    card_title: str
    card_note: str = ""
    extra: dict = field(default_factory=dict)


# --- SVG helpers ------------------------------------------------------------------------------------

def _f4(x: float) -> str:
    return f"{x:.4f}"


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _nice_max(values: list[float]) -> float:
    """Smallest multiple of half a power of ten above the largest value plus 8% (0.2815 -> 0.35, 577 -> 650)."""
    top = max(values) * 1.08
    unit = 10 ** math.floor(math.log10(top)) / 2
    return round(math.ceil(top / unit) * unit, 10)


def _text(x: float, y: float, s: str, anchor: str = "start", color: str = INK2, size: int = 11,
          weight: int = 400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def text_width(s: str, size: int) -> float:
    """Rough rendered width of a label in a sans-serif font (used only to keep labels inside the plot)."""
    return len(s) * size * 0.56


def _anchor(x: float, left: float, right: float, width: float) -> tuple[float, str]:
    """Centre a label of `width` on x, or anchor it at an edge so it stays inside [left, right]."""
    if x + width / 2 > right:
        return min(x, right), "end"
    if x - width / 2 < left:
        return max(x, left), "start"
    return x, "middle"


def bullet_svg(main: float, comparison: float, bands: list[tuple[str, float]], fmt, label: str,
               main_name: str = "main model", comparison_name: str = "reranker") -> str:
    """Horizontal bullet graph from 0: bands = baselines, bar = main model, black tick = comparison."""
    w, left, right = 320, 6.0, 314.0
    top = _nice_max([main, comparison, *[v for _, v in bands]])

    def x(v: float) -> float:
        return left + (right - left) * v / top

    parts = [f'<svg class="bullet" viewBox="0 0 {w} 92" role="img" aria-label="{escape(label)}">']
    shades = [BAND1, BAND2]
    for i, (_, v) in enumerate(sorted(bands, key=lambda b: -b[1])):
        parts.append(f'<rect x="{left}" y="19" width="{x(v) - left:.1f}" height="37" fill="{shades[min(i, 1)]}"/>')
    parts.append(f'<rect x="{left}" y="31" width="{x(main) - left:.1f}" height="12" fill="{BLUE}"/>')
    parts.append(f'<line x1="{x(comparison):.1f}" x2="{x(comparison):.1f}" y1="21" y2="54" stroke="#000" '
                 'stroke-width="2.5"/>')
    top_label = f"{comparison_name} {fmt(comparison)} (comparison)"
    tx, ta = _anchor(x(comparison), left, right, text_width(top_label, 11))
    parts.append(_text(tx, 13, top_label, ta, INK, 11, 600))
    for name, v in sorted(bands, key=lambda b: b[1]):
        band_label = f"{name} {fmt(v)}"
        if x(v) - 3 - text_width(band_label, 9) >= left + 3:  # right-aligned inside its band
            parts.append(_text(x(v) - 3, 53, band_label, "end", MUTED, 9))
        else:
            parts.append(_text(left + 3, 53, band_label, "start", MUTED, 9))
    main_label = f"{main_name} {fmt(main)}"
    mx, ma = _anchor(x(main), left, right, text_width(main_label, 11))
    parts.append(_text(mx, 69, main_label, ma, BLUE, 11, 600))
    parts.append(f'<line x1="{left}" x2="{right}" y1="76" y2="76" stroke="{LIGHT}"/>')
    parts.append(_text(left, 88, fmt(0), "start", MUTED, 9) + _text(right, 88, fmt(top), "end", MUTED, 9))
    parts.append("</svg>")
    return "".join(parts)


def latency_svg(lat: LatencyNumbers, target_ms: float = 100.0) -> str:
    """Range plot of p95 latency from 0 ms, with the target as a red line labelled in the top margin."""
    w, left, right = 560, 24.0, 528.0  # horizontal padding so the first and last tick labels are not clipped
    lo_hi = list(lat.p95.values())
    top = _nice_max([hi for _, hi in lo_hi] + [target_ms])

    def x(v: float) -> float:
        return left + (right - left) * v / top

    names = {"E07-first": "main model (E07-first)", "rerank=true": "reranker (rerank=true)"}
    parts = [f'<svg class="latency" viewBox="0 0 {w} 132" role="img" aria-label="p95 latency ranges against the '
             f'{target_ms:.0f} ms target">']
    step = 100 if top <= 1000 else 200
    ticks = list(range(0, int(top) + 1, step))  # gridlines every 100 ms
    for t in ticks:
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="22" y2="112" stroke="{LIGHT}"/>')
        parts.append(_text(x(t), 126, f"{t} ms" if t == ticks[-1] else f"{t}", "middle", MUTED, 9))
    for i, (key, (lo, hi)) in enumerate(lat.p95.items()):
        y = 52 + i * 46
        miss = hi > target_ms
        color = INK2 if miss else BLUE
        parts.append(_text(left, y - 14, names.get(key, key), "start", INK, 11, 600))
        parts.append(f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="6" '
                     'stroke-linecap="round"/>')
        for v in (lo, hi):
            parts.append(f'<circle cx="{x(v):.1f}" cy="{y}" r="4.5" fill="{color}"/>')
        label = f"{lo:.0f}–{hi:.0f} ms"
        if x(hi) + 70 < right:
            parts.append(_text(x(hi) + 9, y + 4, label, "start", INK2, 11, 600))
        else:
            parts.append(_text(x(lo) - 9, y + 4, label, "end", INK2, 11, 600))
    parts.append(f'<line x1="{x(target_ms):.1f}" x2="{x(target_ms):.1f}" y1="16" y2="114" stroke="{RED}" '
                 'stroke-width="2"/>')
    parts.append(_text(x(target_ms), 10, f"target {target_ms:.0f} ms", "middle", RED, 10, 600))
    parts.append("</svg>")
    return "".join(parts)


def ladder_svg(ladder: list[tuple[str, float]], label: str) -> str:
    """Horizontal bars from 0, one per separate model; the last bar is the main model."""
    w, left, right, row = 420, 150.0, 368.0, 26
    top = _nice_max([v for _, v in ladder])

    def x(v: float) -> float:
        return left + (right - left) * v / top

    h = row * len(ladder) + 26
    parts = [f'<svg class="ladder" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">']
    for i, (name, v) in enumerate(ladder):
        y = 8 + i * row
        main = i == len(ladder) - 1
        color = BLUE if main else "#9CA3AF"
        parts.append(_text(left - 8, y + 13, name, "end", INK if main else INK2, 11, 600 if main else 400))
        parts.append(f'<rect x="{left}" y="{y + 3}" width="{max(x(v) - left, 1):.1f}" height="14" fill="{color}"/>')
        parts.append(_text(x(v) + 6, y + 14, _f4(v), "start", INK if main else INK2, 11, 600 if main else 400))
    y0 = 8 + len(ladder) * row
    parts.append(f'<line x1="{left}" x2="{right}" y1="{y0}" y2="{y0}" stroke="{LIGHT}"/>')
    parts.append(_text(left, y0 + 14, _f4(0), "start", MUTED, 9) + _text(right, y0 + 14, _f4(top), "end", MUTED, 9))
    parts.append("</svg>")
    return "".join(parts)


def _cell_bar(v: float | None, color: str) -> str:
    if v is None:
        return '<td class="na">not applied</td>'
    return (f'<td class="num"><span class="cbar"><span style="width:{v * 100:.1f}%;background:{color}"></span></span>'
            f"{_pct(v)}</td>")


def status_line(diff: float, low: float, high: float) -> tuple[str, str]:
    """(css class, text) for a paired-bootstrap result. Significant = interval entirely above or below zero."""
    ci = f"{diff:+.4f}, 95% CI [{low:+.4f}, {high:+.4f}]"
    if low > 0:
        return "sig", f"↑ significant gain ({ci})"
    if high < 0:
        return "sig-down", f"↓ significant drop ({ci})"
    return "ns", f"≈ gain not significant ({ci})" if diff >= 0 else f"≈ drop not significant ({ci})"


# --- Page -------------------------------------------------------------------------------------------

CSS = f"""
*{{box-sizing:border-box}}
body{{margin:0;background:#FAFAFA;color:{INK};font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,
"Helvetica Neue",Arial,sans-serif}}
.wrap{{max-width:1160px;margin:0 auto;padding:.9rem 1.1rem 1.2rem}}
h1{{font-size:1.35rem;margin:0 0 .15rem;font-weight:650}}
h2{{font-size:.76rem;text-transform:uppercase;letter-spacing:.05em;color:{MUTED};margin:0 0 .4rem;font-weight:650}}
h3{{font-size:.95rem;margin:0 0 .2rem;font-weight:650}}
.sub{{color:{INK2};margin:0}}
.prov{{color:{MUTED};font-size:.78rem;margin:.2rem 0 0}}
.num,.prov,.bullet,.latency,.ladder,table,.card{{font-variant-numeric:tabular-nums}}
section{{background:#FFFFFF;padding:.65rem .9rem;margin-top:.7rem}}
.g1{{display:grid;grid-template-columns:repeat(3,minmax(270px,1fr));gap:1.4rem}}
.g2{{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:.7rem}}
.g2 section,.g3 section{{margin-top:.7rem}}
.g3{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:.7rem}}
svg{{display:block;width:100%;height:auto;min-width:260px}}
.status{{font-size:.82rem;margin:.15rem 0 0}}
.status.sig{{color:{BLUE};font-weight:600}}.status.ns{{color:{MUTED}}}.status.sig-down{{color:{INK2}}}
.status.plain{{color:{MUTED}}}
.note{{color:{MUTED};font-size:.78rem;margin:.35rem 0 0}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:12px}}
th{{text-align:left;font-weight:600;color:{MUTED};font-size:11px;padding:.2rem .3rem;vertical-align:bottom;
border-bottom:1px solid {LIGHT}}}
td{{padding:.2rem .3rem;border-bottom:1px solid #F3F4F6;vertical-align:middle}}
th.num{{text-align:right}}td.num{{text-align:right;white-space:nowrap}}
td.na{{color:{MUTED};text-align:right;font-style:italic;white-space:nowrap}}
tr.l1 td:first-child{{padding-left:1rem;color:{INK2}}}
td .note{{font-size:11px}}
tr.top td{{font-weight:600}}
.cbar{{display:inline-block;width:32px;height:6px;background:#F3F4F6;margin-right:.3rem;vertical-align:middle}}
.cbar span{{display:block;height:6px}}
.foot{{color:{INK2};font-size:.82rem;margin:.25rem 0 0}}
.card p{{margin:0 0 .2rem}}
.card .meta{{color:{MUTED};font-size:.78rem}}
.card .move{{color:{GREEN};font-weight:650;margin:.15rem 0 .35rem}}
.chip{{display:inline-block;color:{GREEN};font-weight:600}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:.8rem;margin-top:.5rem}}
.cols h3{{font-size:.78rem;color:{MUTED};text-transform:uppercase;letter-spacing:.04em}}
table.hist td{{padding:.1rem .3rem}}
table.hist th{{font-size:.74rem}}
.t{{color:{MUTED};white-space:nowrap}}
.ev{{font-size:.78rem;color:{INK2}}}
.tag{{font-size:.72rem;color:{MUTED};border:1px solid {LIGHT};padding:0 .3rem}}
.tag.bought{{color:{GREEN};border-color:#BBF7D0}}
details{{margin-top:.3rem}}
summary{{cursor:pointer;color:{INK2};font-size:.86rem}}
ol.recs{{list-style:none;margin:0;padding:0;font-size:.88rem}}
ol.recs li{{display:flex;align-items:center;gap:.35rem;padding:.14rem .3rem}}
ol.recs li.hit{{color:{GREEN};font-weight:650;background:#F0FDF4}}
.rank{{width:1.4rem;color:{MUTED};text-align:right}}
.ok{{width:.9rem;color:{GREEN};font-weight:800}}
.up{{color:{GREEN};font-size:.78rem;font-weight:600;margin-left:auto}}
.down{{color:{MUTED};font-size:.78rem;margin-left:auto}}
.legend{{color:{MUTED};font-size:.78rem;margin:.35rem 0 0}}
@media (max-width:720px){{.g1,.g2,.g3,.cols{{grid-template-columns:1fr}}.wrap{{padding:1rem .7rem 1.5rem}}
section{{padding:.8rem .75rem}}}}
"""


def _segment_table(rows: list[SegmentRow]) -> str:
    body = []
    for r in rows:
        share = f" ({_pct(r.share)})" if r.share is not None else ""
        cls = "l1" if r.level else "top"
        rec = (f'<td class="num">{_f4(r.main_recall)}</td>' if r.main_recall is not None else "<td></td>")
        rec2 = (f'<td class="num">{_f4(r.rerank_recall)}</td>' if r.rerank_recall is not None
                else ('<td class="na">not applied</td>' if r.rerank_hit is None and r.main_recall is not None
                      else "<td></td>"))
        body.append(f'<tr class="{cls}"><td>{escape(r.label)}<span class="note">{escape(share)}</span></td>'
                    f'<td class="num">{r.buyers:,}</td>{_cell_bar(r.main_hit, BLUE)}{_cell_bar(r.rerank_hit, INK2)}'
                    f"{rec}{rec2}</tr>")
    return ('<div class="scroll"><table><thead><tr><th>Segment</th><th class="num">Buyers</th>'
            '<th class="num">Hit rate: main model</th><th class="num">Hit rate: reranker</th>'
            '<th class="num">Recall@10: main</th><th class="num">Recall@10: reranker</th></tr></thead>'
            f"<tbody>{''.join(body)}</tbody></table></div>")


def render_dashboard(d: DashboardData) -> str:
    title = "Two-stage recommender: evaluation and serving dashboard"
    r_cls, r_txt = status_line(*d.bootstrap["recall@10"])
    n_cls, n_txt = status_line(*d.bootstrap["ndcg@10"])
    lat = d.latency
    main_lo, main_hi = lat.p95["E07-first"]
    rr_lo, rr_hi = lat.p95["rerank=true"]
    verdict = []
    for name, (lo, hi) in (("Main model", (main_lo, main_hi)), ("Reranker", (rr_lo, rr_hi))):
        if hi <= 100:
            verdict.append(f"<b>{name}</b> {lo:.0f}–{hi:.0f} ms: meets target")
        else:
            verdict.append(f'<b>{name}</b> {lo:.0f}–{hi:.0f} ms: <span style="color:{RED};font-weight:650">'
                           "✗ misses target</span>")
    cause = (f" Cause given in docs/latency.md: queueing in one Python process (GIL); a single E08 request takes "
             f"about {lat.e08_request_ms:.1f} ms (median, in process)." if lat.gil_cause else "")
    rss_lo, rss_hi = lat.rss_gb
    head = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>'
            f"<style>{CSS}</style></head><body><div class=\"wrap\">"
            f'<header><h1>{escape(title)}</h1><p class="sub">{escape(d.subtitle)}</p>'
            f'<p class="prov">{escape(d.provenance)}</p></header>')
    g1 = ('<section><h2>Headline results, all test buyers</h2><div class="g1">'
          "<div><h3>Recall@10</h3>"
          f"{bullet_svg(d.recall[0], d.recall[1], d.recall_bands, _f4, 'Recall@10 bullet graph')}"
          f'<p class="status {r_cls}">{escape(r_txt)}</p></div>'
          f"<div><h3>NDCG@10</h3>{bullet_svg(d.ndcg[0], d.ndcg[1], d.ndcg_bands, _f4, 'NDCG@10 bullet graph')}"
          f'<p class="status {n_cls}">{escape(n_txt)}</p></div>'
          f"<div><h3>Top-10 hit rate</h3>{bullet_svg(d.hit_rate[0], d.hit_rate[1], [], _pct, 'Hit rate bullet graph')}"
          f'<p class="status plain">share of {d.n_buyers:,} test buyers with at least one bought item in the top-10'
          "</p></div></div>"
          '<p class="legend">Bar = main model (E07-first, rule-based candidate list) &middot; black tick = LightGBM '
          "reranker (E08) as comparison &middot; grey bands = baselines &middot; every scale starts at 0.</p>"
          "</section>")
    g2 = ('<div class="g2"><section><h2>Hit rate by segment</h2>'
          f"{_segment_table(d.segments)}<p class=\"note\">{escape(d.no_history_note)}</p></section>"
          f'<section><h2>Serving latency: p95 of /recommend at {lat.concurrency} concurrent requests</h2>'
          f"{latency_svg(lat)}"
          f'<p class="foot">{" &middot; ".join(verdict)}.{escape(cause)}</p>'
          f'<p class="note">Startup {lat.startup_s:.0f} s &middot; process RSS {rss_lo:.2f}–{rss_hi:.2f} GB '
          f"(peak {lat.rss_peak_mb:,.0f} MB) &middot; {d.candidate_n} candidates per buyer. "
          "Source: docs/latency.md (after options A and B).</p></section></div>")
    g3 = ('<div class="g3"><section><h2>Baseline ladder: Recall@10 of each separate model</h2>'
          f"{ladder_svg(d.ladder, 'Recall@10 baseline ladder')}"
          f'<p class="note">Separate models, not a funnel. Candidate recall@200 of the main model: '
          f"{_f4(d.recall_at_200)} (the most any reranker of its 200 candidates can reach).</p></section>"
          f'<section class="card"><h2>{escape(d.card_title)}</h2>{d.card_html}</section></div>')
    return head + g1 + g2 + g3 + "</div></body></html>"

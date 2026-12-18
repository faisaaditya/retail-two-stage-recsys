"""Static HTML demo: a few test buyers, their history, and the top-10 of E07-first vs E08.

Buyers are drawn at random with a fixed seed from several groups (with and without history,
hit and missed), so that failed examples are shown too. The HTML uses no CDN,
JavaScript or external files; the CSS is written inside the page.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from html import escape

import numpy as np
import pandas as pd

# (group name, condition on the per-buyer columns). Order = order on the page.
GROUPS = [
    ("With history: E08 improves on E07-first", lambda d: d["has_history"] & (d["e08_ndcg"] > d["e07_ndcg"])),
    ("With history: hit by both", lambda d: d["has_history"] & (d["e07_hits"] > 0) & (d["e08_ndcg"] == d["e07_ndcg"])),
    ("With history: E08 worse than E07-first", lambda d: d["has_history"] & (d["e08_ndcg"] < d["e07_ndcg"])),
    ("With history: missed by both", lambda d: d["has_history"] & (d["e07_hits"] == 0) & (d["e08_hits"] == 0)),
    ("No history: hit (popularity)", lambda d: ~d["has_history"] & (d["e07_hits"] > 0)),
    ("No history: missed", lambda d: ~d["has_history"] & (d["e07_hits"] == 0)),
]
WIB = timezone(timedelta(hours=7))
SHOW_HISTORY = 6  # latest events shown directly; the rest go in <details>
MAX_HISTORY = 30  # at most this many events are written to the page (keeps the file small)
SHOW_BOUGHT = 5


@dataclass
class Case:
    group: str
    visitorid: int
    pred_ts: int
    bought: list[int]
    history: pd.DataFrame  # timestamp, event, itemid (newest first)
    e07: list[int]
    e08: list[int]
    e07_pos: dict[int, int] = field(default_factory=dict)  # item -> position in the full E07-first list
    e07_ndcg: float = 0.0
    e08_ndcg: float = 0.0


def select_buyers(per_buyer: pd.DataFrame, per_group: int, seed: int) -> list[tuple[str, int]]:
    """(group, visitorid) for at most `per_group` buyers per group; each buyer is in one group only.

    `per_buyer` has the columns visitorid, has_history, e07_hits, e08_hits, e07_ndcg, e08_ndcg.
    """
    rng = np.random.default_rng(seed)
    taken: set[int] = set()
    out = []
    for name, cond in GROUPS:
        pool = per_buyer.loc[cond(per_buyer), "visitorid"].sort_values().to_numpy()
        pool = pool[~np.isin(pool, list(taken))]
        pick = rng.choice(pool, size=min(per_group, len(pool)), replace=False) if len(pool) else []
        for v in sorted(int(x) for x in pick):
            taken.add(v)
            out.append((name, v))
    return out


def _hit_rate(part: pd.DataFrame, col: str) -> float:
    return float((part[col] > 0).mean()) if len(part) else 0.0


def summary_rows(per_buyer: pd.DataFrame, shown: list[tuple[str, int]]) -> list[tuple[str, int, int, float, float]]:
    """(row, buyers, cases shown, E07 hit rate, E08 hit rate).

    Hit rate = share of buyers with >= 1 hit in the top-10.
    """
    n_shown = pd.Series([g for g, _ in shown]).value_counts() if shown else pd.Series(dtype=int)
    rows = []
    segments = [("All test buyers", per_buyer["has_history"] | ~per_buyer["has_history"]),
                ("With history", per_buyer["has_history"]), ("No history", ~per_buyer["has_history"])]
    segments += [(name, cond(per_buyer)) for name, cond in GROUPS]
    for name, mask in segments:
        part = per_buyer[mask]
        rows.append((name, len(part), int(n_shown.get(name, 0)),
                     _hit_rate(part, "e07_hits"), _hit_rate(part, "e08_hits")))
    return rows


def _time(ms: int, tz=UTC) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=tz).strftime("%Y-%m-%d %H:%M")


def _short(ms: int) -> str:
    """History event time in WIB, short form (e.g. 13 Sep 15:27)."""
    return datetime.fromtimestamp(ms / 1000, tz=WIB).strftime("%d %b %H:%M")


def _shift(item: int, rank: int, e07_pos: dict[int, int]) -> str:
    """E08 rank shift against the item position in the E07-first list."""
    old = e07_pos.get(item)
    if old is None:
        return ""
    if old > 10:
        return f' <span class="up">&uarr; from #{old}</span>'
    if old > rank:
        return f' <span class="up">&uarr;{old - rank}</span>'
    if old < rank:
        return f' <span class="down">&darr;{rank - old}</span>'
    return ""


def _rec_list(items: list[int], bought: set[int], seen: set[int], e07_pos: dict[int, int] | None = None) -> str:
    rows = []
    for r, i in enumerate(items, start=1):
        hit = i in bought
        mark = '<span class="ok" aria-label="bought">&#10003;</span>' if hit else '<span class="ok"></span>'
        tags = ' <span class="tag new">new</span>' if i not in seen else ""
        shift = _shift(i, r, e07_pos) if e07_pos is not None else ""
        rows.append(f'<li{" class=\"hit\"" if hit else ""}><span class="rank">{r}</span>{mark}'
                    f'<span class="item">item {i}</span>{tags}{shift}</li>')
    return '<ol class="recs">' + "".join(rows) + "</ol>"


def _hit_badge(name: str, items: list[int], bought: set[int]) -> str:
    h, n = len(set(items) & bought), len(bought)
    cls, word = ("hit", "hit") if h else ("miss", "miss")
    return f'<span class="badge {cls}">{name}: {word} {h}/{n}</span>'


def _badges(c: Case) -> str:
    bought = set(c.bought)
    if c.e08_ndcg > c.e07_ndcg:
        verdict = '<span class="badge better">E08 ranks better</span>'
    elif c.e08_ndcg < c.e07_ndcg:
        verdict = '<span class="badge worse">E08 ranks worse</span>'
    else:
        verdict = '<span class="badge same">same ranking quality</span>'
    return f"{_hit_badge('E07-first', c.e07, bought)}{_hit_badge('E08', c.e08, bought)}{verdict}"


def _history(c: Case, bought: set[int]) -> str:
    if not len(c.history):
        return '<p class="empty">No events before this visit. Both models fall back to recent popularity.</p>'
    later = ' <span class="tag bought" title="bought later in the test window">&#10003; bought</span>'

    def rows(h: pd.DataFrame) -> str:
        return "".join(f"<tr><td class=\"t\">{_short(int(t))}</td><td><span class=\"ev ev-{escape(str(e))}\">"
                       f"{escape(str(e))}</span></td><td>item {int(i)}{later if int(i) in bought else ''}</td></tr>"
                       for t, e, i in zip(h["timestamp"], h["event"], h["itemid"], strict=False))

    head = "<thead><tr><th>when (WIB)</th><th>event</th><th>item</th></tr></thead>"
    out = (f'<div class="scroll"><table class="hist">{head}'
           f'<tbody>{rows(c.history.head(SHOW_HISTORY))}</tbody></table></div>')
    rest = c.history.iloc[SHOW_HISTORY:MAX_HISTORY]
    hidden = len(c.history) - SHOW_HISTORY - len(rest)
    if len(rest):
        out += (f'<details class="more"><summary>{len(rest)} older events</summary>'
                f'<div class="scroll"><table class="hist"><tbody>{rows(rest)}</tbody></table></div>'
                + (f'<p class="note">and {hidden} earlier events not shown</p>' if hidden > 0 else "")
                + "</details>")
    return out


def _bought(items: list[int]) -> str:
    chip = lambda i: f'<span class="chip">item {i}</span>'  # noqa: E731
    shown = "".join(chip(i) for i in items[:SHOW_BOUGHT])
    if len(items) <= SHOW_BOUGHT:
        return shown
    rest = "".join(chip(i) for i in items[SHOW_BOUGHT:])
    return f'{shown}<details class="inline"><summary>+{len(items) - SHOW_BOUGHT} more</summary>{rest}</details>'


CSS = """
:root{--bg:#f4f5f7;--card:#fff;--ink:#1f2328;--muted:#5b6470;--line:#e3e6ea;--accent:#2f5bd3;
--hit:#1a7f37;--hit-bg:#dcf5e3;--miss:#b42318;--miss-bg:#fde7e5;--new:#6f42c1;--new-bg:#efe7fb;--same-bg:#eef0f3}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:1.5rem 1rem 3rem}
header.hero{background:linear-gradient(135deg,#1f3b8f,#2f5bd3);color:#fff;border-radius:14px;
padding:1.6rem 1.6rem 1.3rem}
.hero h1{margin:0 0 .3rem;font-size:1.7rem;line-height:1.25}.hero p{margin:.2rem 0;opacity:.92}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr));gap:.8rem;margin-top:1.1rem}
.stat{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.25);border-radius:10px;padding:.7rem .9rem}
.stat .label{font-size:.82rem;text-transform:uppercase;letter-spacing:.04em;opacity:.85}
.stat .value{font-size:1.55rem;font-weight:700;font-variant-numeric:tabular-nums}
.stat .sub{font-size:.85rem;opacity:.85}
.how{margin-top:1rem;font-size:.95rem}
section.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1rem 1.2rem;
margin-top:1rem}
.panel h2{margin:.1rem 0 .6rem;font-size:1.15rem}
.models{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:.8rem}
.model{border-left:4px solid var(--accent);padding:.2rem .8rem;font-size:.95rem}
.model.e08{border-color:var(--new)}.model b{display:block}
.legend{display:flex;flex-wrap:wrap;gap:.5rem 1.2rem;font-size:.92rem;margin-top:.8rem;align-items:center}
.scroll{overflow-x:auto}
table{border-collapse:collapse;font-size:.93rem;width:100%}
th,td{padding:.3rem .5rem;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{font-size:.8rem;text-transform:uppercase;letter-spacing:.03em;color:var(--muted);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
details.group{background:var(--card);border:1px solid var(--line);border-radius:12px;margin-top:1rem;overflow:hidden}
details.group>summary{list-style:none;cursor:pointer;padding:.9rem 1.2rem;display:flex;flex-wrap:wrap;gap:.4rem 1rem;
align-items:center;justify-content:space-between}
details.group>summary::-webkit-details-marker{display:none}
details.group>summary .gname{font-weight:650;font-size:1.05rem}
details.group>summary .gname::before{content:"\\25B8";display:inline-block;margin-right:.5rem;transition:transform .15s}
details.group[open]>summary .gname::before{transform:rotate(90deg)}
details.group>summary .gstats{color:var(--muted);font-size:.9rem}
.cases{padding:0 1rem 1rem;display:grid;gap:1rem}
.case{border:1px solid var(--line);border-radius:10px;padding:.9rem 1rem;background:#fcfcfd}
.case-head{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;margin-bottom:.4rem}
.meta{color:var(--muted);font-size:.9rem;margin:.2rem 0}
.bought-row{display:flex;flex-wrap:wrap;gap:.3rem;align-items:center;margin:.4rem 0 .6rem}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(250px,100%),1fr));gap:1rem}
.col{min-width:0}
.col h3{margin:.3rem 0 .4rem;font-size:.85rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.badge{display:inline-block;font-size:.82rem;font-weight:600;border-radius:999px;padding:.1rem .65rem;
border:1px solid transparent}
.badge.hit,.badge.better{background:var(--hit-bg);color:var(--hit);border-color:#b7e4c4}
.badge.miss,.badge.worse{background:var(--miss-bg);color:var(--miss);border-color:#f6c5bf}
.badge.same{background:var(--same-bg);color:var(--muted);border-color:var(--line)}
.chip{display:inline-block;font-size:.85rem;background:var(--hit-bg);color:var(--hit);border-radius:6px;
padding:.05rem .5rem}
ol.recs{list-style:none;margin:0;padding:0;font-size:.95rem}
ol.recs li{display:flex;align-items:center;gap:.4rem;padding:.25rem .45rem;border-radius:6px;
font-variant-numeric:tabular-nums}
ol.recs li:nth-child(odd){background:#f6f7f9}
ol.recs li.hit{background:var(--hit-bg);color:#0f5132;font-weight:650}
.rank{width:1.5rem;color:var(--muted);text-align:right;font-weight:400}
.ok{width:1rem;color:var(--hit);font-weight:800}
.item{flex:0 1 auto}
.tag{font-size:.75rem;border-radius:4px;padding:0 .35rem;border:1px solid}
.tag.new{color:var(--new);border-color:#cdb8f0;background:var(--new-bg)}
.tag.bought{color:var(--hit);border-color:#b7e4c4;background:var(--hit-bg)}
.up,.down{font-size:.8rem;font-weight:600;margin-left:auto}.up{color:var(--hit)}.down{color:var(--miss)}
.ev{font-size:.8rem;border-radius:4px;padding:0 .35rem;background:var(--same-bg)}
.ev-addtocart{background:#fff4d6;color:#7a5200}.ev-transaction{background:var(--hit-bg);color:var(--hit)}
td.t{color:var(--muted)}
.empty{color:var(--muted);font-style:italic;font-size:.92rem;margin:.3rem 0}
details.more,details.inline{font-size:.9rem;margin-top:.3rem}details.inline{display:inline-block}
summary{cursor:pointer;color:var(--accent)}
.note{color:var(--muted);font-size:.88rem}
footer{color:var(--muted);font-size:.85rem;margin-top:1.5rem;text-align:center}
@media (max-width:600px){.wrap{padding:.8rem .6rem 2rem}header.hero{padding:1.1rem}.hero h1{font-size:1.35rem}
.stat .value{font-size:1.3rem}.case{padding:.7rem}.cases{padding:0 .6rem .8rem}th,td{padding:.3rem .4rem}}
"""

LEGEND = (
    '<div class="legend"><span><span class="ok">&#10003;</span> green row = bought in the test window</span>'
    '<span><span class="tag new">new</span> not in the visitor\'s history</span>'
    '<span><span class="up">&uarr;3</span> / <span class="down">&darr;2</span> E08 rank vs E07-first rank</span>'
    '<span><span class="badge hit">hit</span> / <span class="badge miss">miss</span> at least one / no bought item '
    "in the top-10</span></div>"
)


def render_html(cases: list[Case], title: str, intro: str, summary: list[tuple] | None = None,
                headline: list[tuple[str, str, str]] | None = None, models: str = "", footer: str = "") -> str:
    """One self-contained HTML page (no JavaScript and no external sources).

    headline = [(label, value, note)], the main numbers in the opening section.
    """
    parts = [f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
             f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>'
             f'<style>{CSS}</style></head><body><div class="wrap"><header class="hero"><h1>{escape(title)}</h1>{intro}']
    if headline:
        parts.append('<div class="stats">' + "".join(
            f'<div class="stat"><div class="label">{escape(lab)}</div><div class="value">{escape(val)}</div>'
            f'<div class="sub">{escape(sub)}</div></div>' for lab, val, sub in headline) + "</div>")
    parts.append("</header>")
    if models:
        parts.append(f'<section class="panel"><h2>The two models</h2>{models}{LEGEND}</section>')
    else:
        parts.append(f'<section class="panel">{LEGEND}</section>')
    if summary:
        rows = "".join(f"<tr><td>{escape(n)}</td><td class=\"num\">{b:,}</td><td class=\"num\">{s or ''}</td>"
                       f"<td class=\"num\">{r7:.1%}</td><td class=\"num\">{r8:.1%}</td></tr>"
                       for n, b, s, r7, r8 in summary)
        parts.append('<section class="panel"><h2>Hit rate by group</h2><p class="note">Share of buyers with at least '
                     "one bought item in the top-10. All test buyers are counted, not only the cases shown.</p>"
                     '<div class="scroll"><table><thead><tr><th>Group</th><th class="num">Buyers</th>'
                     '<th class="num">Shown</th><th class="num">E07-first</th><th class="num">E08</th></tr></thead>'
                     f"<tbody>{rows}</tbody></table></div></section>")
    stats = {n: (b, r7, r8) for n, b, _, r7, r8 in (summary or [])}
    groups: dict[str, list[Case]] = {}
    for c in cases:
        groups.setdefault(c.group, []).append(c)
    for gi, (g, gcases) in enumerate(groups.items()):
        st = stats.get(g)
        gstats = (f"{len(gcases)} shown of {st[0]:,} buyers &middot; hit rate E07-first {st[1]:.0%}, E08 {st[2]:.0%}"
                  if st else f"{len(gcases)} shown")
        parts.append(f'<details class="group"{" open" if gi == 0 else ""}><summary><span class="gname">{escape(g)}'
                     f'</span><span class="gstats">{gstats}</span></summary><div class="cases">')
        for c in gcases:
            bought = set(c.bought)
            seen = set(c.history["itemid"].tolist())
            parts.append(
                f'<article class="case"><div class="case-head">{_badges(c)}</div>'
                f'<div class="meta">Visitor {c.visitorid} &middot; prediction time {_time(c.pred_ts, WIB)} WIB '
                f"({_time(c.pred_ts)} UTC)</div>"
                f'<div class="bought-row"><span class="note">Bought in test window:</span>'
                f'{_bought(sorted(bought))}</div>'
                f'<div class="cols"><div class="col"><h3>History before the visit</h3>{_history(c, bought)}</div>'
                f'<div class="col"><h3>E07-first top-10</h3>{_rec_list(c.e07, bought, seen)}</div>'
                f'<div class="col"><h3>E08 top-10</h3>{_rec_list(c.e08, bought, seen, c.e07_pos)}</div></div>'
                "</article>")
        parts.append("</div></details>")
    if footer:
        parts.append(f"<footer>{footer}</footer>")
    parts.append("</div></body></html>")
    return "\n".join(parts)

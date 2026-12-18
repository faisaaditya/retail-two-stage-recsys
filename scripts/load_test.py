"""Simple load test for `GET /recommend` (AC8 in docs/PRD.md); standard library and pandas only.

  uvicorn recsys.api.app:app --port 8000          # another terminal, wait until /health answers
  python scripts/load_test.py --requests 300 --concurrency 1 4 8

Visitors are drawn with a fixed seed: some from events.csv (they have history in the API), the rest ids
not in the data (no history). Each (rerank, concurrency) combination starts with warm-up requests
that are not counted. Latency is measured on the client side (send until the body is fully read), one
keep-alive connection per thread. Results are printed as a Markdown table.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import platform
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in percent, 0 < q <= 100).

    The smallest value with >= q% of the data at or below it.
    """
    if not values:
        raise ValueError("values is empty")
    if not 0 < q <= 100:
        raise ValueError(f"q must be in (0, 100], got {q}")
    s = sorted(values)
    return s[max(1, math.ceil(q / 100 * len(s))) - 1]


def visitor_mix(known: list[int], n: int, share_unknown: float, seed: int, unknown_start: int) -> list[int]:
    """n visitorids: round(n * share_unknown) unknown ids (unknown_start, unknown_start + 1, ...), the rest
    drawn at random (with replacement) from `known`; the order is shuffled with the same seed."""
    if not 0 <= share_unknown <= 1:
        raise ValueError(f"share_unknown must be in [0, 1], got {share_unknown}")
    rng = random.Random(seed)
    n_unknown = round(n * share_unknown)
    if n_unknown < n and not known:
        raise ValueError("known is empty")
    ids = [unknown_start + i for i in range(n_unknown)] + [rng.choice(known) for _ in range(n - n_unknown)]
    rng.shuffle(ids)
    return ids


def summarize(latencies_ms: list[float], errors: int, wall_s: float) -> dict:
    return {"n": len(latencies_ms), "errors": errors, "rps": len(latencies_ms) / wall_s if wall_s > 0 else float("nan"),
            "p50": percentile(latencies_ms, 50), "p95": percentile(latencies_ms, 95),
            "p99": percentile(latencies_ms, 99), "max": max(latencies_ms)}


class _Worker:
    """One keep-alive connection per thread."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self.conn: http.client.HTTPConnection | None = None

    def get(self, path: str) -> tuple[float, int, bytes]:
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=60)
        t0 = time.perf_counter()
        try:
            self.conn.request("GET", path)
            resp = self.conn.getresponse()
            body = resp.read()
            status = resp.status
        except (OSError, http.client.HTTPException):
            self.conn.close()
            self.conn = None
            status, body = 0, b""
        return (time.perf_counter() - t0) * 1000, status, body


def run(url: str, visitors: list[int], k: int, rerank: bool, concurrency: int) -> tuple[list[float], int, float, int]:
    """Latencies of successful requests (ms), error count, total duration (s), number of answers with has_history."""
    u = urlsplit(url)
    paths = [f"/recommend?{urlencode({'visitorid': v, 'k': k, 'rerank': str(rerank).lower()})}" for v in visitors]
    chunks = [paths[i::concurrency] for i in range(concurrency)]

    def worker(chunk: list[str]) -> list[tuple[float, int, bytes]]:
        w = _Worker(u.hostname, u.port or 80)
        return [w.get(p) for p in chunk]

    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as ex:
        results = [r for part in ex.map(worker, chunks) for r in part]
    wall = time.perf_counter() - t0
    ok = [ms for ms, status, _ in results if status == 200]
    with_history = sum(json.loads(body)["has_history"] for _, status, body in results if status == 200)
    return ok, len(results) - len(ok), wall, with_history


def known_visitors(raw_dir: Path, limit: int, seed: int) -> tuple[list[int], int]:
    import pandas as pd

    ids = pd.read_csv(raw_dir / "events.csv", usecols=["visitorid"])["visitorid"].drop_duplicates()
    sample = ids.sample(n=min(limit, len(ids)), random_state=seed).tolist()
    return sample, int(ids.max()) + 1


def machine() -> str:
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    mem = next((line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemTotal")), "0")
    n_cpu = len(__import__('os').sched_getaffinity(0))
    return f"{cpu}, {n_cpu} CPUs visible, {int(mem) / 1024**2:.1f} GB RAM, {platform.platform()}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--requests", type=int, default=300, help="measured requests per combination")
    ap.add_argument("--warmup", type=int, default=20, help="warm-up requests per combination (not counted)")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--rerank", choices=["false", "true", "both"], default="both")
    ap.add_argument("--share-unknown", type=float, default=0.5, help="share of unknown visitors (no history)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    u = urlsplit(args.url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
    conn.request("GET", "/health")
    health = json.loads(conn.getresponse().read())
    known, unknown_start = known_visitors(args.raw_dir, 10_000, args.seed)
    reranks = {"false": [False], "true": [True], "both": [False, True]}[args.rerank]
    if True in reranks and not health["reranker_loaded"]:
        raise SystemExit("E08 model is not loaded on the server; run with --rerank false")

    print(f"Machine: {machine()}")
    print(f"Server: {args.url}, data until {health['data_until']}; {args.requests} measured requests + {args.warmup} "
          f"warm-up per row; k = {args.k}; {args.share_unknown:.0%} unknown visitors; seed {args.seed}\n")
    print("| Model | Concurrency | Requests | With history | Errors | Requests/s | p50 ms | p95 ms | p99 ms | Max ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for i, rerank in enumerate(reranks):
        for j, c in enumerate(args.concurrency):
            seed = args.seed + 100 * i + j
            run(args.url, visitor_mix(known, args.warmup, args.share_unknown, seed + 10_000, unknown_start),
                args.k, rerank, c)
            vis = visitor_mix(known, args.requests, args.share_unknown, seed, unknown_start)
            lat, err, wall, hist = run(args.url, vis, args.k, rerank, c)
            s = summarize(lat, err, wall)
            name = "rerank=true (E08 when there is history)" if rerank else "E07-first"
            print(f"| {name} | {c} | {s['n']} | {hist} | {s['errors']} | {s['rps']:.1f} | "
                  f"{s['p50']:.1f} | {s['p95']:.1f} | {s['p99']:.1f} | {s['max']:.1f} |", flush=True)


if __name__ == "__main__":
    main()

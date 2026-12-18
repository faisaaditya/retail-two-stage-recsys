# `/recommend` latency: exploratory measurements

> **AC8 status (decided 2026-12-17, `PRD.md`):** the measurement conditions were set after the measurements below. AC8 is measured on E07-first: 8 concurrent requests, 300 requests after 20 warm-up requests, half the visitors without history, one uvicorn process, the machine in the Conditions section. Result after options A and B: p95 59–75 ms, **met**. E08 (`rerank=true`) is optional, reported separately, and not part of AC8. The measurements before options A and B are exploratory. The numbers here are **not** a decision that AC8 is met or failed. No code or config has been changed to optimise.

Measured 2026-12-17 (evening), API from `src/recsys/api/` after the five step-1 decisions were applied. Two code states, same measurement settings:

- **Before:** the code before options A and B. This is the "Results" section and "Breakdown of one E08 request".
- **After A + B:** options A and B implemented (approved by the project owner 2026-12-17). This is the "After options A and B" section below.

## Conditions

API setup: co-visitation table from clean train + val, static popularity from clean train, the same as the test evaluation (decision 2026-12-17). Startup and warm-up requests are not counted (AC8 decision, 2026-12-17). The other AC8 conditions were decided after this measurement (see the status above).

| Item | Value |
|---|---|
| Machine | AMD Ryzen 7 260 w/ Radeon 780M Graphics, 16 CPUs visible in WSL, 7.8 GB RAM visible in WSL; Linux 6.18.58.1-microsoft-standard-WSL2, Ubuntu 24.04.5, Python 3.12 (`~/venvs/ecomrec`) |
| Server | `uvicorn recsys.api.app:app --port 8000 --log-level warning`: 1 process, 1 worker, no Docker; full RetailRocket data; E08 model `data/models/e08_lgbm.txt` loaded |
| Client | `scripts/load_test.py` on the same machine: threads + `http.client`, one keep-alive connection per thread; latency measured at the client (send until the body has been read) |
| Requests | 300 measured per row, after 20 warm-up requests that are not counted; k = 10 |
| Visitor mix | 50% random visitorids from `events.csv` (have history in the API), 50% ids that are not in the data (without history); seed 42 (run 1) and 7 (run 2) |
| Concurrency | 1, 4, 8 client threads |
| Startup and memory | startup 28 s; server RSS 1.29 GB after startup, 1.88 GB after both runs (not investigated yet: allocator cache or memory growth) |

`rerank=true` uses E08 only for visitors with history, so in the `rerank=true` rows half the requests (without history) still go through E07-first. That is why p50 is low and p95 is high.

## Results (before options A and B)

Run 1 (seed 42):

| Model | Concurrency | Requests | With history | Errors | Requests/s | p50 ms | p95 ms | p99 ms | Max ms |
|---|---|---|---|---|---|---|---|---|---|
| E07-first | 1 | 300 | 150 | 0 | 78.5 | 11.7 | 16.1 | 41.1 | 45.7 |
| E07-first | 4 | 300 | 150 | 0 | 76.8 | 47.4 | 80.2 | 127.7 | 130.2 |
| E07-first | 8 | 300 | 150 | 0 | 75.7 | 100.2 | 143.5 | 177.5 | 231.0 |
| rerank=true (E08 when there is history) | 1 | 300 | 150 | 0 | 10.2 | 23.3 | 214.7 | 233.6 | 290.5 |
| rerank=true (E08 when there is history) | 4 | 300 | 150 | 0 | 9.2 | 215.5 | 865.5 | 921.6 | 941.9 |
| rerank=true (E08 when there is history) | 8 | 300 | 150 | 0 | 9.0 | 434.1 | 1749.3 | 1859.4 | 1992.7 |

Run 2 (seed 7, to see the variation):

| Model | Concurrency | Requests | With history | Errors | Requests/s | p50 ms | p95 ms | p99 ms | Max ms |
|---|---|---|---|---|---|---|---|---|---|
| E07-first | 1 | 300 | 150 | 0 | 80.2 | 12.0 | 15.4 | 17.1 | 46.8 |
| E07-first | 4 | 300 | 150 | 0 | 80.4 | 48.3 | 62.9 | 105.0 | 122.9 |
| E07-first | 8 | 300 | 150 | 0 | 75.0 | 101.6 | 144.4 | 159.4 | 171.3 |
| rerank=true (E08 when there is history) | 1 | 300 | 150 | 0 | 9.9 | 25.4 | 214.1 | 239.0 | 242.2 |
| rerank=true (E08 when there is history) | 4 | 300 | 149 | 0 | 9.4 | 234.3 | 842.7 | 972.6 | 1048.9 |
| rerank=true (E08 when there is history) | 8 | 300 | 150 | 0 | 9.2 | 396.2 | 1661.4 | 1943.0 | 2518.0 |

What the numbers show:

- E07-first at concurrency 1: p95 about 15 to 16 ms.
- Throughput stops at about 75 to 80 requests/s for E07-first, and about 9 to 10 for `rerank=true`, whatever the concurrency. The work is Python/pandas in one process (GIL), so extra threads only add queueing: p95 rises roughly in proportion to concurrency (E07-first with 4 threads about 63 to 80 ms, with 8 threads about 144 ms).
- `rerank=true`: p95 about 214 ms even at concurrency 1, because one E08 request takes about 0.2 s (breakdown below).
- An earlier run with the old setup (tables from all events) gave similar numbers; the table setup does not change latency in any meaningful way.

To repeat: run the server in one terminal, then `python scripts/load_test.py --requests 300 --concurrency 1 4 8 [--seed 7]`.

## Breakdown of one E08 request (before options A and B)

`python scripts/profile_rerank.py --visitors 30 --cprofile`: in process, without HTTP, 30 visitors with history (seed 42), after one warm-up. Median per request:

| Stage | Median ms | p95 ms |
|---|---|---|
| history lookup | 0.5 | 0.8 |
| E08: E07-first candidates (n = 200) | 9.8 | 15.6 |
| ↳ of which 7-day popularity (`ctx.fill`) | 6.6 | 11.0 |
| E08: buyer and buyer x item features | 11.3 | 17.5 |
| E08: co-visitation features | 1.6 | 2.3 |
| **E08: 7-day item and category features** | **150.9** | **203.0** |
| E08: tidy frame | 2.0 | 2.7 |
| E08: `build_features` total | 177.9 | 230.4 |
| E08: LightGBM predict (200 rows) | 1.7 | 3.8 |
| E08: `rank_frame` (predict + sort) | 4.1 | 9.8 |
| all stages | 207.4 | 257.9 |

The LightGBM model itself is cheap (about 2 ms). About 85% of the time is in `_item_and_category_features` (`features/build.py`). According to cProfile (30 requests, 6.6 s in `build_features`; the machine was slightly busier than for the table above):

1. **`_Stream.unique_visitor_counts`: about 80 ms per request.** For every request, `np.unique(..., axis=1)` runs over all (item, visitor) pairs in the 7-day window (transactions and views), followed by `bincount` over about 233 thousand items. The result depends only on `pred_ts`, and in the API all requests use the same `pred_ts`.
2. **`category_at`: about 74 ms per request.** Called 3 times per request (candidates, history, 7-day transactions); each call re-sorts the whole category history (788,214 rows) and then runs `merge_asof`.
3. The rest: 7-day view/addtocart counts (`bincount`, also dependent only on `pred_ts`), `ctx.fill` (7-day popularity for candidate filling, about 7 ms per request, also dependent only on `pred_ts`), and small pandas overheads.

E07-first (k = 10) takes about 10 ms, of which about 7 ms is also `ctx.fill`.

## Optimisation options (A and B done 2026-12-17; C and D deferred 2026-12-17; E not done)

Options A to C do not change the offline numbers: the output must be bit-for-bit identical, which can be proven with tests that compare against the current path.

| # | Option | Estimated effect | Risk / notes |
|---|---|---|---|
| A (done) | **Cache per `pred_ts`** for every result that depends only on time: 7-day item counts (unique buyers, unique viewers, views, addtocart), the 7-day popularity list (`ctx.fill`), and 7-day transactions per category. In the API `pred_ts` is fixed, so in practice this is computed once at startup; in offline evaluation many requests also share a `pred_ts` per session | E08 about −75 to −90 ms (unique_visitor_counts, bincount, fill); E07-first about −7 ms (from ~10 to ~3 ms) | Code changes in `features/build.py` and `candidates/recent.py`; needs equality tests. Small extra memory (a few arrays as long as the number of items) |
| B (done) | **Sort the category history once** when `FeatureContext` is created, not in every `category_at`; or, for a fixed `pred_ts`, an array mapping item → current category | E08 about −30 to −45 ms | Small change; rule R2-a (records < pred_ts) still holds |
| C (deferred) | Reduce pandas overhead for a single request (small groupby/merge in `_request_features`, `rank_frame`) | E08 about −10 to −20 ms | More code; small gain. Do it after A and B are measured |
| D (deferred) | **Several uvicorn workers** (`--workers N`) | Throughput rises about N times; p95 at high concurrency drops | Each worker loads its own data: about 1.1 to 1.5 GB per worker, while WSL sees 7.8 GB RAM. This is a config and memory decision (PRD: serving memory still **to decide**) |
| E | Ranker with fewer features or without categories | Unclear | Changes the model and the offline numbers; needs a new experiment. Not recommended before A and B |

Rough estimate before the work (actual results in the next section): A + B bring one E08 request from about 210 ms to about 90 to 110 ms (still close to the 100 ms limit, so C or D may still be needed), and E07-first to about 3 to 5 ms. This has not been measured yet; each option is measured before and after with `scripts/profile_rerank.py` and `scripts/load_test.py`.

## After options A and B

**Code changes** (no change to config, model or features):

- **A:**
  - `FeatureContext.window_stats(pred_ts)` (`features/build.py`) stores the 7-day item counts and 7-day transactions per category for the last 4 `pred_ts` values (`WINDOW_CACHE`), with a lock so it is safe to use from several threads.
  - `ranking_at` in `candidates/recent.py` (7-day popularity list) is cached with `lru_cache` for the last 64 (pred_ts, k) pairs (`RANKING_CACHE`).
- **B:** `CategoryIndex` (`features/category.py`) sorts the category history once when `FeatureContext` is created, then answers each query with one `searchsorted`. The rule is the same as `category_at`: the last record with timestamp < pred_ts (R2-a). `category_at` remains as the reference.

**Evidence that results did not change:**

- **Compared with the old code (git HEAD) on the full data**, one run, a temporary script outside the repo. The results are bit-for-bit identical (`assert_frame_equal`, `check_exact=True`) for:
  - E08 features of all test buyers, 211,400 rows with varying pred_ts;
  - features of 300 random visitors at the API pred_ts, 60,000 rows;
  - their E07-first lists.
- **New tests:**
  - `tests/test_category.py`: `CategoryIndex` = `category_at` on 2,000 random queries, with many timestamp ties, items without records, and times outside the range.
  - `tests/test_features.py`: features with the cache = features from a fresh context, also after the cache is full and an old pred_ts is computed again.
- **`tests/test_api.py`:** API list = offline list for E07-first and E08, still passes.

**Load test after A + B** (same settings: 300 requests + 20 warm-up, concurrency 1/4/8, 50% unknown visitors, seeds 42 and 7, same machine):

Run 1 (seed 42):

| Model | Concurrency | Requests | With history | Errors | Requests/s | p50 ms | p95 ms | p99 ms | Max ms |
|---|---|---|---|---|---|---|---|---|---|
| E07-first | 1 | 300 | 150 | 0 | 192.6 | 4.9 | 7.7 | 11.9 | 14.7 |
| E07-first | 4 | 300 | 150 | 0 | 177.5 | 20.1 | 31.6 | 106.5 | 115.0 |
| E07-first | 8 | 300 | 150 | 0 | 171.2 | 43.9 | 74.6 | 92.8 | 103.9 |
| rerank=true (E08 when there is history) | 1 | 300 | 150 | 0 | 48.1 | 9.5 | 44.3 | 57.2 | 92.0 |
| rerank=true (E08 when there is history) | 4 | 300 | 150 | 0 | 30.2 | 69.8 | 291.6 | 317.6 | 370.6 |
| rerank=true (E08 when there is history) | 8 | 300 | 150 | 0 | 30.4 | 145.4 | 548.3 | 641.2 | 666.1 |

Run 2 (seed 7):

| Model | Concurrency | Requests | With history | Errors | Requests/s | p50 ms | p95 ms | p99 ms | Max ms |
|---|---|---|---|---|---|---|---|---|---|
| E07-first | 1 | 300 | 150 | 0 | 195.2 | 4.5 | 8.9 | 10.8 | 13.2 |
| E07-first | 4 | 300 | 150 | 0 | 168.7 | 22.6 | 34.8 | 39.7 | 41.8 |
| E07-first | 8 | 300 | 150 | 0 | 181.0 | 44.0 | 58.5 | 73.7 | 74.9 |
| rerank=true (E08 when there is history) | 1 | 300 | 150 | 0 | 44.8 | 11.5 | 47.2 | 64.8 | 127.6 |
| rerank=true (E08 when there is history) | 4 | 300 | 149 | 0 | 30.2 | 66.8 | 290.3 | 326.7 | 401.2 |
| rerank=true (E08 when there is history) | 8 | 300 | 150 | 0 | 30.3 | 147.8 | 576.7 | 652.7 | 684.7 |

p95 summary (range over the two runs):

| Model | Concurrency | Before | After A + B |
|---|---|---|---|
| E07-first | 1 | 15–16 ms | 8–9 ms |
| E07-first | 4 | 63–80 ms | 32–35 ms |
| E07-first | 8 | 143–144 ms | 59–75 ms |
| rerank=true | 1 | 214–215 ms | 44–47 ms |
| rerank=true | 4 | 843–866 ms | 290–292 ms |
| rerank=true | 8 | 1661–1749 ms | 548–577 ms |

Throughput rises from about 75–80 to about 170–195 requests/s (E07-first), and from about 9–10 to about 30–48 (`rerank=true`). Queueing from the single process (GIL) remains: the `rerank=true` p95 rises sharply at concurrency 4 and 8. Options C and D have not been done.

**Breakdown of one E08 request after A + B** (`python scripts/profile_rerank.py --visitors 30 --cprofile`, same settings):

| Stage | Median ms before | Median ms after | p95 ms after |
|---|---|---|---|
| E07: full `candidates()`, k = 10 | 9.8 | 2.6 | 4.5 |
| E08: candidates (n = 200) | 9.8 | 2.9 | 4.1 |
| E08: buyer and buyer x item features | 11.3 | 11.7 | 14.6 |
| E08: co-visitation features | 1.6 | 1.4 | 1.9 |
| E08: 7-day item and category features | 150.9 | 9.7 | 13.8 |
| E08: `build_features` total | 177.9 | 28.6 | 34.9 |
| E08: `rank_frame` (predict + sort) | 4.1 | 3.6 | 5.2 |
| all stages | 207.4 | 40.7 | 49.5 |

The remaining time is now spread over small pandas overheads (groupby, merge, join per request); the largest stage is the buyer features (about 12 ms). This is option C territory.

**Memory and startup:**

| | Before | After A + B |
|---|---|---|
| Startup | 28 s | 19 s |
| RSS after startup | 1.29 GB | 1.33 GB |
| RSS after two load-test runs | 1.88 GB | 1.35 GB |

The earlier memory growth no longer appears after A + B. Guess (not investigated): the growth came from large temporary arrays per request (sorting the category history and `np.unique` over the 7-day window) that the allocator held on to. The new caches themselves are small: 4 x 4 arrays as long as the number of items (about 30 MB) plus 64 lists.

**Decision 2026-12-17:** options C and D are **deferred**, because E08 is only optional and E07-first already meets AC8. The E08 queueing at 4 and 8 concurrent requests stays recorded above.

## Inside Docker Compose (exploratory, 2026-12-17)

Not part of AC8, because AC8 is measured with one uvicorn process directly in WSL. This is only a comparison.

- **Setup:**
  - container from `docker compose up` (image `python:3.12-slim`, Python 3.12.16; same numpy, pandas and lightgbm versions), Docker Engine 29.10.2 on WSL Ubuntu;
  - client `scripts/load_test.py` in WSL to `localhost:8000`, same machine;
  - AC8 conditions: 8 concurrent requests, 300 requests after 20 warm-up, 50% visitors without history.

| Model | Seed | Requests/s | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|
| E07-first | 42 | 108.2 | 67.5 | 106.4 | 118.5 |
| E07-first | 7 | 153.4 | 49.7 | 80.5 | 98.3 |
| E07-first | 42 (repeat) | 146.8 | 52.3 | 76.7 | 116.7 |
| E07-first | 7 (repeat) | 145.4 | 54.9 | 70.9 | 84.1 |
| E07-first | 42 (2nd repeat) | 147.4 | 51.6 | 80.3 | 104.3 |
| rerank=true | 42 | 26.6 | 182.0 | 611.4 | 725.4 |
| rerank=true | 7 | 24.7 | 233.7 | 706.1 | 793.4 |

Results:

- **E07-first:** in the container p95 is 71–106 ms over five runs; one of the five is above 100 ms, the first run, right after startup. Outside the container p95 is 59–75 ms. The container is slightly slower and more variable; the cause has not been investigated.
- **Container memory:** 1.22 GiB after startup, 2.17 GiB after these runs. The 2.17 figure turned out to be page cache of the CSV files becoming active, not process memory; see the Diagnosis section.
- **The one run with p95 106 ms:** did not repeat in the next 10 runs (59–76 ms); see the Diagnosis section.

## Diagnosis: container latency and memory (2026-12-17, measurement only, no fix yet)

### Memory

A fresh container (`docker compose up`), then 4 E07-first runs and 3 `rerank=true` runs, each with 8 concurrent requests and 300 requests. After each run, `docker stats`, the RSS of the uvicorn process (`/proc/1/status`), and the cgroup memory.stat were measured:

| When | docker stats | Process RSS | cgroup anon | cgroup file (page cache) |
|---|---|---|---|---|
| after startup | 1.29 GiB | 1,320 MB | 1,285 MB | 1,070 MB |
| after E07-first run 1 | 1.45 GiB | 1,394 MB | 1,355 MB | 1,070 MB |
| after E07-first runs 2 to 4 | 1.45 GiB | 1,394 MB | 1,358 MB | 1,070 MB |
| after rerank run 1 | 1.47 GiB | 1,409 MB | 1,370 MB | 1,070 MB |
| after rerank runs 2 and 3 | 1.47 GiB | 1,409 MB | 1,370–1,373 MB | 1,070 MB |
| after the host reads the CSV files (`cat data/raw/*.csv > /dev/null`) | **2.30 GiB** | 1,409 MB | 1,370 MB | 1,070 MB (active_file 113 -> 965 MB) |

Findings:

- **The process does not leak memory.** RSS rises about 75 MB on the first run, about 15 MB on the first rerank run, then stays flat (VmHWM 1,458 MB unchanged). The most likely cause: per-thread malloc arenas and the A + B caches filling up; the window cache holds at most 4 pred_ts values.
- **The earlier 2.17 GiB figure was page cache of the data files, not the process.** The container reads the CSVs (about 940 MB) at startup, and that page cache is charged to the container's cgroup. While those pages are "inactive", `docker stats` does not count them. As soon as the same files are read again from the host (earlier by the comparison script that reads `events.csv`; here with `cat`), the pages become "active" and are counted. The kernel can reclaim this memory when needed. Without a memory limit in compose, it has no effect other than a number that looks large.
- **The local growth 1.29 -> 1.88 GB before A + B** (process RSS, not page cache) no longer appears after A + B (stable at about 1.35 GB). That fits the large temporary arrays per request in the old code (sorting 788 thousand category rows and `np.unique` over the 7-day window) being held in malloc arenas. This conclusion comes from the before/after comparison, without an allocator profile.

### E07-first latency in the container

| | Container: restart 1 | Container: restart 2 | Local: start 1 | Local: start 2 |
|---|---|---|---|---|
| p95 run 1 (right after startup + 20 warm-up) | 75.5 ms | 59.0 ms | 60.7 ms | 66.5 ms |
| p95 run 2 | 65.6 ms | 67.3 ms | 63.7 ms | 60.4 ms |
| p95 run 3 | 64.7 ms | 67.3 ms | 65.5 ms | 72.2 ms |
| requests/s | 161–167 | 161–173 | 166–174 | 167–172 |

Conditions: AC8 (8 concurrent requests, 300 requests, seed 42, 50% without history), run one after another on the same evening. Plus 4 container runs in the memory test above (seeds 41–44): p95 61.9–73.4 ms.

Findings:

- **The container is not slower.** Over 10 container runs, p95 is 59–76 ms; locally 60–72 ms. The difference is within the run-to-run variation.
- **The configuration is the same.** The container sees 16 CPUs without a limit (`cpu.max` = max). The uvicorn command is the same (1 process, default loop and worker). No thread variables (OMP, OpenBLAS) in either place. numpy, pandas and lightgbm have the same versions; Python 3.12.16 in the container, 3.12.3 locally.
- **The first-run effect does not repeat.** The first run after startup is not consistently slower (75.5 and 59.0 ms).
- **The load-test client uses about 2 s of CPU per run**, roughly one core out of 16. The client does not run out of CPU, but its threads compete for the GIL in their own process; this applies equally to the container and local runs.
- **The cause of the earlier 106 ms run cannot be proven.** That run came right after the comparison script (pandas reading `events.csv`) and after the second local server was stopped, so the machine was most likely busy. p99 above 100 ms also shows up occasionally locally (114.7 ms). This means a single 300-request run is fairly noisy near the limit.

### Options (decision 2026-12-17: M1 done; M2, L1, L2 deferred)

| # | Option | For |
|---|---|---|
| M1 (done) | Leave it; note in `setup.md` that `docker stats` also counts active page cache, and use the process RSS or `cgroup anon` for process memory | memory |
| M2 (deferred) | Memory limit in compose (e.g. `mem_limit` about 2 GB) so page cache is squeezed first; needs testing so the container does not OOM at startup (peak 1,458 MB) | memory |
| L1 (deferred) | Stronger AC8 protocol: several runs (e.g. 5), report the median and maximum p95, and run while the machine is idle; this changes the AC8 measurement conditions, so it needs a decision | latency variation |
| L2 (deferred) | Load-test client with several processes instead of threads, so the client's GIL is not measured as well | latency variation |

### How to measure memory (decision M1, 2026-12-17)

Serving memory is reported as **process memory**: the RSS of the uvicorn process (VmRSS in `/proc/<pid>/status`), or `anon` in the cgroup `memory.stat` for the container. **Not** the `docker stats` figure, because that also counts active page cache of the data files, and can rise by about 1 GB just because the CSV files are read again from the host.

```bash
# outside the container (uvicorn pid)
ps -o rss= -p <pid> | awk '{print $1/1024 " MB"}'
# inside the container (uvicorn = PID 1)
docker compose exec api sh -c 'grep -E "VmRSS|VmHWM" /proc/1/status; grep "^anon " /sys/fs/cgroup/memory.stat'
```

Reference figures after A + B: about 1.32 to 1.41 GB RSS (peak 1,458 MB), flat after repeated load tests.

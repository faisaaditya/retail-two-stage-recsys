# PRD: two-stage product recommender

Last updated: 2026-12-17. Values marked **to decide** are not chosen yet; fill them in before the work that depends on them starts.

## Problem

An online store wants to show each visitor the products they are most likely to **buy**, using what they viewed, added to cart and bought before. Most visitors are new (see `research.md`), so the system must work well without a purchase history.

## Goals

- Rank products a visitor buys in the next time window higher than simple baselines do.
- Serve recommendations fast enough for a product page.
- Show the work clearly: one evaluation pipeline, documented experiments, honest limits.

## Non-goals

- Paid cloud, Kubernetes, orchestration, full authentication (an API key is enough).
- Sequential transformer models (covered by the SimDCL v2 project).
- Rating prediction (RMSE); this is implicit feedback.

## Metrics

**Primary offline (decides which model wins):** Recall@10 and NDCG@10 on **purchases** in the test window, temporal split (train, 14 days validation, 14 days test). No random split, so nothing from the future leaks into training.

**Secondary offline:** MAP@10, catalogue coverage, long-tail share, candidate recall@N (share of bought items inside the candidate list), and every metric per segment: returning vs new buyers, popular vs long-tail items.

**System:** p95 latency of `/recommend` under 100 ms on the laptop, measured with the load test script.

**Online (only if a public demo exists):** click-through on demo recommendations. Treat it as illustration, not proof; demo traffic is not real shoppers.

## Constraints

| Constraint | Value |
|---|---|
| Hardware | Laptop, CPU only, about 16 GB RAM, WSL Ubuntu |
| Latency | p95 < 100 ms for `/recommend` (README; measurement conditions in AC8) |
| Memory of the serving process | No fixed limit. Measured as process RSS, not `docker stats` (decision M1, 2026-12-17): 1.32 to 1.41 GB after options A and B, peak 1,458 MB (`latency.md`, How to measure memory). A memory limit (option M2) is deferred (decided 2026-12-17, `latency.md`, Options) |
| Cold start | about 81% of test buyers have no events in train + val; 58.9% (623 of 1,057) of test buyers have no events at all before their purchase session, including earlier visits in the test window (`session-gap.md`); must get useful results |
| Data | RetailRocket only; item properties hashed except category |
| Dependencies | minimal; each new one recorded in `docs/setup.md` |

## Acceptance criteria

| # | Criterion | Threshold |
|---|---|---|
| AC1 | Every model evaluated by the same harness, same split, same buyers | yes/no |
| AC2 | Random recommender scores near zero (harness sanity check) | yes/no |
| AC3 | Main model beats global popularity on Recall@10 and NDCG@10, test window, all buyers. Main model = E07-first (decided 2026-12-17, `experiments.md`): echo of the buyer's history, then co-visitation, then rolling popularity. E08 (LightGBM LambdaRank) is only an optional reranker for buyers with history; it is not used as the main model because R4 fails on Recall@10 | paired bootstrap per buyer (`DESIGN.md`, Significance), E07-first minus E01: the 95% interval is above zero for Recall@10 and for NDCG@10. Decided 2026-12-18, after the test numbers were known. **Met** (`experiments.md`, AC3 check): Recall@10 +0.2488 [0.2235, 0.2758], NDCG@10 +0.2204 [0.1970, 0.2455] |
| AC4 | The optional reranker (E08), if used, beats the list it reranks, E07-first (the best candidate source), on NDCG@10 | paired bootstrap per buyer (`DESIGN.md`, Significance): the confidence interval of the NDCG@10 difference does not include zero; confidence level 95% (decided 2026-12-17, `DESIGN.md`, Significance) |
| AC5 | Results reported separately for new and returning buyers | yes/no |
| AC6 | Candidate recall@N reported (upper bound for any reranker) | N = 200 (decided 2026-12-17, `configs/eval.yaml`). Minimum (decided 2026-12-17): candidate recall@200 on test ≥ 0.35 for all buyers and ≥ 0.70 for buyers with history. This is a regression floor set **after** the measurement, from the E07-first test results (0.3540 and 0.7117, `experiments.md`), not a target written before the experiment. Later changes to the candidate sources must not fall below it |
| AC7 | No leakage: all features use only events before the label cutoff, with a pytest that checks it. Events of other visitors may be used if they happen before the prediction time, including in the val/test windows (decision 2026-12-17, `DESIGN.md`) | test passes |
| AC8 | `/recommend` p95 latency, main model E07-first (API `src/recsys/api/`). Measurement conditions (decided 2026-12-17): `scripts/load_test.py`, 8 concurrent requests, 300 measured requests after 20 warm-up requests, half of the visitors without history (unknown ids), one uvicorn process, this laptop (AMD Ryzen 7 260, 7.8 GB RAM visible in WSL Ubuntu 24.04; details in `latency.md`); startup and warm-up are not counted. These conditions were set **after** exploratory measurement (`latency.md`), like the AC6 minimum, not before the experiment. Result 2026-12-17 after options A and B: p95 59–75 ms (two runs, seeds 42 and 7), so **met**. E08 (`rerank=true`) is optional and not part of AC8; reported separately: p95 44–47 ms with 1 concurrent request, 290–292 ms with 4, 548–577 ms with 8 (options C and D deferred) | < 100 ms |
| AC9 | `/recommend` never returns an error or an empty list for an unknown visitor (fallback in `flow.md`) | test passes |
| AC10 | Results reproducible from config and seed | rerun gives same numbers for deterministic models |

## Edge cases

- New visitor with no history and no context. Accepted as a cold-start limit (decision 2026-12-18, option D; `experiments.md`, "Buyers without history"): they get 7-day rolling popularity.
- New visitor with item context (viewing a product page).
- Returning visitor whose history is only views.
- Item in the request that was not in training data.
- Item without a category.
- Very heavy visitors (bot candidates) in training and at request time. The request-time part is **Planned, not implemented**: the API has no bot check at request time (see `flow.md`, Fallbacks). The training part is done (D3 cleaning).
- `k` larger than the number of candidates.

## Open decisions

| ID | Question | Why it matters |
|---|---|---|
| D1 | Does evaluation use the buyer's events inside the test window before the purchase (session context), or only train + validation history? | With history only, about 81% of buyers (test buyers without events in train + val) get popularity by definition. With session context, item-to-item methods can help them. **Decided 2026-12-17: yes.** Any of the buyer's events strictly before the prediction time (the purchase timestamp) may be used, including test-window session events; nothing at or after it. Same for all models. Detail 2026-12-17: prediction time = the **start of the session** (a gap > 30 minutes splits sessions) that holds the first purchase in the evaluation window, so events in the purchase session itself are not used; earlier visits, including in the test window, may still be used. Numbers with the prediction time at the first purchase are reported as a comparison (`DESIGN.md`, `session-gap.md`). **Decision 2026-12-18 (point 5, buyers without history):** D1 does not change. Buyers without events before the purchase session are accepted as a cold-start limit (option D). A comparison scenario with the prediction time after the first event of the purchase session (option B) is deferred; if it is done, the main numbers still follow D1 (`experiments.md`, "Buyers without history") |
| D2 | Recall@K denominator: number of bought items, or min(K, bought items)? | Changes the absolute numbers; must be the same for all models. **Decided 2026-12-17:** Recall@10 is computed per buyer over the unique items they bought in the test window (hits in the top-10 divided by the number of unique items bought, not min(K, ...)), then averaged over buyers |
| D3 | Remove bots before evaluation too, or only from training? | Affects which buyers count in the test set. **Decided 2026-12-17:** all buyers are evaluated, plus an extra report without visitors above 47 events (p99.9 of events per visitor, see `bot-threshold.md`). In train, only visitors above 47 events who never addtocart or transaction are dropped. Detail 2026-12-17: for the extra report, the 47 events are counted in the evaluation window itself |
| D4 | Thresholds marked **to decide** above | Acceptance |

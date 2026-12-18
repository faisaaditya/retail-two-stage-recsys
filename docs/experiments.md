# Experiment log

One change per experiment. Every run uses the same harness and split (`DESIGN.md`, Evaluation standard). Write the hypothesis before running, and the decision right after.

MLflow runs logged before this change use the old Indonesian metric names (for example `recall_at_10/dengan_history`), including the E07 and E08 runs of 2026-12-18; later runs use the English segment names (for example `recall_at_10/with_history`).

## How to add a row

1. Pick the next ID (E00, E01, ...).
2. Write the hypothesis and the single change compared with the reference run.
3. Run, log to MLflow, copy the numbers and the run id here. **Decision 2026-12-17:** MLflow is not installed yet; it will be installed once there are more experiments. Until then, the numbers are recorded in this document and the run script (e.g. `scripts/run_baselines.py`) is written in the MLflow run column so the run can be repeated. **Decisions F1 to F7, 2026-12-17:** MLflow is installed as an option (`--mlflow`; `setup.md`, MLflow section). Only the E07 and E08 test runs were rerun with logging (2026-12-18); E00 to E06 stay in this document only. The run id in the MLflow run column is the parent run (parameters, config, `output.md`); the metrics are in one child run per model, and the E08 booster is in the E08 child run as `model/e08_booster.txt`. Everything is on the local server (`./mlruns/`, not in git), experiment `retail-two-stage-recsys`.
4. Decide: **keep** (becomes the new reference), **drop**, or **rerun** (with the reason).
5. If the result settles an assumption in `research.md`, update its status there.

## Runs

| ID | Date | Hypothesis | Change vs reference | Reference | Recall@10 all / new / returning | NDCG@10 all / new / returning | MLflow run | Decision |
|---|---|---|---|---|---|---|---|---|
| E00 | 2026-12-17 | The harness is correct: random scores near zero | Random recommender (seed 42) | none | 0.0009 / 0.0012 / 0.0000 | 0.0003 / 0.0004 / 0.0000 | not logged (MLflow not installed yet); `scripts/run_baselines.py` | |
| E01 | 2026-12-17 | Global popularity from the train window is a fair first bar | Global popularity (number of unique buyers in clean train) | E00 | 0.0284 / 0.0284 / 0.0285 | 0.0253 / 0.0244 / 0.0289 | not logged (MLflow not installed yet); `scripts/run_baselines.py` | |
| E02 | 2026-12-17 | Category popularity beats global popularity (A3) | Category popularity instead of global (category of the latest item in the history; without history = E01) | E01 | 0.0932 / 0.0830 / 0.1373 | 0.0623 / 0.0536 / 0.1000 | not logged (MLflow not installed yet); `scripts/run_baselines.py` | |
| E03 | 2026-12-17 | Cart-echo from earlier visits (cutoff at the start of the purchase session): better than E01 for returning buyers; the same as E01 for buyers without history before the purchase session (58.9% of test buyers), because their list is pure popularity; overall Recall@10 slightly above 0.24. Becomes the first number the ranker must beat | Items added to cart in visits before the purchase session first, then items viewed, each from the most recent; remaining slots filled by E01 | E01 | 0.2660 / 0.2318 / 0.4136 | 0.2426 / 0.2176 / 0.3504 | not logged (MLflow not installed yet); `scripts/run_baselines.py` | |
| E03-purchase | 2026-12-17 | Reference only, not for comparison with other models: with the cutoff at the time of the first purchase, repeating the cart and views of the purchase session almost solves the task ("repeat own history" test: Recall@10 0.94). Recorded only as evidence that this task is too easy | Same rule as E03, but `cutoff="purchase"` | none | 0.9503 / 0.9650 / 0.8869 | 0.9432 / 0.9588 / 0.8758 | not logged (MLflow not installed yet); `scripts/run_baselines.py` | |
| E04 | 2026-12-17 | A2: recent popularity (rolling per prediction time) beats E01, especially for buyers without history, because E01 is 2 to 4 weeks old at test time | Popularity = unique buyers per item from the events of all visitors in the N days before pred_ts (including events of other visitors in the evaluation window that already happened), ties ordered as in E01; N chosen on validation: 7 days (`configs/popularity.yaml`) | E01 | 0.0362 / 0.0337 / 0.0466 | 0.0256 / 0.0237 / 0.0337 | not logged (MLflow not installed yet); `scripts/run_recent_popularity.py` | |
| E05 | 2026-12-17 | E03 with the E04 fill: the same as E04 for buyers without history, and no worse than E03 for buyers with history | Remaining E03 slots filled by E04 (same N), not E01 | E03 | 0.2709 / 0.2377 / 0.4143 | 0.2430 / 0.2182 / 0.3497 | not logged (MLflow not installed yet); `scripts/run_recent_popularity.py` | |
| E06 | 2026-12-17 | Co-visitation (items viewed together in one session by other visitors) raises candidate recall@200 for buyers with history above E05 (test 0.6670). No change for buyers without history (0.1049), because they have no seed items | Co-visitation candidates from the 5 latest items in the buyer's history, then the E04 fill; chosen: raw score, uniform weights | E05 | 0.0716 / 0.0620 / 0.1132 | 0.0441 / 0.0385 / 0.0680 | not logged (MLflow not installed yet); `scripts/run_covisit.py` || drop as a standalone model; used as a candidate source in E07-first (decided 2026-12-17) |
| E07 | 2026-12-17 | Combining the E05 echo and co-visitation: Recall@10 no lower than E05 and candidate recall@200 higher | E05 echo + co-visitation, two merge modes computed side by side ("first" and "interleave"), then the E04 fill. Numbers in these columns: "first" (interleave: 0.2722 / 0.2426 / 0.4002 and 0.2387 / 0.2168 / 0.3331) | E05 | 0.2772 / 0.2444 / 0.4186 | 0.2457 / 0.2211 / 0.3516 | `b59f63cd1ea2451ba7f5eeb90ef835f2` (test, `scripts/run_covisit.py test --mlflow`, 2026-12-18; same numbers) || keep: E07-first becomes the new reference, merge mode "first"; interleave is not used (decided 2026-12-17) |
| E08 | 2026-12-17 | A ranker on the 200 E07-first candidates raises test NDCG@10 and Recall@10 above E07-first (bootstrap, 95% interval above zero), without lowering Recall@10 for buyers with history. The gain is bounded: the Recall@10 upper bound = candidate recall@200 (val 0.3413; test 0.3540), and on val only 84 buyers have a correct item in the top-200 but not in the top-10 | The E07-first order is replaced by LightGBM LambdaRank scores, only for buyers with history (second round; 4 windows, learning rate 0.02, 388 rounds); labels from several 14-day windows at the end of train, selection on validation, point-in-time categories (decisions R1 to R5 2026-12-17, `DESIGN.md`, ranker design) | E07-first | 0.2815 / 0.2465 / 0.4326 | 0.2524 / 0.2238 / 0.3754 | `bb08cc14db3a49a9be14e26af6ddf0d0` (test, `scripts/run_ranker.py test --mlflow`, 2026-12-18; same numbers, booster in the E08 child run) || not used as the main model (R4 fails on Recall@10); kept as an optional reranker for buyers with history (decided 2026-12-17) |

## Notes per run

Write a few lines per run only when something needs explaining (a surprise, a bug found, why a rerun).

### Week 2 baselines (E00 to E03, 2026-12-17)

The numbers in the Runs table are the **test** window (all / new / returning). Settings shared by all runs:

- Popularity = number of unique buyers per item in the cleaned train window (D3); ties are ordered by the number of addtocart events, then views, then itemid. Also used to fill the remaining slots of E02 and E03.
- Models are fitted on train only and evaluated on validation and test. Cutoff at the start of the purchase session (30-minute gap), except E03-purchase.
- validation: history = clean train + clean val, prior = raw train. test: history = clean train + clean val + test, prior = raw train + val.
- Item category from `load_category_map` (the latest `categoryid` value per item, ignoring the prediction time; categories rarely change, but this is a small leak). Decision 2026-12-17: recorded for now, not fixed yet (see `DESIGN.md`).
- Run with `python scripts/run_baselines.py` (18 seconds). Not logged to MLflow; the Decision column is not filled in yet.

Full results per segment, validation:

| Run | Segment | Buyers | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| E00 | all | 1,131 | 0.0000 | 0.0000 |
| E00 | new | 938 | 0.0000 | 0.0000 |
| E00 | returning | 193 | 0.0000 | 0.0000 |
| E00 | all without heavy (D3) | 1,090 | 0.0000 | 0.0000 |
| E00 | without history | 706 | 0.0000 | 0.0000 |
| E00 | with history | 425 | 0.0000 | 0.0000 |
| E01 | all | 1,131 | 0.0128 | 0.0125 |
| E01 | new | 938 | 0.0115 | 0.0107 |
| E01 | returning | 193 | 0.0192 | 0.0215 |
| E01 | all without heavy (D3) | 1,090 | 0.0131 | 0.0122 |
| E01 | without history | 706 | 0.0132 | 0.0128 |
| E01 | with history | 425 | 0.0122 | 0.0121 |
| E02 | all | 1,131 | 0.0817 | 0.0522 |
| E02 | new | 938 | 0.0680 | 0.0422 |
| E02 | returning | 193 | 0.1482 | 0.1012 |
| E02 | all without heavy (D3) | 1,090 | 0.0846 | 0.0538 |
| E02 | without history | 706 | 0.0132 | 0.0128 |
| E02 | with history | 425 | 0.1956 | 0.1177 |
| E03 | all | 1,131 | 0.2459 | 0.2258 |
| E03 | new | 938 | 0.1993 | 0.1872 |
| E03 | returning | 193 | 0.4722 | 0.4134 |
| E03 | all without heavy (D3) | 1,090 | 0.2452 | 0.2255 |
| E03 | without history | 706 | 0.0132 | 0.0128 |
| E03 | with history | 425 | 0.6324 | 0.5797 |
| E03-purchase | all | 1,131 | 0.9417 | 0.9404 |
| E03-purchase | new | 938 | 0.9564 | 0.9551 |
| E03-purchase | returning | 193 | 0.8702 | 0.8688 |
| E03-purchase | all without heavy (D3) | 1,090 | 0.9577 | 0.9537 |
| E03-purchase | without history | 12 | 0.0000 | 0.0000 |
| E03-purchase | with history | 1,119 | 0.9518 | 0.9505 |

Cart/view-echo upper bound (val, cutoff session): mean per buyer 0.2399, per item 0.2032
Cart/view-echo upper bound (val, cutoff purchase): mean per buyer 0.9428, per item 0.7063

Full results per segment, test:

| Run | Segment | Buyers | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| E00 | all | 1,057 | 0.0009 | 0.0003 |
| E00 | new | 858 | 0.0012 | 0.0004 |
| E00 | returning | 199 | 0.0000 | 0.0000 |
| E00 | all without heavy (D3) | 1,022 | 0.0010 | 0.0003 |
| E00 | without history | 623 | 0.0016 | 0.0005 |
| E00 | with history | 434 | 0.0000 | 0.0000 |
| E01 | all | 1,057 | 0.0284 | 0.0253 |
| E01 | new | 858 | 0.0284 | 0.0244 |
| E01 | returning | 199 | 0.0285 | 0.0289 |
| E01 | all without heavy (D3) | 1,022 | 0.0284 | 0.0242 |
| E01 | without history | 623 | 0.0238 | 0.0196 |
| E01 | with history | 434 | 0.0351 | 0.0334 |
| E02 | all | 1,057 | 0.0932 | 0.0623 |
| E02 | new | 858 | 0.0830 | 0.0536 |
| E02 | returning | 199 | 0.1373 | 0.1000 |
| E02 | all without heavy (D3) | 1,022 | 0.0958 | 0.0640 |
| E02 | without history | 623 | 0.0238 | 0.0196 |
| E02 | with history | 434 | 0.1928 | 0.1237 |
| E03 | all | 1,057 | 0.2660 | 0.2426 |
| E03 | new | 858 | 0.2318 | 0.2176 |
| E03 | returning | 199 | 0.4136 | 0.3504 |
| E03 | all without heavy (D3) | 1,022 | 0.2686 | 0.2452 |
| E03 | without history | 623 | 0.0238 | 0.0196 |
| E03 | with history | 434 | 0.6137 | 0.5626 |
| E03-purchase | all | 1,057 | 0.9503 | 0.9432 |
| E03-purchase | new | 858 | 0.9650 | 0.9588 |
| E03-purchase | returning | 199 | 0.8869 | 0.8758 |
| E03-purchase | all without heavy (D3) | 1,022 | 0.9681 | 0.9576 |
| E03-purchase | without history | 8 | 0.0000 | 0.0000 |
| E03-purchase | with history | 1,049 | 0.9575 | 0.9504 |

Cart/view-echo upper bound (test, cutoff session): mean per buyer 0.2531, per item 0.2266
Cart/view-echo upper bound (test, cutoff purchase): mean per buyer 0.9475, per item 0.7526

Reading:

- E00 is close to 0 in both windows, so the harness gives no free score (AC2).
- E01 is very low (Recall@10 test 0.0284, val 0.0128). Train popularity is 2 to 4 weeks old at test time; A2 (recent popularity) is worth testing on validation.
- E02 is far above E01 for buyers with history (test 0.1928 vs 0.0351; val 0.1956 vs 0.0122) and identical for buyers without history, as designed. This supports A3; the status of A3 in `research.md` was changed to supported (2026-12-17).
- **The E03 hypothesis holds.** In the "without history" segment, E03 is identical to E01 (test 0.0238 / 0.0196; val 0.0132 / 0.0128). For returning buyers, E03 is far above E01 (test 0.4136 vs 0.0285). Overall test Recall@10 is 0.2660, slightly above 0.24.
- The cart/view-echo upper bound is computed over all buyers. E03 overall goes slightly past it (0.2660 vs 0.2531 on test), because the popularity fill adds a few hits.
- E03 is the number the ranker must beat. The largest room is in the "without history" segment (623 test buyers), where all current baselines reach only 0.0238.

### E00

### E01

### E02

### E03

Run with the main cutoff (`cutoff="session"`, the start of the session that holds the first purchase; `DESIGN.md`, `session-gap.md`). Also report the share of bought items already in the buyer's cart or views before the start of the purchase session: that is the cart-echo upper bound.

Run results: see "Week 2 baselines" above. Upper bound (bought items already in addtocart/view before the start of the session): test 0.2531 per buyer, 0.2266 per item; val 0.2399 and 0.2032.

Reference numbers from the "repeat own history" test without the popularity fill (2026-12-17, not recorded as a run): Recall@10 all 0.2416, new 0.2093, returning 0.3810, without heavy visitors 0.2444, without history 0 (623 buyers), with history 0.5885 (434 buyers).

The "same as E01 for buyers without history" part of the hypothesis is tested with the harness segment "without history": the E03 and E01 numbers in that segment must be identical. The "better than E01" part shows most clearly in the "with history" segment.

### E04 and E05 (test of A2)

Written before the run (2026-12-17):

- Data: for each buyer, the events of all visitors with `pred_ts - N days <= timestamp < pred_ts`. The source is the same as the harness history: validation = clean train + clean val; test = clean train + clean val + test. No event at or after pred_ts is used (tested in `tests/test_recent.py`). This changes the old rule "signals from other visitors only from train or train + val"; see `DESIGN.md`.
- N grid: 1, 3, 7, 14, 30 days, and no limit (all events before pred_ts).
- Selection rule: the N with the highest validation Recall@10 over all buyers; ties broken by NDCG@10. Test is run **once** with the chosen N. E05 uses the same N, without a new selection.
- A2 in `research.md` is changed only if E04 beats E01 on validation and test, for all buyers and for the segment without history.

Results (2026-12-17). Grid on validation (`python scripts/run_recent_popularity.py val`, 86 seconds):

| N | Recall@10 all | NDCG@10 all | Recall@10 without history | Recall@10 with history |
|---|---|---|---|---|
| E01 (static) | 0.0128 | 0.0125 | 0.0132 | 0.0122 |
| 1 day | 0.0354 | 0.0235 | 0.0391 | 0.0291 |
| 3 days | 0.0449 | 0.0285 | 0.0504 | 0.0359 |
| **7 days** | **0.0455** | 0.0241 | 0.0499 | 0.0383 |
| 14 days | 0.0393 | 0.0228 | 0.0425 | 0.0341 |
| 30 days | 0.0339 | 0.0213 | 0.0386 | 0.0259 |
| no limit | 0.0155 | 0.0133 | 0.0174 | 0.0122 |

N chosen by the rule: 7 days. The gap to 3 days is very small (Recall@10 0.0455 vs 0.0449), while NDCG@10 for 3 days is higher (0.0285 vs 0.0241). The rule was followed anyway.

Test, run once with N = 7 (`python scripts/run_recent_popularity.py test`, 22 seconds):

| Run | Segment | Buyers | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| E01 | all | 1,057 | 0.0284 | 0.0253 |
| E01 | new | 858 | 0.0284 | 0.0244 |
| E01 | returning | 199 | 0.0285 | 0.0289 |
| E01 | all without heavy (D3) | 1,022 | 0.0284 | 0.0242 |
| E01 | without history | 623 | 0.0238 | 0.0196 |
| E01 | with history | 434 | 0.0351 | 0.0334 |
| E04 (7 days) | all | 1,057 | 0.0362 | 0.0256 |
| E04 (7 days) | new | 858 | 0.0337 | 0.0237 |
| E04 (7 days) | returning | 199 | 0.0466 | 0.0337 |
| E04 (7 days) | all without heavy (D3) | 1,022 | 0.0350 | 0.0239 |
| E04 (7 days) | without history | 623 | 0.0300 | 0.0198 |
| E04 (7 days) | with history | 434 | 0.0449 | 0.0339 |
| E03 | all | 1,057 | 0.2660 | 0.2426 |
| E03 | new | 858 | 0.2318 | 0.2176 |
| E03 | returning | 199 | 0.4136 | 0.3504 |
| E03 | all without heavy (D3) | 1,022 | 0.2686 | 0.2452 |
| E03 | without history | 623 | 0.0238 | 0.0196 |
| E03 | with history | 434 | 0.6137 | 0.5626 |
| E05 (7 days) | all | 1,057 | 0.2709 | 0.2430 |
| E05 (7 days) | new | 858 | 0.2377 | 0.2182 |
| E05 (7 days) | returning | 199 | 0.4143 | 0.3497 |
| E05 (7 days) | all without heavy (D3) | 1,022 | 0.2729 | 0.2451 |
| E05 (7 days) | without history | 623 | 0.0300 | 0.0198 |
| E05 (7 days) | with history | 434 | 0.6167 | 0.5633 |

Paired difference E04 − E01 per buyer, 5,000 bootstrap samples (seed 42), 95% interval:

| Window | Segment | Metric | Difference | 95% interval | Buyers won / lost |
|---|---|---|---|---|---|
| val | all | Recall@10 | +0.0327 | [+0.0219, +0.0436] | 47 / 11 |
| val | all | NDCG@10 | +0.0115 | [+0.0050, +0.0184] | 47 / 25 |
| val | without history | Recall@10 | +0.0367 | [+0.0231, +0.0516] | 30 / 6 |
| test | all | Recall@10 | +0.0077 | [−0.0000, +0.0159] | 28 / 9 |
| test | all | NDCG@10 | +0.0003 | [−0.0037, +0.0043] | 28 / 22 |
| test | without history | Recall@10 | +0.0062 | [−0.0034, +0.0163] | 11 / 4 |
| test | without history | NDCG@10 | +0.0002 | [−0.0049, +0.0045] | 11 / 9 |

Reading:

- Validation: recent popularity is clearly better than E01 (Recall@10 3.5 times higher). But N was also chosen on validation, so this number is optimistic.
- Test: Recall@10 rises from 0.0284 to 0.0362 and the direction of the wins is consistent (28 against 9 buyers), but the 95% interval touches zero, and NDCG@10 does not change. Recently popular items enter the top-10, but not at the top positions.
- **The status of A2 is not changed** (stays open): the evidence on test is not clear under the rule above.
- **Decision 2026-12-17:** E05 becomes the new reference (replacing E03) for the next runs, because it is never worse than E03 and slightly better for buyers without history. A2 stays open. The Decision column in the Runs table is filled in by the project owner.
- E05 is almost the same as E03 (Recall@10 0.2709 vs 0.2660). The gain comes only from the segment without history (0.0300 vs 0.0238), and buyers with history do not drop (0.6167 vs 0.6137). The E05 hypothesis holds, but the effect is small.
- The significance test uses a paired bootstrap with numpy; since 2026-12-17 this is the standard method in `DESIGN.md` (Wilcoxon is not used, scipy is not installed).

### Extra metrics for E00 to E05 (test, 2026-12-17)

`python scripts/run_extra_metrics.py` (97 seconds). Data settings are the same as runs E00 to E05; E04 and E05 use N = 7 days from `configs/popularity.yaml`. Metric definitions are in `DESIGN.md` (Also reported). The tables below were made before the catalogue, the head cutoff and N were decided, so all options are computed side by side. **Decision 2026-12-17:** coverage is reported over both catalogues, with train items (212,665) as the main number; long-tail head cutoff 50% (2,395 items); candidate recall uses N = 200. The head and N values are in `configs/eval.yaml`; `scripts/run_extra_metrics.py` now computes only those choices (the results equal the matching columns below).

Accuracy per segment (K = 10):

| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| E00 | all | 1,057 | 0.0009 | 0.0003 | 0.0001 |
| E00 | new | 858 | 0.0012 | 0.0004 | 0.0002 |
| E00 | returning | 199 | 0.0000 | 0.0000 | 0.0000 |
| E00 | all without heavy (D3) | 1,022 | 0.0010 | 0.0003 | 0.0001 |
| E00 | without history | 623 | 0.0016 | 0.0005 | 0.0002 |
| E00 | with history | 434 | 0.0000 | 0.0000 | 0.0000 |
| E01 | all | 1,057 | 0.0284 | 0.0253 | 0.0195 |
| E01 | new | 858 | 0.0284 | 0.0244 | 0.0191 |
| E01 | returning | 199 | 0.0285 | 0.0289 | 0.0212 |
| E01 | all without heavy (D3) | 1,022 | 0.0284 | 0.0242 | 0.0193 |
| E01 | without history | 623 | 0.0238 | 0.0196 | 0.0153 |
| E01 | with history | 434 | 0.0351 | 0.0334 | 0.0255 |
| E02 | all | 1,057 | 0.0932 | 0.0623 | 0.0483 |
| E02 | new | 858 | 0.0830 | 0.0536 | 0.0401 |
| E02 | returning | 199 | 0.1373 | 0.1000 | 0.0836 |
| E02 | all without heavy (D3) | 1,022 | 0.0958 | 0.0640 | 0.0498 |
| E02 | without history | 623 | 0.0238 | 0.0196 | 0.0153 |
| E02 | with history | 434 | 0.1928 | 0.1237 | 0.0955 |
| E03 | all | 1,057 | 0.2660 | 0.2426 | 0.2270 |
| E03 | new | 858 | 0.2318 | 0.2176 | 0.2063 |
| E03 | returning | 199 | 0.4136 | 0.3504 | 0.3165 |
| E03 | all without heavy (D3) | 1,022 | 0.2686 | 0.2452 | 0.2305 |
| E03 | without history | 623 | 0.0238 | 0.0196 | 0.0153 |
| E03 | with history | 434 | 0.6137 | 0.5626 | 0.5309 |
| E04 | all | 1,057 | 0.0362 | 0.0256 | 0.0171 |
| E04 | new | 858 | 0.0337 | 0.0237 | 0.0162 |
| E04 | returning | 199 | 0.0466 | 0.0337 | 0.0208 |
| E04 | all without heavy (D3) | 1,022 | 0.0350 | 0.0239 | 0.0165 |
| E04 | without history | 623 | 0.0300 | 0.0198 | 0.0138 |
| E04 | with history | 434 | 0.0449 | 0.0339 | 0.0217 |
| E05 | all | 1,057 | 0.2709 | 0.2430 | 0.2258 |
| E05 | new | 858 | 0.2377 | 0.2182 | 0.2050 |
| E05 | returning | 199 | 0.4143 | 0.3497 | 0.3153 |
| E05 | all without heavy (D3) | 1,022 | 0.2729 | 0.2451 | 0.2291 |
| E05 | without history | 623 | 0.0300 | 0.0198 | 0.0138 |
| E05 | with history | 434 | 0.6167 | 0.5633 | 0.5300 |

Coverage@10 and long-tail share@10. Column "Unique items" = number of distinct items across all top-10 lists of that segment:

| Run | Segment | Unique items | Coverage: train items | Coverage: items bought in train | Long-tail (head 20%) | Long-tail (head 50%) | Long-tail (head 80%) |
|---|---|---|---|---|---|---|---|
| E00 | all | 10,316 | 0.0485 | 0.0511 | 0.9985 | 0.9878 | 0.9667 |
| E00 | without history | 6,135 | 0.0288 | 0.0293 | 0.9986 | 0.9892 | 0.9687 |
| E00 | with history | 4,295 | 0.0202 | 0.0227 | 0.9984 | 0.9857 | 0.9638 |
| E01 | all | 10 | 0.0000 | 0.0010 | 0.0000 | 0.0000 | 0.0000 |
| E01 | without history | 10 | 0.0000 | 0.0010 | 0.0000 | 0.0000 | 0.0000 |
| E01 | with history | 10 | 0.0000 | 0.0010 | 0.0000 | 0.0000 | 0.0000 |
| E02 | all | 2,037 | 0.0096 | 0.1683 | 0.2816 | 0.1410 | 0.0686 |
| E02 | without history | 10 | 0.0000 | 0.0010 | 0.0000 | 0.0000 | 0.0000 |
| E02 | with history | 2,037 | 0.0096 | 0.1683 | 0.6857 | 0.3433 | 0.1671 |
| E03 | all | 1,466 | 0.0064 | 0.0579 | 0.1373 | 0.1197 | 0.1005 |
| E03 | without history | 10 | 0.0000 | 0.0010 | 0.0000 | 0.0000 | 0.0000 |
| E03 | with history | 1,466 | 0.0064 | 0.0579 | 0.3343 | 0.2915 | 0.2447 |
| E04 | all | 43 | 0.0002 | 0.0029 | 0.2773 | 0.1735 | 0.1143 |
| E04 | without history | 42 | 0.0002 | 0.0029 | 0.2775 | 0.1751 | 0.1148 |
| E04 | with history | 43 | 0.0002 | 0.0029 | 0.2770 | 0.1712 | 0.1136 |
| E05 | all | 1,469 | 0.0065 | 0.0578 | 0.3649 | 0.2597 | 0.1896 |
| E05 | without history | 42 | 0.0002 | 0.0029 | 0.2775 | 0.1751 | 0.1148 |
| E05 | with history | 1,466 | 0.0064 | 0.0576 | 0.4903 | 0.3811 | 0.2970 |

Candidate recall@N:

| Run | Segment | N = 50 | N = 100 | N = 200 | N = 500 |
|---|---|---|---|---|---|
| E00 | all | 0.0000 | 0.0009 | 0.0002 | 0.0017 |
| E00 | without history | 0.0000 | 0.0000 | 0.0004 | 0.0008 |
| E00 | with history | 0.0000 | 0.0023 | 0.0000 | 0.0030 |
| E01 | all | 0.0523 | 0.0711 | 0.0902 | 0.1341 |
| E01 | without history | 0.0485 | 0.0676 | 0.0849 | 0.1225 |
| E01 | with history | 0.0579 | 0.0762 | 0.0979 | 0.1507 |
| E02 | all | 0.1776 | 0.2151 | 0.2544 | 0.3038 |
| E02 | without history | 0.0485 | 0.0676 | 0.0849 | 0.1225 |
| E02 | with history | 0.3630 | 0.4269 | 0.4977 | 0.5640 |
| E03 | all | 0.2902 | 0.3066 | 0.3189 | 0.3512 |
| E03 | without history | 0.0485 | 0.0676 | 0.0849 | 0.1225 |
| E03 | with history | 0.6371 | 0.6497 | 0.6549 | 0.6794 |
| E04 | all | 0.0635 | 0.0832 | 0.1177 | 0.1693 |
| E04 | without history | 0.0472 | 0.0673 | 0.1049 | 0.1577 |
| E04 | with history | 0.0870 | 0.1059 | 0.1361 | 0.1859 |
| E05 | all | 0.2941 | 0.3093 | 0.3357 | 0.3751 |
| E05 | without history | 0.0472 | 0.0673 | 0.1049 | 0.1577 |
| E05 | with history | 0.6485 | 0.6566 | 0.6670 | 0.6872 |

Reading:

- MAP@10 follows the order of Recall@10 and NDCG@10. One exception: E04 is lower than E01 on MAP@10 (0.0171 vs 0.0195), although its Recall@10 is higher. Recently popular items enter the top-10, but at low positions; this matches the E04 NDCG@10 that does not rise.
- Coverage of every baseline is very small against the train catalogue (highest E02, 0.96% or 2,037 items). E01 has only 10 items for all buyers, and E04 43 items. The "items bought in train" catalogue gives easier-to-read numbers, but does not count items that were only viewed. That is why E03 (1,466 items, many from buyer histories) is lower than E02 in that column.
- Long-tail share depends strongly on the head cutoff: E02 for buyers with history is 0.69 with a 20% head, but 0.17 with an 80% head. The order of the runs is roughly stable across the three cutoffs. E00 is close to 1 at every cutoff.
- Candidate recall@N: for the 623 buyers without history, every existing source is still low. The highest is E04/E05 with 0.1577 at N = 500, so a ranker on top of these sources cannot go past that number for this segment. For buyers with history, E05 is already 0.6485 at N = 50 and rises only to 0.6872 at N = 500.
- E00 candidate recall does not rise with N, because each N uses a new random sample. The numbers stay close to 0, as expected.

### E06 and E07 (co-visitation)

Written before the run (2026-12-17):

- **Known limit:** 623 test buyers without history have no events before their purchase session, so co-visitation has no seed items for them. Their results equal the E04 fill, and this source cannot raise candidate recall for that segment.
- **Co-visitation table data:** the events of all visitors before the evaluation window. Validation uses clean train; test uses clean train + clean val. Sessions are split with `session_gap_minutes` (30). The table is built once, not rolling.
- **Grid on validation (E06):** raw score or cosine × uniform event weights or intent weights (view 1, addtocart 3, transaction 5).
- **Fixed, not selected:** 5 seeds (latest items, weight 1/r), 100 neighbours per item, the last 30 items per session.
- **Selection rule:** the highest validation candidate recall@200 (`candidate_n`) over all buyers; ties broken by Recall@10. The chosen parameters are saved in `configs/covisit.yaml`. Test is run once.
- **E07:** two merge modes (echo first then co-visitation, or alternating) are computed side by side on validation and test. The merge mode is **not** chosen here; that is the project owner's decision.
- **Comparison with E05:** paired bootstrap per buyer (`evaluation/compare.py`) for Recall@10, NDCG@10 and candidate recall@200.

Results (2026-12-17). E06 grid on validation (`python scripts/run_covisit.py val`, 153 seconds):

| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 | Candidate recall@200 |
|---|---|---|---|---|---|---|
| E06 (raw, uniform) | all | 1,131 | 0.0766 | 0.0413 | 0.0286 | 0.1940 |
| E06 (raw, uniform) | with history | 425 | 0.1210 | 0.0678 | 0.0476 | 0.3150 |
| E06 (raw, intent) | all | 1,131 | 0.0743 | 0.0409 | 0.0289 | 0.1929 |
| E06 (raw, intent) | with history | 425 | 0.1148 | 0.0666 | 0.0484 | 0.3119 |
| E06 (cosine, uniform) | all | 1,131 | 0.0700 | 0.0366 | 0.0246 | 0.1895 |
| E06 (cosine, uniform) | with history | 425 | 0.1033 | 0.0552 | 0.0369 | 0.3029 |
| E06 (cosine, intent) | all | 1,131 | 0.0674 | 0.0358 | 0.0248 | 0.1893 |
| E06 (cosine, intent) | with history | 425 | 0.0964 | 0.0532 | 0.0375 | 0.3025 |

Chosen by the rule: raw score, uniform weights (`configs/covisit.yaml`: `cosine: 0`, `intent_weights: 0`). The differences between variants are small (candidate recall@200 all 0.1893 to 0.1940). Cosine normalisation and intent weights both lower the result slightly.

E05 to E07 on validation with the chosen parameters (co-visitation table from clean train, 105,032 items have neighbours):

| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 | Candidate recall@200 |
|---|---|---|---|---|---|---|
| E05 | all | 1,131 | 0.2704 | 0.2343 | 0.2177 | 0.3261 |
| E05 | new | 938 | 0.2283 | 0.1973 | 0.1838 | 0.2856 |
| E05 | returning | 193 | 0.4748 | 0.4141 | 0.3825 | 0.5226 |
| E05 | all without heavy (D3) | 1,090 | 0.2698 | 0.2343 | 0.2184 | 0.3247 |
| E05 | without history | 706 | 0.0499 | 0.0254 | 0.0172 | 0.1212 |
| E05 | with history | 425 | 0.6367 | 0.5815 | 0.5508 | 0.6663 |
| E06 | all | 1,131 | 0.0766 | 0.0413 | 0.0286 | 0.1940 |
| E06 | new | 938 | 0.0660 | 0.0351 | 0.0243 | 0.1700 |
| E06 | returning | 193 | 0.1282 | 0.0717 | 0.0494 | 0.3109 |
| E06 | all without heavy (D3) | 1,090 | 0.0759 | 0.0408 | 0.0284 | 0.1951 |
| E06 | without history | 706 | 0.0499 | 0.0254 | 0.0172 | 0.1212 |
| E06 | with history | 425 | 0.1210 | 0.0678 | 0.0476 | 0.3150 |
| E07-first | all | 1,131 | 0.2757 | 0.2370 | 0.2196 | 0.3413 |
| E07-first | new | 938 | 0.2347 | 0.2010 | 0.1865 | 0.2989 |
| E07-first | returning | 193 | 0.4748 | 0.4119 | 0.3807 | 0.5474 |
| E07-first | all without heavy (D3) | 1,090 | 0.2753 | 0.2370 | 0.2204 | 0.3397 |
| E07-first | without history | 706 | 0.0499 | 0.0254 | 0.0172 | 0.1212 |
| E07-first | with history | 425 | 0.6508 | 0.5884 | 0.5560 | 0.7069 |
| E07-interleave | all | 1,131 | 0.2706 | 0.2288 | 0.2092 | 0.3417 |
| E07-interleave | new | 938 | 0.2327 | 0.1948 | 0.1780 | 0.2989 |
| E07-interleave | returning | 193 | 0.4545 | 0.3943 | 0.3609 | 0.5499 |
| E07-interleave | all without heavy (D3) | 1,090 | 0.2699 | 0.2294 | 0.2108 | 0.3401 |
| E07-interleave | without history | 706 | 0.0499 | 0.0254 | 0.0172 | 0.1212 |
| E07-interleave | with history | 425 | 0.6372 | 0.5668 | 0.5282 | 0.7080 |

Paired difference against E05 (bootstrap, 95% interval):

| Run | Segment | Metric | Difference | 95% interval | Wins / losses |
|---|---|---|---|---|---|
| E06 | all | recall@10 | -0.1938 | [-0.2181, -0.1702] | 10 / 248 |
| E06 | all | ndcg@10 | -0.1930 | [-0.2154, -0.1705] | 16 / 282 |
| E06 | all | recall@200 | -0.1320 | [-0.1549, -0.1102] | 26 / 186 |
| E06 | with history | recall@10 | -0.5157 | [-0.5646, -0.4645] | 10 / 248 |
| E06 | with history | ndcg@10 | -0.5137 | [-0.5591, -0.4664] | 16 / 282 |
| E06 | with history | recall@200 | -0.3514 | [-0.4020, -0.2998] | 26 / 186 |
| E07-first | all | recall@10 | 0.0053 | [-0.0001, 0.0115] | 11 / 6 |
| E07-first | all | ndcg@10 | 0.0026 | [-0.0001, 0.0057] | 11 / 6 |
| E07-first | all | recall@200 | 0.0153 | [0.0075, 0.0235] | 30 / 7 |
| E07-first | with history | recall@10 | 0.0141 | [0.0000, 0.0298] | 11 / 6 |
| E07-first | with history | ndcg@10 | 0.0069 | [-0.0003, 0.0153] | 11 / 6 |
| E07-first | with history | recall@200 | 0.0406 | [0.0206, 0.0629] | 30 / 7 |
| E07-interleave | all | recall@10 | 0.0002 | [-0.0066, 0.0073] | 13 / 17 |
| E07-interleave | all | ndcg@10 | -0.0055 | [-0.0091, -0.0017] | 16 / 89 |
| E07-interleave | all | recall@200 | 0.0157 | [0.0079, 0.0239] | 33 / 8 |
| E07-interleave | with history | recall@10 | 0.0005 | [-0.0180, 0.0193] | 13 / 17 |
| E07-interleave | with history | ndcg@10 | -0.0147 | [-0.0243, -0.0044] | 16 / 89 |
| E07-interleave | with history | recall@200 | 0.0417 | [0.0218, 0.0639] | 33 / 8 |

Test, run once (`python scripts/run_covisit.py test`, 71 seconds; table from clean train + clean val, 110,976 items have neighbours):

| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 | Candidate recall@200 |
|---|---|---|---|---|---|---|
| E05 | all | 1,057 | 0.2709 | 0.2430 | 0.2258 | 0.3357 |
| E05 | new | 858 | 0.2377 | 0.2182 | 0.2050 | 0.2966 |
| E05 | returning | 199 | 0.4143 | 0.3497 | 0.3153 | 0.5039 |
| E05 | all without heavy (D3) | 1,022 | 0.2729 | 0.2451 | 0.2291 | 0.3373 |
| E05 | without history | 623 | 0.0300 | 0.0198 | 0.0138 | 0.1049 |
| E05 | with history | 434 | 0.6167 | 0.5633 | 0.5300 | 0.6670 |
| E06 | all | 1,057 | 0.0716 | 0.0441 | 0.0313 | 0.1926 |
| E06 | new | 858 | 0.0620 | 0.0385 | 0.0272 | 0.1669 |
| E06 | returning | 199 | 0.1132 | 0.0680 | 0.0491 | 0.3037 |
| E06 | all without heavy (D3) | 1,022 | 0.0728 | 0.0444 | 0.0319 | 0.1938 |
| E06 | without history | 623 | 0.0300 | 0.0198 | 0.0138 | 0.1049 |
| E06 | with history | 434 | 0.1313 | 0.0789 | 0.0564 | 0.3187 |
| E07-first | all | 1,057 | 0.2772 | 0.2457 | 0.2276 | 0.3540 |
| E07-first | new | 858 | 0.2444 | 0.2211 | 0.2070 | 0.3103 |
| E07-first | returning | 199 | 0.4186 | 0.3516 | 0.3165 | 0.5428 |
| E07-first | all without heavy (D3) | 1,022 | 0.2797 | 0.2480 | 0.2310 | 0.3559 |
| E07-first | without history | 623 | 0.0300 | 0.0198 | 0.0138 | 0.1049 |
| E07-first | with history | 434 | 0.6320 | 0.5699 | 0.5346 | 0.7117 |
| E07-interleave | all | 1,057 | 0.2722 | 0.2387 | 0.2191 | 0.3544 |
| E07-interleave | new | 858 | 0.2426 | 0.2168 | 0.2009 | 0.3103 |
| E07-interleave | returning | 199 | 0.4002 | 0.3331 | 0.2977 | 0.5445 |
| E07-interleave | all without heavy (D3) | 1,022 | 0.2753 | 0.2419 | 0.2236 | 0.3557 |
| E07-interleave | without history | 623 | 0.0300 | 0.0198 | 0.0138 | 0.1049 |
| E07-interleave | with history | 434 | 0.6199 | 0.5528 | 0.5139 | 0.7125 |

Paired difference against E05 (bootstrap, 95% interval):

| Run | Segment | Metric | Difference | 95% interval | Wins / losses |
|---|---|---|---|---|---|
| E06 | all | recall@10 | -0.1993 | [-0.2251, -0.1744] | 16 / 246 |
| E06 | all | ndcg@10 | -0.1989 | [-0.2230, -0.1754] | 31 / 276 |
| E06 | all | recall@200 | -0.1430 | [-0.1665, -0.1198] | 35 / 200 |
| E06 | with history | recall@10 | -0.4854 | [-0.5363, -0.4332] | 16 / 246 |
| E06 | with history | ndcg@10 | -0.4844 | [-0.5305, -0.4366] | 31 / 276 |
| E06 | with history | recall@200 | -0.3483 | [-0.4003, -0.2944] | 35 / 200 |
| E07-first | all | recall@10 | 0.0063 | [0.0002, 0.0132] | 14 / 9 |
| E07-first | all | ndcg@10 | 0.0027 | [0.0001, 0.0058] | 18 / 9 |
| E07-first | all | recall@200 | 0.0184 | [0.0098, 0.0278] | 34 / 13 |
| E07-first | with history | recall@10 | 0.0153 | [0.0001, 0.0316] | 14 / 9 |
| E07-first | with history | ndcg@10 | 0.0067 | [0.0000, 0.0137] | 18 / 9 |
| E07-first | with history | recall@200 | 0.0447 | [0.0244, 0.0674] | 34 / 13 |
| E07-interleave | all | recall@10 | 0.0013 | [-0.0067, 0.0097] | 17 / 22 |
| E07-interleave | all | ndcg@10 | -0.0043 | [-0.0082, -0.0002] | 26 / 82 |
| E07-interleave | all | recall@200 | 0.0187 | [0.0101, 0.0282] | 39 / 16 |
| E07-interleave | with history | recall@10 | 0.0032 | [-0.0175, 0.0245] | 17 / 22 |
| E07-interleave | with history | ndcg@10 | -0.0105 | [-0.0200, -0.0004] | 26 / 82 |
| E07-interleave | with history | recall@200 | 0.0455 | [0.0248, 0.0684] | 39 / 16 |

Reading:

- **E06 alone is far below E05** (test Recall@10 0.0716 vs 0.2709). Items viewed together by other visitors are much weaker than items the buyer has already viewed or added to cart.
- **E07-first is slightly better than E05, and its 95% interval is above zero on test** for Recall@10 (+0.0063), NDCG@10 (+0.0027) and candidate recall@200 (+0.0184). For buyers with history, candidate recall@200 rises from 0.6670 to 0.7117. Validation shows the same direction, but there the Recall@10 and NDCG@10 intervals still touch zero.
- **E07-interleave** raises candidate recall@200 by the same amount (+0.0187), but lowers NDCG@10 (−0.0043, interval below zero), because co-visitation items push the stronger echo items down. For the candidate list both are equal; for the top-10, "first" is better.
- **Buyers without history (623 on test) do not change** (candidate recall@200 0.1049), as the limit above says. Co-visitation cannot help this segment.
- The fixed parameters (5 seeds, 100 neighbours, 30 items per session) were not selected on validation.
- **Decision 2026-12-17 (project owner):**
  1. Merge mode: "first" (E05 echo first, then co-visitation, then the E04 fill). Only this mode rises on Recall@10, NDCG@10 and candidate recall@200 on test; interleave lowers NDCG@10.
  2. E07-first becomes the new reference (replacing E05) for the next runs. Note: on validation the Recall@10 and NDCG@10 gains are not significant yet (the interval touches zero); only on test is the interval above zero.
  3. The co-visitation table stays static (built once from events before the evaluation window). A version rolling per prediction time will be tried later.
  4. The four fixed parameters (5 seed items, 100 neighbours, 30 items per session, intent weights 1/3/5) are not tuned yet, because the differences between grid variants are small.
  5. **Open:** how to help the 623 buyers without history is discussed separately. One option, giving the model the first item of the purchase session as context, changes D1, so it is not done yet. **Decided 2026-12-18: option D** (accept as a cold-start limit; D1 stays; item context deferred). Validation measurement: the "Buyers without history" section below.
- A4 in `research.md` was changed to "partly supported": the candidate part is answered, the ablation of view features in the ranker is not done yet.

### E08 (LightGBM LambdaRank ranker)

Written before the run (2026-12-17). The design and decisions R1 to R5 are in `DESIGN.md`, ranker design section.

- **Candidates:** E07-first of length 200 (`candidate_n`), rebuilt by `features/build.py`. Its order is tested to equal `covisit_model(..., "first")`.
- **Features:** 28 columns in `features/build.py` (`FEATURES`). The AC7 leakage tests are in `tests/test_features.py` and `tests/test_category.py`. Two simplifications from the list in the design:
  - "head item" is not used as a separate feature, because it is a threshold on the static popularity order that already exists as `i_static_rank`;
  - category popularity = number of transactions in that category in 7 days, not unique buyers.
- **Label windows (R1-b):** consecutive 14-day windows going back from the start of validation. For each window, the co-visitation table and static popularity are built from clean train before the window. Clean train is cleaned with counts over the whole train window (D3), so the choice of dropped visitors also uses events after the label window. The effect is expected to be small, because only visitors without addtocart and transaction are dropped.
- **Model:** LightGBM 4.6.0 `lambdarank`, binary labels, one group per buyer. Initial hyperparameters in `configs/ranker.yaml` (learning rate 0.05, 31 leaves, at least 50 rows per leaf). Deterministic, so one seed.
- **Validation:** for selection only. Early stopping uses NDCG@10 on the val groups that have a positive (at most 1000 rounds, stop after 50 rounds without improvement). 2, 4 and 6 windows are computed side by side. The number of windows for test is **not** chosen here; that is the project owner's decision.
- **Test:** once, after the number of windows is decided. The ranker is retrained with the val window added as a label window, with the number of rounds = the best iteration on validation (`test_boost_round`).
- **Criterion (R4):** against E07-first on test, the paired bootstrap 95% interval for NDCG@10 and Recall@10 over all buyers is above zero, and Recall@10 for buyers with history does not drop (the interval is not entirely below zero).

Validation results (2026-12-17, `python scripts/run_ranker.py val`, 808 seconds). Test is **not** run yet.

Train label windows (groups with a positive = buyers with at least one bought item among the 200 candidates):

| Window | Period | Buyers | Groups with a positive | Training rows |
|---|---|---|---|---|
| 1 | 2015-08-07 to 2015-08-21 | 1,078 | 435 | 87,000 |
| 2 | 2015-07-24 to 2015-08-07 | 1,354 | 591 | 118,200 |
| 3 | 2015-07-10 to 2015-07-24 | 1,326 | 503 | 100,600 |
| 4 | 2015-06-26 to 2015-07-10 | 1,305 | 516 | 103,200 |
| 5 | 2015-06-12 to 2015-06-26 | 1,355 | 515 | 103,000 |
| 6 | 2015-05-29 to 2015-06-12 | 1,198 | 492 | 98,400 |

Early stopping stops very early: best iteration 33 (2 windows), 10 (4 windows) and 14 (6 windows). NDCG@10 on val groups with a positive: 0.6501, 0.6573 and 0.6584. E07-first rebuilt by `features/build.py` gives the same numbers as E07-first in `run_covisit.py` (val Recall@10 0.2757).

| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| E07-first | all | 1,131 | 0.2757 | 0.2370 | 0.2196 |
| E07-first | new | 938 | 0.2347 | 0.2010 | 0.1865 |
| E07-first | returning | 193 | 0.4748 | 0.4119 | 0.3807 |
| E07-first | all without heavy (D3) | 1,090 | 0.2753 | 0.2370 | 0.2204 |
| E07-first | without history | 706 | 0.0499 | 0.0254 | 0.0172 |
| E07-first | with history | 425 | 0.6508 | 0.5884 | 0.5560 |
| E08 (2 windows) | all | 1,131 | 0.2634 | 0.2340 | 0.2193 |
| E08 (2 windows) | new | 938 | 0.2188 | 0.1959 | 0.1846 |
| E08 (2 windows) | returning | 193 | 0.4802 | 0.4193 | 0.3879 |
| E08 (2 windows) | all without heavy (D3) | 1,090 | 0.2632 | 0.2341 | 0.2201 |
| E08 (2 windows) | without history | 706 | 0.0284 | 0.0187 | 0.0149 |
| E08 (2 windows) | with history | 425 | 0.6538 | 0.5916 | 0.5587 |
| E08 (4 windows) | all | 1,131 | 0.2708 | 0.2365 | 0.2202 |
| E08 (4 windows) | new | 938 | 0.2274 | 0.1997 | 0.1870 |
| E08 (4 windows) | returning | 193 | 0.4812 | 0.4153 | 0.3814 |
| E08 (4 windows) | all without heavy (D3) | 1,090 | 0.2710 | 0.2364 | 0.2209 |
| E08 (4 windows) | without history | 706 | 0.0407 | 0.0238 | 0.0179 |
| E08 (4 windows) | with history | 425 | 0.6529 | 0.5897 | 0.5562 |
| E08 (6 windows) | all | 1,131 | 0.2700 | 0.2360 | 0.2194 |
| E08 (6 windows) | new | 938 | 0.2294 | 0.1998 | 0.1863 |
| E08 (6 windows) | returning | 193 | 0.4672 | 0.4120 | 0.3801 |
| E08 (6 windows) | all without heavy (D3) | 1,090 | 0.2703 | 0.2359 | 0.2201 |
| E08 (6 windows) | without history | 706 | 0.0450 | 0.0238 | 0.0161 |
| E08 (6 windows) | with history | 425 | 0.6438 | 0.5885 | 0.5570 |

Paired difference against E07-first (bootstrap, 95% interval):

| Run | Segment | Metric | Difference | 95% interval | Wins / losses |
|---|---|---|---|---|---|
| E08 (2 windows) | all | recall@10 | -0.0123 | [-0.0204, -0.0046] | 7 / 20 |
| E08 (2 windows) | all | ndcg@10 | -0.0029 | [-0.0069, 0.0011] | 32 / 39 |
| E08 (2 windows) | without history | recall@10 | -0.0215 | [-0.0339, -0.0102] | 2 / 19 |
| E08 (2 windows) | without history | ndcg@10 | -0.0066 | [-0.0129, -0.0007] | 12 / 25 |
| E08 (2 windows) | with history | recall@10 | 0.0030 | [-0.0041, 0.0102] | 5 / 1 |
| E08 (2 windows) | with history | ndcg@10 | 0.0032 | [-0.0001, 0.0071] | 20 / 14 |
| E08 (4 windows) | all | recall@10 | -0.0049 | [-0.0134, 0.0037] | 14 / 18 |
| E08 (4 windows) | all | ndcg@10 | -0.0005 | [-0.0043, 0.0034] | 35 / 31 |
| E08 (4 windows) | without history | recall@10 | -0.0092 | [-0.0220, 0.0035] | 8 / 15 |
| E08 (4 windows) | without history | ndcg@10 | -0.0015 | [-0.0074, 0.0044] | 21 / 21 |
| E08 (4 windows) | with history | recall@10 | 0.0021 | [-0.0064, 0.0114] | 6 / 3 |
| E08 (4 windows) | with history | ndcg@10 | 0.0012 | [-0.0020, 0.0045] | 14 / 10 |
| E08 (6 windows) | all | recall@10 | -0.0057 | [-0.0127, 0.0009] | 12 / 15 |
| E08 (6 windows) | all | ndcg@10 | -0.0010 | [-0.0045, 0.0025] | 44 / 36 |
| E08 (6 windows) | without history | recall@10 | -0.0049 | [-0.0149, 0.0050] | 7 / 9 |
| E08 (6 windows) | without history | ndcg@10 | -0.0016 | [-0.0071, 0.0036] | 22 / 20 |
| E08 (6 windows) | with history | recall@10 | -0.0070 | [-0.0157, -0.0003] | 5 / 6 |
| E08 (6 windows) | with history | ndcg@10 | 0.0001 | [-0.0035, 0.0034] | 22 / 16 |

Feature importance (gain share, E08 4 windows; features with share 0 are not listed):

| Feature | Gain share |
|---|---|
| src_pos | 0.6742 |
| ui_echo_pos | 0.1452 |
| u_hours_since_last | 0.0932 |
| ui_hours_since_last | 0.0396 |
| i_static_rank | 0.0116 |
| i_views_7d | 0.0071 |
| i_age_hours | 0.0045 |
| i_viewers_7d | 0.0039 |
| i_carts_7d | 0.0037 |
| cv_max | 0.0031 |
| i_buyers_7d | 0.0028 |
| i_conv_7d | 0.0026 |
| c_user_events | 0.0023 |
| c_buys_7d | 0.0017 |
| c_same_as_latest | 0.0014 |
| u_views | 0.0014 |
| u_carts | 0.0008 |
| cv_score | 0.0006 |
| u_buys | 0.0003 |
| ui_views | 0.0001 |

Reading:

- **No E08 variant is better than E07-first on validation.**
  - All buyers: Recall@10 drops by 0.0049 to 0.0123, and NDCG@10 is practically the same.
  - 2 windows: the Recall@10 drop is real (interval below zero).
  - 4 and 6 windows: the interval includes zero.
- **The loss comes mainly from buyers without history.** The ranker reorders the rolling popularity fill, while for buyers without history almost no feature separates the candidates. With 2 windows, Recall@10 for this segment drops by 0.0215 (interval below zero).
- **Buyers with history rise slightly** with 2 and 4 windows (Recall@10 +0.0030 and +0.0021), but the interval includes zero. With 6 windows, Recall@10 for this segment drops (interval below zero).
- **The model uses almost only the E07-first position** (`src_pos`, 67% of gain), then the echo position and time gaps. Together with early stopping at 10 to 33 rounds, this shows that the extra signal from the other features is weak or unstable across windows.
- The number of windows for test is not chosen yet, and test is not run yet.

Second round on validation, written before the run (project owner's decision 2026-12-17: test is held back; try (a) and (b); (c) a ranker without `src_pos` is deferred; the number of windows is chosen on validation with the same rule):

- **Ranker only for buyers with history (a):** buyers without history (no events before pred_ts) keep the E07-first order. Because the ranker is used only for buyers with history, it is also trained only on groups with history, and early stopping uses the val groups with history that have a positive.
- **Grid (b) and number of windows:** learning rate {0.05; 0.02} × minimum rows per leaf {50; 200} × number of label windows {2; 4; 6} = 12 combinations. Other parameters are fixed (31 leaves, at most 1000 rounds, early stopping 50 rounds, seed 42).
- **Selection rule:** the highest validation NDCG@10 over all buyers, computed by the harness; ties broken by Recall@10. The chosen combination and its best iteration are written to `configs/ranker.yaml` (`n_windows`, `learning_rate`, `min_data_in_leaf`, `test_boost_round`).
- **Test** is run once with the chosen combination, after the project owner has checked the validation results. If E08 still loses to E07-first, the result is recorded as it is and E07-first stays the main model.
- **Note:** the 12 combinations are selected on the same validation data used for early stopping, so the val numbers of the chosen combination are optimistic.

Second-round results (2026-12-17, `python scripts/run_ranker.py val2`, 736 seconds). Test is **not** run yet.

Groups with history and a positive per window: 343, 458, 401, 419, 406 and 380 (windows 1 to 6).

| Windows | Learning rate | Min. rows per leaf | Best iteration | NDCG@10 all | Recall@10 all | Recall@10 with history |
|---|---|---|---|---|---|---|
| E07-first | | | | 0.2370 | 0.2757 | 0.6508 |
| 2 | 0.05 | 50 | 31 | 0.2376 | 0.2758 | 0.6512 |
| 2 | 0.05 | 200 | 68 | 0.2383 | 0.2767 | 0.6536 |
| 2 | 0.02 | 50 | 65 | 0.2378 | 0.2755 | 0.6504 |
| 2 | 0.02 | 200 | 121 | 0.2386 | 0.2773 | 0.6551 |
| 4 | 0.05 | 50 | 105 | 0.2404 | 0.2772 | 0.6547 |
| 4 | 0.05 | 200 | 113 | 0.2410 | 0.2774 | 0.6553 |
| 4 | 0.02 | 50 | 388 | 0.2415 | 0.2769 | 0.6541 |
| 4 | 0.02 | 200 | 215 | 0.2398 | 0.2767 | 0.6535 |
| 6 | 0.05 | 50 | 145 | 0.2413 | 0.2771 | 0.6546 |
| 6 | 0.05 | 200 | 129 | 0.2406 | 0.2762 | 0.6522 |
| 6 | 0.02 | 50 | 45 | 0.2385 | 0.2769 | 0.6540 |
| 6 | 0.02 | 200 | 142 | 0.2389 | 0.2768 | 0.6538 |

Chosen by the rule: 4 windows, learning rate 0.02, at least 50 rows per leaf, 388 rounds (written to `configs/ranker.yaml`). The chosen result (E08b) against E07-first:

| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| E07-first | all | 1,131 | 0.2757 | 0.2370 | 0.2196 |
| E07-first | new | 938 | 0.2347 | 0.2010 | 0.1865 |
| E07-first | returning | 193 | 0.4748 | 0.4119 | 0.3807 |
| E07-first | all without heavy (D3) | 1,090 | 0.2753 | 0.2370 | 0.2204 |
| E07-first | without history | 706 | 0.0499 | 0.0254 | 0.0172 |
| E07-first | with history | 425 | 0.6508 | 0.5884 | 0.5560 |
| E08b (4 windows, lr 0.02, min 50) | all | 1,131 | 0.2769 | 0.2415 | 0.2245 |
| E08b (4 windows, lr 0.02, min 50) | new | 938 | 0.2354 | 0.2041 | 0.1906 |
| E08b (4 windows, lr 0.02, min 50) | returning | 193 | 0.4787 | 0.4232 | 0.3893 |
| E08b (4 windows, lr 0.02, min 50) | all without heavy (D3) | 1,090 | 0.2753 | 0.2410 | 0.2255 |
| E08b (4 windows, lr 0.02, min 50) | without history | 706 | 0.0499 | 0.0254 | 0.0172 |
| E08b (4 windows, lr 0.02, min 50) | with history | 425 | 0.6541 | 0.6005 | 0.5689 |

Paired difference against E07-first (bootstrap, 95% interval):

| Run | Segment | Metric | Difference | 95% interval | Wins / losses |
|---|---|---|---|---|---|
| E08b (4 windows, lr 0.02, min 50) | all | recall@10 | 0.0013 | [-0.0027, 0.0049] | 11 / 4 |
| E08b (4 windows, lr 0.02, min 50) | all | ndcg@10 | 0.0045 | [0.0010, 0.0081] | 45 / 25 |
| E08b (4 windows, lr 0.02, min 50) | without history | recall@10 | 0.0000 | [0.0000, 0.0000] | 0 / 0 |
| E08b (4 windows, lr 0.02, min 50) | without history | ndcg@10 | 0.0000 | [0.0000, 0.0000] | 0 / 0 |
| E08b (4 windows, lr 0.02, min 50) | with history | recall@10 | 0.0033 | [-0.0065, 0.0137] | 11 / 4 |
| E08b (4 windows, lr 0.02, min 50) | with history | ndcg@10 | 0.0120 | [0.0027, 0.0216] | 45 / 25 |

Feature importance (gain share, top 10 features):

| Feature | Gain share |
|---|---|
| ui_echo_pos | 0.7259 |
| ui_hours_since_last | 0.0943 |
| src_pos | 0.0687 |
| u_hours_since_last | 0.0138 |
| i_static_rank | 0.0126 |
| c_user_events | 0.0099 |
| i_views_7d | 0.0078 |
| i_age_hours | 0.0070 |
| u_views | 0.0067 |
| i_carts_7d | 0.0065 |

Reading:

- **With the ranker only for buyers with history, all 12 combinations are equal to or better than E07-first** on NDCG@10 over all buyers (0.2376 to 0.2415, vs 0.2370). The loss on buyers without history is gone, because their order stays E07-first.
- **E08b:**
  - NDCG@10 rises by +0.0045 for all buyers (interval [0.0010; 0.0081]) and +0.0120 for buyers with history (interval [0.0027; 0.0216]). Both intervals are above zero.
  - Recall@10 rises slightly (+0.0013 for all buyers), but the interval includes zero.
  - So the ranker mainly moves bought items to higher positions inside the top-10, rather than bringing new items into the top-10.
- **This gain is small and optimistic.** The differences between combinations are small (NDCG@10 0.2376 to 0.2415), and the combination was chosen on the validation data also used for early stopping. Criterion R4 also asks for a real rise in Recall@10 over all buyers, and on validation that is not met.
- **The model now mainly uses the item's position in the buyer's echo list** (`ui_echo_pos`, 73% of gain) and the time since the last interaction with that item. The E07-first position (`src_pos`) falls to 7%.

Test, run once (2026-12-17, `python scripts/run_ranker.py test`, 605 seconds). The config was not changed before or after the run. The ranker is retrained on the val window + 4 train windows (only groups with history that have a positive), 388 rounds. The co-visitation table is built from clean train + clean val, the same as E07 on test.

| Run | Segment | Buyers | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| E07-first | all | 1,057 | 0.2772 | 0.2457 | 0.2276 |
| E07-first | new | 858 | 0.2444 | 0.2211 | 0.2070 |
| E07-first | returning | 199 | 0.4186 | 0.3516 | 0.3165 |
| E07-first | all without heavy (D3) | 1,022 | 0.2797 | 0.2480 | 0.2310 |
| E07-first | without history | 623 | 0.0300 | 0.0198 | 0.0138 |
| E07-first | with history | 434 | 0.6320 | 0.5699 | 0.5346 |
| E08 | all | 1,057 | 0.2815 | 0.2524 | 0.2352 |
| E08 | new | 858 | 0.2465 | 0.2238 | 0.2095 |
| E08 | returning | 199 | 0.4326 | 0.3754 | 0.3457 |
| E08 | all without heavy (D3) | 1,022 | 0.2843 | 0.2551 | 0.2389 |
| E08 | without history | 623 | 0.0300 | 0.0198 | 0.0138 |
| E08 | with history | 434 | 0.6425 | 0.5861 | 0.5529 |

Paired difference against E07-first (bootstrap, 95% interval):

| Run | Segment | Metric | Difference | 95% interval | Wins / losses |
|---|---|---|---|---|---|
| E08 | all | recall@10 | 0.0043 | [-0.0006, 0.0097] | 10 / 6 |
| E08 | all | ndcg@10 | 0.0067 | [0.0025, 0.0110] | 45 / 29 |
| E08 | without history | recall@10 | 0.0000 | [0.0000, 0.0000] | 0 / 0 |
| E08 | without history | ndcg@10 | 0.0000 | [0.0000, 0.0000] | 0 / 0 |
| E08 | with history | recall@10 | 0.0105 | [-0.0014, 0.0227] | 10 / 6 |
| E08 | with history | ndcg@10 | 0.0162 | [0.0065, 0.0270] | 45 / 29 |

Feature importance (gain share, top 10 features):

| Feature | Gain share |
|---|---|
| ui_echo_pos | 0.7476 |
| ui_hours_since_last | 0.0852 |
| src_pos | 0.0660 |
| i_static_rank | 0.0133 |
| u_hours_since_last | 0.0121 |
| c_user_events | 0.0102 |
| i_views_7d | 0.0064 |
| u_views | 0.0064 |
| i_age_hours | 0.0063 |
| i_carts_7d | 0.0057 |

Reading against criterion R4:

| R4 condition | Test result | Met |
|---|---|---|
| NDCG@10 all buyers: 95% interval above zero | +0.0067 [0.0025; 0.0110] | yes |
| Recall@10 all buyers: 95% interval above zero | +0.0043 [−0.0006; 0.0097] | **no** (interval includes zero) |
| Recall@10 buyers with history does not drop (interval not entirely below zero) | +0.0105 [−0.0014; 0.0227] | yes |

- **E08 does not pass R4 as written**, because the Recall@10 gain over all buyers is not real. The NDCG@10 gain is real, so condition AC4 in `PRD.md` (NDCG@10 above the best single source, interval not including zero) is met.
- The test result points the same way as validation, and is slightly larger: NDCG@10 +0.0067 on test vs +0.0045 on val; for buyers with history +0.0162 vs +0.0120. The ranker mainly moves bought items up inside the top-10.
- Buyers without history (623) are exactly the same as E07-first, as designed in the second round.
- **Decision 2026-12-17 (project owner):** not used as the main model (R4 fails on Recall@10); kept as an optional reranker for buyers with history. E07-first stays the main model. Reasons: R4 was set before test, so the bar is not switched to AC4 after seeing the result; and because Recall@10 does not rise for real, the ranker has only been shown to reorder the list, not to find better items. The limit is in the candidate stage, especially for buyers without history.

### E03-purchase

Same as E03, but `cutoff="purchase"`. Reference number from the same test: Recall@10 all 0.9391. Run results: test 0.9503, val 0.9417. Upper bound with this cutoff: test 0.9475 per buyer, 0.7526 per item. Not in the results table and not used to choose a model.

### Buyers without history (point 5, validation only, 2026-12-18)

A measurement, not a numbered experiment: no model is chosen or changed, and test is not used. `python scripts/run_nohistory_val.py` (112 seconds). Buyers without history = no events before the start of the purchase session (D1). On validation: 706 of 1,131 buyers (62.4%); on test 623 of 1,057 (58.9%, the earlier number).

| Prediction time | Model | Recall@10 | NDCG@10 | Candidate recall@200 |
|---|---|---|---|---|
| start of purchase session (D1) | E07-first | 0.0499 | 0.0254 | 0.1212 |
| start of purchase session (D1) | co-visitation without echo | 0.0499 | 0.0254 | 0.1212 |
| after 1 purchase-session event (option B comparison) | E07-first | 0.8159 | 0.8082 | 0.8462 |
| after 1 purchase-session event (option B comparison) | co-visitation without echo | 0.0520 | 0.0365 | 0.1540 |
| after 3 purchase-session events (option B comparison) | E07-first | 0.8958 | 0.8870 | 0.9273 |
| after 3 purchase-session events (option B comparison) | co-visitation without echo | 0.0600 | 0.0335 | 0.2035 |

| Purchase session before the first purchase (706 buyers) | Value |
|---|---|
| Has at least 1 event | 694 (98.3%) |
| Median number of events | 2 |
| First event item = bought item | 583 of 694 (84.0%) |
| Median minutes from first event to purchase | 7.8 |

Upper bound of one shared list for all buyers without history, using the labels (not a model): Recall@10 **0.0712**, recall@200 0.3332. Of the 860 unique items bought, only 74 were bought by more than one buyer, so the top-200 number depends on the tie order (it once measured 0.3450 with another order); the top-10 number does not.

Reading:

- **The first row equals E07-first on validation** in the E05 to E07 table (0.0499 / 0.0254 / 0.1212). Without history, echo and co-visitation are empty, so both models equal the 7-day rolling popularity.
- **A better non-personal list (option A) raises Recall@10 for this segment from 0.0499 to at most 0.0712**, and that is with the answers in hand. The room is small.
- **Context from the purchase session is almost always there,** but most of its value is trivial: in 84% of cases the first item viewed is the item bought, so E07-first with echo rises to 0.8159. The signal that is not repetition (co-visitation without echo) is only 0.0520 for Recall@10, with candidate recall@200 0.1540.
- Item-kNN or ALS do not help this segment while D1 stays, because both need buyer history.

Options discussed: A (a better popularity list, D1 stays), B (an "item context" comparison scenario: prediction time after the first event of the purchase session, the main numbers stay on D1), C (change D1 for all models), D (accept as a cold-start limit and document it).

**Decision 2026-12-18 (project owner): option D.** D1 does not change. Buyers without history are accepted as a cold-start limit, with the numbers above as a note. Option B is deferred as a possible next step: if it is done, report the version without echo as its main number, because the version with echo mostly repeats the item being viewed. Options A and C are not done.

### AC3 check: E07-first against E01 (test, 2026-12-18)

AC3 (`PRD.md`) asks the main model to beat global popularity on Recall@10 and NDCG@10, test window, all buyers. Margin decided 2026-12-18 by the project owner, after the test numbers were known: the 95% interval of the paired bootstrap per buyer (E07-first minus E01) must be above zero for both metrics, the same method as AC4. No model or setting changed; `python scripts/run_ac3.py` evaluates the two existing models again (E01 as in `run_baselines.py`, E07-first as in `run_covisit.py test`) and runs the bootstrap (5,000 samples, seed 42, `configs/eval.yaml`).

| Run | Segment | Buyers | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| E01 | all | 1,057 | 0.0284 | 0.0253 |
| E07-first | all | 1,057 | 0.2772 | 0.2457 |

| Run | Segment | Metric | Difference | 95% interval | Wins / losses |
|---|---|---|---|---|---|
| E07-first vs E01 | all | recall@10 | 0.2488 | [0.2235, 0.2758] | 298 / 15 |
| E07-first vs E01 | all | ndcg@10 | 0.2204 | [0.1970, 0.2455] | 303 / 26 |

Reading: both intervals are well above zero, so AC3 is met. The Recall@10 and NDCG@10 of both runs equal the earlier E01 and E07-first rows.

## Planned ablations (week 6)

Run after the first full ranker works. Each removes one part and measures the drop.

| Ablation | Removes | Shows |
|---|---|---|
| no-popularity | popularity candidates and features | contribution of popularity |
| no-category | category candidates and features | contribution of category signals |
| no-itemknn | item-kNN candidates and scores | contribution of item-to-item signals (A4) |
| no-mf | ALS and BPR candidates | contribution of matrix factorisation |
| no-view-features | features built from views and add-to-carts | value of non-purchase events (A4) |

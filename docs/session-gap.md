# Session gap for the prediction time

Checked 2026-12-17 on `data/raw/events.csv` (all visitors, all windows). The value used by the harness is in `configs/eval.yaml` (`session_gap_minutes: 30`). The harness rule is in `DESIGN.md`, Evaluation standard section.

## Distribution of gaps between consecutive events of one visitor

1,348,521 gaps (visitors with one event have no gap).

| Percentile | Gap |
|---|---|
| p50 | 2.3 minutes |
| p75 | 40.8 minutes |
| p90 | 4,392 minutes (about 3 days) |
| p95 | 19,838 minutes (about 14 days) |

| Gap range | Count | Per minute of range |
|---|---|---|
| 0 to 1 minute | 455,790 | |
| 1 to 5 minutes | 366,184 | |
| 5 to 10 minutes | 85,613 | 17,123 |
| 10 to 15 minutes | 36,267 | 7,253 |
| 15 to 20 minutes | 21,522 | 4,304 |
| 20 to 30 minutes | 25,964 | 2,596 |
| 30 to 45 minutes | 21,671 | 1,445 |
| 45 to 60 minutes | 13,290 | 886 |
| 1 to 2 hours | 27,840 | 464 |
| 2 to 6 hours | 35,943 | |
| 6 to 24 hours | 66,505 | |
| more than 1 day | 188,846 | |

Share of gaps above the threshold: 15 minutes 29.8%, 30 minutes 26.3%, 60 minutes 23.7%, 120 minutes 21.6%.

Reading: the distribution is bimodal. Gaps within one visit are in minutes, gaps between visits are in hours to days. The density of gaps falls steadily from 10 minutes to 2 hours without a clear valley, so the data does not point to one value. The range from 15 to 120 minutes holds only about 8% of gaps, and 30 minutes is a common choice, so that value is reasonable.

## Sensitivity of the test evaluation

Test model: "repeat own history" (items from the buyer's events before the prediction time, latest first). Train and val are cleaned as in D3, test is not. 1,057 buyers.

| Session gap | Recall@10 | NDCG@10 | Buyers without history before the session | Median from session start to purchase |
|---|---|---|---|---|
| 15 minutes | 0.3301 | 0.3094 | 540 (51.1%) | 6.2 minutes |
| **30 minutes** | **0.2416** | **0.2243** | **623 (58.9%)** | **7.8 minutes** |
| 60 minutes | 0.1955 | 0.1799 | 674 (63.8%) | 9.2 minutes |
| 120 minutes | 0.1670 | 0.1537 | 706 (66.8%) | 9.9 minutes |
| comparison: time of first purchase | 0.9391 | 0.9244 | 8 (0.8%) | |

This baseline is quite sensitive to the threshold, because buyers who come back within one to two hours to buy fall right around it. All models use the same threshold, so comparisons between models stay fair. What changes is the meaning of the task: the larger the threshold, the more context is hidden from the model. Only 1 test buyer has a purchase session that starts before the test window.

Note: 58.9% of test buyers have no events before their purchase session. This is smaller than the 81% of "new" buyers (no events in train + val), because some new buyers already visited in the test window before their purchase session.

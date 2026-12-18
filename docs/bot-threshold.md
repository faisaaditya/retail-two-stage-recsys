# Bot threshold: p99.9 of events per visitor

Computed 2026-12-17 in `notebooks/01_eda.ipynb` from `data/raw/events.csv`. Moved from `docs/data-check.md` so that `make check` does not overwrite it.

**Proposed threshold: visitors with more than 47 events (p99.9 of events per visitor) are flagged as bot candidates.**

| Measure | Value |
|---|---|
| p99.9 of events per visitor, all data | 47 |
| p99.9 of events per visitor, train window only | 47 |
| Visitors above the threshold | 1,352 of 1,407,580 |
| Share of events that are theirs | 8.0% |
| Of them, ever bought | 506 (37.4%; mean over all visitors 0.83%) |
| Their transaction rows, all data | 7,585 of 22,457 (33.8%) |
| Their test transaction rows | 558 of 1,897 (29.4%) |
| Test buyers above the threshold | 51 of 1,057 |
| Their event mix (view / addtocart / transaction) | 90.0% / 6.6% / 3.4% (the rest: 97.3% / 2.2% / 0.6%) |

Why p99.9:

- The distribution of events per visitor is very skewed (median 1, p99 13, max 7,757), so a threshold based on the mean or standard deviation means little. A high percentile touches only the tail.
- p99 (13 events) is too low: 12,712 visitors and 16.9% of events would be flagged, far more than a plausible number of bots.
- p99.9 flags about one visitor in a thousand. The value is the same (47) whether computed from train only or from all data, so this threshold can clean the training data without looking at the test data.

Notes to read before D3:

- The group above 47 events is **not only bots**. Crawler bots almost never `addtocart` or `transaction`, while this group buys far more often than average. The pattern is a mix of bots and heavy buyers (possibly resellers).
- Threshold sensitivity (see the notebook, section 3): at a threshold of > 100 there are still 408 visitors, 209 of whom bought, and 477 test transaction rows; at > 1,000 there are 30 visitors left, 26 of whom bought, 270 test transaction rows. Raising the threshold does not separate buyers from bots cleanly.
- The event count alone is probably not enough as a bot marker. Other features (events per minute, share of `view` without `addtocart`, unique items per session) can be tested in the cleaning step.

## Decision D3 (2026-12-17)

The numbers above feed decision D3 in `PRD.md`; the full rule is in `DESIGN.md`, Evaluation standard section.

- Evaluation: all buyers are evaluated. As an extra report, the metrics are also computed without visitors above 47 events.
- Train: only visitors above 47 events who never `addtocart` or `transaction` are dropped. The event count and that condition are computed from the train window only. Heavy visitors who added to cart or bought stay.
- Validation: cleaned with the same rule. The threshold of 47 comes from train; the event count and the `addtocart`/`transaction` condition are computed in the validation window.
- Test: not cleaned.
- The number 47 is stored in `configs/clean.yaml` (`max_events`) and used by `src/recsys/data/clean.py`. `threshold_from_train` in the same module recomputes p99.9 from train to check the number in the config.

## Effect of cleaning on the real data (2026-12-17)

Computed with `clean_split` on the split from `configs/split.yaml` (14 + 14 days). p99.9 of events per visitor in train = 47, the same as the config.

| Window | Visitors dropped | Events dropped | Transaction rows before → after |
|---|---|---|---|
| train | 452 | 45,037 (2.0%) | 18,482 → 18,482 |
| validation | 28 | 3,103 (1.3%) | 2,078 → 2,078 |
| test | 0 (not cleaned) | 0 | 1,897 → 1,897 |

No transaction rows are lost, as the rule intends: visitors who made a `transaction` in their window are not dropped.

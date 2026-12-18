# Research: data and problem

Last updated: 2026-12-17. Facts come from `docs/data-check.md` (run 2026-12-14 on the full RetailRocket data). Assumptions are things this project still has to test.

## Users and use case

- **Who:** visitors of one online store (RetailRocket, 2015). Most visit once and leave.
- **What they need:** a short list of products they are likely to buy, on the home page (no context) or next to a product they are viewing (item context).
- **Who reads the results:** a hiring manager or reviewer judging whether the system is built and evaluated like production work.

## Facts (measured)

| Fact | Value |
|---|---|
| Events | 2,756,101 |
| Visitors | 1,407,580 |
| Items with events | 235,061 |
| Distinct transactions | 17,672 |
| Time span | 139 days, 2015-05-03 to 2015-09-18 |
| Event mix | view 96.67%, addtocart 2.52%, transaction 0.81% |
| Visitors with a single event | 71% |
| Heaviest visitor | 7,757 events (bot candidate) |
| Event items with a known category | 78.81% |
| Split | train, then 14 days validation, then 14 days test |
| Test buyers seen in train + validation | 18.83% |
| Test bought items seen in train + validation | 95.45% |

Derived from the table: transaction rows are about 22.4k (0.81% of events), so a transaction holds about 1.3 items on average. Item properties other than category are hashed, so content features are limited to the category and the category tree.

**What the facts mean for the design**

- About 81% of test buyers have no history before the test window. User-based models (user-kNN, ALS user vectors) cannot help them. Popularity, category and item-to-item signals must carry most of the load.
- Bought items are almost always known items (95%), so item-side cold start is a small problem.
- Purchases are rare (0.81% of events), so the label is sparse. Results must be reported per segment (returning vs new buyers), or the new-buyer share will hide what the models do.

## Assumptions (to validate)

| ID | Assumption | How to test | Status |
|---|---|---|---|
| A1 | Visitors with extreme event counts are bots and hurt the models | Compare metrics with and without the heavy-visitor filter (week 2) | open |
| A2 | Recent popularity predicts test purchases better than popularity over the whole train window | Global popularity vs last-N-days popularity, same harness | open |
| A3 | Category popularity beats global popularity when the request has an item or category context | Category baseline vs global baseline on buyers with context | **supported** (2026-12-17, E02 vs E01, buyers with history: Recall@10 test 0.1928 vs 0.0351, val 0.1956 vs 0.0122; `experiments.md`) |
| A4 | Views and add-to-carts before a purchase are useful signals for that purchase | Item-kNN from co-views vs popularity; ablation of view-based features in the ranker | **partly supported** (2026-12-17; `experiments.md` E06/E07). Item-kNN co-view (E06) beats rolling popularity (E04) for buyers with history on test: Recall@10 0.1313 vs 0.0449, candidate recall@200 0.3187 vs 0.1361. Adding co-visitation to E05 (E07-first) raises Recall@10 by +0.0063, 95% interval [0.0002; 0.0132]. The ablation of view features in the ranker has not been run, so the status is not complete |
| A5 | A ranker on top of several candidate sources beats the best single source | Ranker vs best source on validation, then test, paired test per user | open |
| A6 | Patterns in 2015 data still say something about a store today | Cannot be tested here. Stated as a limitation in the README | limitation |

Update the status column when an experiment in `docs/experiments.md` settles one.

## Data quality and bias

- **Bots and crawlers:** a few visitors produce thousands of events (A1).
- **Popularity bias:** a few items dominate views; report coverage and long-tail share next to accuracy.
- **Missing categories:** about 21% of event items have no category, so category-based methods cannot cover them.
- **Hashed properties:** no prices, brands or titles; explanations can only use items and categories.
- **One store, one period:** results do not transfer to other shops without new data.
- **License:** fill in from the Kaggle dataset page (README, Data section).

## Baselines to beat

1. Random (sanity check: metrics near zero)
2. Global popularity from the train window
3. Category popularity
4. Item-kNN (cosine), then ALS and BPR

A model counts as better only when it beats these in the same evaluation harness (`DESIGN.md`, Evaluation standard).

## Related work to read

- Covington, Adams, Sargin (2016), Deep Neural Networks for YouTube Recommendations: the candidate generation + ranking split.
- Sarwar et al. (2001), Item-based collaborative filtering.
- Hu, Koren, Volinsky (2008), Collaborative filtering for implicit feedback datasets (ALS).
- Rendle et al. (2009), BPR: Bayesian personalized ranking from implicit feedback.
- Burges (2010), From RankNet to LambdaRank to LambdaMART; Ke et al. (2017), LightGBM.
- Hidasi et al. (2016), Session-based recommendations with recurrent neural networks (session context, relevant to A4).
- Ferrari Dacrema, Cremonesi, Jannach (2019), Are we really making much progress?: why tuned simple baselines matter.

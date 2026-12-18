# Design: system, data contracts and evaluation standard

Last updated: 2026-12-17. Status column: **done** exists in the repo, **planned** follows the roadmap in the README.

## Components

| Component | Module | Status |
|---|---|---|
| Data loader and schema checks | `src/recsys/data/load.py` | done |
| Temporal split | `src/recsys/data/split.py` | done |
| Cleaning (heavy visitors, rule D3) | `src/recsys/data/clean.py`, threshold in `configs/clean.yaml` | done (2026-12-17) |
| Metrics and evaluation harness | `src/recsys/evaluation/` (`metrics.py`, `harness.py`) | done (2026-12-17): Recall@K, NDCG@K, MAP@K, coverage, long-tail share, candidate recall@N, segments, prediction time at the start of the purchase session |
| Candidate sources | `src/recsys/candidates/` (popularity, category, itemknn, mf) | popularity, category, cart-echo: done (2026-12-17, `baselines.py`, run by `scripts/run_baselines.py`); rolling popularity: done (2026-12-17, `recent.py`, `scripts/run_recent_popularity.py`); co-visitation: done (2026-12-17, `covisit.py`, `scripts/run_covisit.py`; decided 2026-12-17: combined the "first" way, i.e. echo first, then co-visitation, then rolling popularity (E07-first, the new reference); static table from events before the evaluation window; a rolling version and parameter tuning remain deferred); itemknn, mf: planned, weeks 3 to 4 |
| Feature builder (shared by training and API) | `src/recsys/features/` | done for E08 (2026-12-17): `category.py` (category at a point in time, R2-a), `build.py` (E07-first candidates and 28 features); leakage tests in `tests/test_features.py` and `tests/test_category.py` |
| Ranker (LightGBM LambdaRank) | `src/recsys/ranker/` | in progress (2026-12-17): `lgbm.py`, `scripts/run_ranker.py`, `configs/ranker.yaml`; done as an optional reranker (2026-12-17): validation and test have been run (`experiments.md`, E08: NDCG@10 rises significantly, Recall@10 for all buyers does not, so R4 is not met). Decision 2026-12-17: not used as the main model; E07-first stays the main model, and the ranker is kept as an optional reranker for buyers with history; design and decisions R1 to R5 in the "Ranker design" section |
| API service (FastAPI) | `src/recsys/api/` | step 1 done (2026-12-17): `service.py` (artifacts loaded once at startup, E07-first, E08 optional), `app.py` (`/recommend`, `/health`), `tests/test_api.py`; format in the "API format" section. Docker Compose: done (2026-12-17, `Dockerfile`, `docker-compose.yml`, `setup.md`); load test: done (AC8 met, `latency.md`); MLflow: done (2026-12-17, optional; `--mlflow` in the experiment scripts, server in the `mlflow` docker-compose service, `setup.md`) |
| Demo UI (Streamlit) | `demo/` | static HTML demo done (2026-12-17; project owner's decision: HTML first, no new dependencies): `scripts/make_demo.py` -> `demo/index.html`, `src/recsys/report.py`, `tests/test_report.py`. Streamlit not built yet |

Architecture diagram: see `flow.md`.

## Data contracts

**Raw events** (`events.csv`, checked by `load.py`, wrong columns raise `DataError`)

| Column | Type | Rule |
|---|---|---|
| timestamp | int64 | milliseconds since epoch, not null |
| visitorid | int64 | not null |
| event | category | one of view, addtocart, transaction |
| itemid | int64 | not null |
| transactionid | Float64 (nullable) | required when event is transaction, else null |
| ts | datetime64 UTC | added by the loader from timestamp |

**Item category map:** `itemid -> categoryid`, latest `categoryid` value per item from the property files. Items without one are missing from the map (not filled).

**Candidate output** (every source returns the same shape)

| Column | Type | Rule |
|---|---|---|
| visitorid | int64 | |
| itemid | int64 | no duplicates per visitor within one source |
| source | str | popularity, category, itemknn, als, bpr |
| score | float32 | higher is better, only comparable within a source |
| rank | int32 | 1 = best, per visitor and source |

**Feature table:** one row per (visitorid, itemid) candidate, plus `label` (1 if bought in the label window) and `group` (visitorid, for LambdaRank). Every feature is computed only from events before the label cutoff. Feature list lives in the spec; it is fixed in code in week 5.

## API format

### What is built (step 1, 2026-12-17)

```
uvicorn recsys.api.app:app --port 8000      # RECSYS_RAW_DIR (default data/raw), RECSYS_MODEL (default data/models/e08_lgbm.txt)

GET /recommend?visitorid=<int >= 0>&k=<1..candidate_n, default 10>&rerank=<bool, default false>
200 {
  "visitorid": 2656,
  "model": "E07-first" | "E08",
  "reranked": false,
  "has_history": true,
  "pred_ts": 1442545187789,
  "items": [{"itemid": 82576, "rank": 1, "source": "echo" | "covisit" | "recent" | "static"}]
}
GET /health -> {"status": "ok", "reranker_loaded": true, "data_until": "<ISO UTC>", "items": <int>, "candidate_n": 200}
```

- **Model:** default E07-first (the main model). `rerank=true` uses E08 only for visitors with history (`configs/ranker.yaml` history_only); other visitors still get E07-first with `reranked: false`. Without the E08 model file, `rerank=true` is answered with `503`.
- **Startup:** events are split and cleaned as in evaluation (D3 for train and validation, test untouched), then combined. The co-visitation table is built from clean train + val and the static popularity from clean train, the same as the test evaluation (decided 2026-12-17), so the API lists equal the offline lists; checked in `tests/test_api.py` against `scripts/run_ranker.py`. On a laptop with the full data: about 26 s and about 1.1 GB RSS (one try, 2026-12-17, not an official measurement).
- **Latency** (options A and B, 2026-12-17, `latency.md`): the 7-day item statistics and the 7-day popularity list are cached per `pred_ts` (`FeatureContext.window_stats`, `recent_popularity`), and the category history is sorted once (`CategoryIndex`). Results are identical to the previous code.
- **Prediction time:** every request uses `pred_ts` = 1 ms after the last event in the data. History = the visitor's own events before `pred_ts`.
- **Unknown visitor** (AC9): not an error; the E07-first list without history (7-day popularity, then static popularity), `has_history: false`.
- **Errors:** `422` for invalid parameters (`visitorid` missing or negative, `k` outside 1..candidate_n), `503` for `rerank=true` without the E08 model.
- **This format is the one in use** (decided 2026-12-17): field names follow the data (`visitorid`/`itemid`, not `user_id`/`item_id`), and `source` per item.
- **Later** (from the initial plan below, not built yet): `item_id` (product page context), `score` and `reason`, `model_version`, `fallback`/`degraded`, `/similar`, `/metrics`.

### Initial plan (before step 1; the parts not built yet: later)

```
GET /recommend?user_id=<int>&k=<int, default 10>[&item_id=<int>]
200 {
  "user_id": 123,
  "items": [{"item_id": 456, "score": 0.83, "reason": "similar to an item you viewed"}],
  "model_version": "<run id>",
  "fallback": null | "popularity" | "category",
  "degraded": false
}

GET /similar?item_id=<int>&k=<int>
GET /health   -> {"status": "ok" | "loading" | "degraded", "model_age_days": 12}
GET /metrics  -> latency, error count, coverage
```

Errors: `422` for invalid parameters. An unknown `user_id` or `item_id` is not an error; it triggers a fallback (`flow.md`).

## Configuration

- One file per concern in `configs/`. Today `configs/split.yaml` holds `val_days` and `test_days`, `configs/clean.yaml` holds `max_events` (D3 cleaning threshold = 47), `configs/eval.yaml` holds `session_gap_minutes` (30), `long_tail_head_percent` (50) and `candidate_n` (200), `bootstrap_samples` (5000) and `bootstrap_seed` (42), `configs/popularity.yaml` holds `recent_days` (7, rolling popularity E04/E05), `configs/covisit.yaml` holds the co-visitation settings (E06/E07), and `configs/ranker.yaml` holds the ranker settings (E08), read as simple `key: value` lines without a YAML library (`recsys.config.read_simple_yaml`).
- Hyperparameters live in config files only, never as literals in code. A run logs its config to MLflow. **Decisions F1 to F7, 2026-12-17:** MLflow is installed as an option (`--mlflow` in `run_covisit.py` and `run_ranker.py`; `setup.md`, MLflow section). A run with `--mlflow` logs every config as parameters on the parent run, the metrics per segment on child runs (one per model), and the E08 booster as the artifact `model/e08_booster.txt` on the E08 child run. E00 to E06 stay only in `experiments.md`. The API still loads the model from a file; loading from MLflow is deferred (F6).
- A config value changes only with a measurement that justifies it, recorded in `experiments.md`.

## Evaluation standard

These rules apply to every number in the README and in `experiments.md`.

- **Split:** temporal, from `configs/split.yaml` (train, then 14 days validation, then 14 days test). Candidate sources fit on train; the ranker learns from labels in several 14-day windows at the end of train, and validation is used only to select (R1-b, decided 2026-12-17; "Ranker design" section); final numbers come from test. Final models may refit on train + validation before the test run; write down which.
- **Evaluated users:** visitors with at least one transaction in the window. Relevant items: the unique items they bought in that window.
- **Prediction time (decided 2026-12-17):** one prediction per buyer, at the **start of the session that contains their first purchase** in the evaluation window. A new session starts when the gap between a visitor's events is more than `session_gap_minutes` (30, `configs/eval.yaml`; data check in `session-gap.md`). Sessions are computed from all of the buyer's events, so a session can start before the evaluation window. The task: what will be bought in this visit. Relevant items are still all unique items the buyer bought in that window (D2), including those bought later. In test, 211 of 1,057 buyers bought at more than one timestamp.
- **Comparison:** numbers with the prediction time at the first purchase (`cutoff="purchase"`) are also reported, but are not used to select models.
- **Bots and evaluation (decision D3 in `PRD.md`, decided 2026-12-17):** all buyers are evaluated, including heavy visitors. An extra report computes the same metrics without visitors above 47 events (p99.9 of events per visitor, `bot-threshold.md`).
- **Cleaning train and validation (D3, details decided 2026-12-17):**
  - The threshold 47 is the p99.9 of events per visitor in the train window. Its value is taken from train only and is used for validation as well.
  - Train: visitors with more than 47 events in the train window who never did addtocart or transaction in the train window are removed. Heavy visitors who did addtocart or transaction stay.
  - Validation: cleaned with the same rule and the threshold 47 from train; the event count and the addtocart/transaction condition are computed in the validation window. Because buyers always have a transaction, validation buyer labels are not removed.
  - Test: not cleaned; all test buyers are evaluated (D3).
- **History available at prediction time:** every event of the user strictly before the prediction time (decision D1 in `PRD.md`, decided 2026-12-17; prediction time = start of the purchase session since 2026-12-17). Earlier visits within the evaluation window are visible; the purchase session itself is not. Must be the same for all models.
- **Signals from other visitors (decided 2026-12-17):** a model may use the events of all visitors that happened before the prediction time, including events of other visitors in the evaluation window (val or test) that happened before pred_ts. Condition: each request uses only events with timestamp < its own pred_ts, and a pytest test proves that adding events at or after pred_ts does not change the result (example: `candidates/recent.py`, `tests/test_recent.py`). Models that do not need recent data (e.g. E01) can simply be trained on train or train + val before evaluation. This event source is the same as the `history` passed to the harness.
- **Harness interface (`recsys.evaluation.harness.evaluate`):** a model is a function `recommend(requests, history, k)` that receives `requests` [visitorid, pred_ts] (pred_ts = start of the purchase session, or the first purchase for the comparison) and `history` holding only the buyer's own events with timestamp < pred_ts, and returns [visitorid, itemid, rank]. Labels are never sent to the model. Buyers without recommendations score 0 and are counted in the "no recommendation" column.
- **Item category (small known leakage, recorded 2026-12-17):** `load_category_map` uses the latest `categoryid` value per item from all item properties, not the value valid at prediction time. Categories rarely change, so the effect is expected to be small. Not fixed yet; fix it (category at a point in time) before category features are used by the ranker if the effect turns out to be measurable.
- **Recall@K (decision D2 in `PRD.md`, decided 2026-12-17):** per buyer, the number of unique items bought in the test window that appear in the top-K, divided by the number of unique items bought (not min(K, ...)); then averaged over buyers. Main metric K = 10.
- **NDCG@K:** binary relevance, log2 discount, divided by the ideal DCG for that user, averaged over users.
- **Also reported (definitions written 2026-12-17, `evaluation/metrics.py`):**
  - **MAP@10:** per buyer, AP@10 = the sum of precision@i at the positions i ≤ 10 that hold a relevant item, divided by min(10, number of unique items bought); then averaged over buyers. The min(K, ...) denominator is the standard AP@K definition; it differs from the Recall@K denominator (D2), which deliberately uses all items bought.
  - **Coverage@10:** unique catalogue items that appear in at least one top-10 list, divided by the catalogue size. Catalogue (decided 2026-12-17): both are reported. The main number uses items with events in clean train (212,665 items); the comparison uses items bought in clean train (10,344 items). The column with the number of unique items is also reported because the main number is very small.
  - **Long-tail share@10 (APLT):** the per-buyer average of the share of items in their top-10 list that are not head items. Head items = the most popular items (unique buyers in clean train, the same as E01) that together cover X% of train purchases. X = 50% (decided 2026-12-17; `long_tail_head_percent` in `configs/eval.yaml`; 2,395 items). The 20% (422 items) and 80% (6,841 items) options are computed as comparisons in `experiments.md`.
  - **Candidate recall@N:** Recall@N per buyer with the D2 definition, for a list of length N from one candidate source; the upper bound a ranker on top of that source can reach. N = 200 (decided 2026-12-17; `candidate_n` in `configs/eval.yaml`; AC6 in `PRD.md`). The 50, 100 and 500 options are computed as comparisons in `experiments.md`. AC6 minimum (decided 2026-12-17, a regression bound after the E07-first measurement): ≥ 0.35 for all buyers and ≥ 0.70 for buyers with history, on test.
  - Computed with `scripts/run_extra_metrics.py`. Coverage and long-tail share are computed per segment from the `recommended` column in the harness per-buyer results.
- **Segments:** all buyers, returning buyers, new buyers; plus all buyers without visitors above 47 events (D3). Returning = has events in raw train + val (the same as `research.md`); new = has none. For the D3 report, the event count is computed in the evaluation window itself (decided 2026-12-17; in test: 35 of 1,057 buyers). Without history / with history (added 2026-12-17): buyers who do not / do have events in the history sent to the model, i.e. before the prediction time; with the session cutoff this means before the purchase session (test: 623 without, 434 with). Because it is computed from the history sent to the model, a visitor whose train events were removed by cleaning also counts as without history (test: 1 returning buyer). Popular vs long-tail items for the final model.
- **Seeds:** stochastic models run with seeds 42, 43, 44 (proposed); report mean and standard deviation.
- **Significance (decided 2026-12-17):** paired bootstrap per buyer with numpy, not the Wilcoxon test (scipy is not installed). Compute the metric difference per buyer (model − comparison, same buyers), resample buyers 5,000 times with seed 42 (`configs/eval.yaml`; `evaluation/compare.py`), and report the mean difference, the 95% interval, and the number of buyers who win / lose. Used for Recall@10 and NDCG@10 in the main comparisons, for all buyers and the relevant segments (example: E04 vs E01 in `experiments.md`).
- **Results table format:**

| Model | Seg | Recall@10 | NDCG@10 | MAP@10 | Coverage | Run |
|---|---|---|---|---|---|---|
| popularity | all | | | | | `<mlflow run id>` |

## Ranker design (proposed 2026-12-17; R1 to R5 decided 2026-12-17)

**Decisions 2026-12-17 (project owner):**

- **R1 = R1-b:** labels are taken from several 14-day windows at the end of train. Validation is used purely to select the model.
- **R2 = R2-a:** fix the category first, i.e. the category valid before pred_ts, with the AC7 leakage test.
- **R3 = R3-b:** straight to LightGBM LambdaRank, without a linear model stage. Adds `lightgbm` and `scipy`.
- **R4:** success criteria as below.
- **R5:** `candidate_n` stays 200.

The R1 to R5 options below are kept as a record of the reasoning. The hypothesis is recorded as E08 in `experiments.md`.

### Input candidates

One list per request: E07-first (echo E05, then co-visitation, then E04 filling) of length `candidate_n` (200, `configs/eval.yaml`). The ranker only reorders this list, so its upper bound is candidate recall@200. For each candidate its source (echo / co-visitation / filling) and its position in the E07-first list are stored as well.

Room for improvement (measured 2026-12-17, validation, E07-first):

- Of 1,131 val buyers, only 418 have at least one bought item in the top-200: 322 with history and 96 without history. Only this group gives the ranker a learning signal.
- Of those 418, 84 buyers have a correct item in the top-200 but none in the top-10. They are the main source of Recall@10 gains.
- Upper bound for Recall@10: candidate recall@200 = 0.3413 on val and 0.3540 on test, compared with Recall@10 for E07-first of 0.2757 and 0.2772.

### Training data, labels and model selection (R1)

The label of a request = the unique items the buyer bought in the label window (D2). Positive examples = candidates that are in the label; negatives = the other candidates in the same list (all 200, no sampling). Requests without a positive in the top-200 give no signal for the ranking loss. They are dropped from the training data but still evaluated.

Two options for the label window:

- **R1-a: labels from validation only.** This matches the old sentence in the Evaluation standard ("the ranker learns from validation labels"). Val candidates and features are built from clean train, as in E07. Model selection uses 5-fold cross-validation split by buyer within val. For test, the ranker is retrained on all of val, and the test candidates are built from train + val.
  - Pros: simple, the same as the initial plan.
  - Cons: small training data (418 groups with signal), and val is used both to train and to select, so the val numbers are optimistic.
- **R1-b: several label windows in train, then val purely for selection.** For example 4 windows of 14 days at the end of train. The last 14-day window of clean train alone already holds 1,078 buyers. For each window, candidates and features are built from events before that window, following rule D1. Val is not used for training, only to select features and hyperparameters. For test, the ranker is retrained with the val window added as a label window.
  - Pros: roughly 3 to 4 times more training data, and the val numbers are not biased.
  - Cons: a longer pipeline (co-visitation and popularity tables built per window), and longer run time. Patterns at the start of train (May 2015) may differ somewhat from August/September.

Proposal: R1-b, because 418 groups are too few to select a model with confidence, and val stays clean. If the per-window pipeline feels too heavy for week 5, R1-a can be used first, with a note that the val numbers are optimistic.

### Leakage prevention (AC7)

- Every feature for a request (visitor, pred_ts) uses only events with timestamp < pred_ts: the buyer's own history (D1) and the events of all visitors before pred_ts (rule 2026-12-17). Statistics that do not need to be up to date may be built once from events before the start of the label window, like the co-visitation table in E07.
- Labels (purchases in the window) never enter the features, including not through a "unique buyers per item" statistic computed up to the end of the window.
- One feature module (`src/recsys/features/`) is shared by training, evaluation and the API.
- A pytest test like `tests/test_recent.py`: adding events at or after pred_ts, including label transactions, must not change a single feature value.
- Test is touched once, after all choices are made on validation.

### Initial features

| Group | Features |
|---|---|
| Request / buyer | number of events in the history per type (view, addtocart, transaction); has history or not; hours since the last event; number of earlier sessions |
| Buyer × item | item ever viewed / added to cart / bought by the buyer; the buyer's view count on the item; hours since the last interaction with the item; the item's position in the echo list |
| Co-visitation | sum of scores from all seeds; maximum score; number of connecting seeds; rank of the best seed |
| Global item (before pred_ts) | 7-day unique buyers (E04); 7-day views; 7-day buyer / viewer ratio; static popularity (E01); item age since its first event; head item (`long_tail_head_percent`) |
| Category | item in the same category as the buyer's most recent item; the buyer's event count in the item's category; 7-day category popularity |
| Source | candidate source (echo / co-visitation / filling) and its position in the E07-first list |

The other item properties are hashed, so they are not used in the initial version. The `available` property can be added later with the same time rule as the category.

### Category leakage (R2)

`load_category_map` uses the latest `categoryid` per item, including values recorded after pred_ts. Measured 2026-12-17:

- 23,352 of 417,053 items (5.6%) changed category at some point. Of those, 13,260 items appear in the events and 737 were ever bought.
- 2,948 items that appear in the events only get their first `categoryid` record after the start of val.

For baseline E02 the effect is small. For the ranker it is different: category features are used for all 200 candidates, and decision trees can find patterns in the leaked values. Options:

- **R2-a: fix it first.** Take the category at a point in time (the last value with timestamp < pred_ts, via `merge_asof`). Items without a value before pred_ts are treated as having no category. Small effort: one new function and one test.
- **R2-b: use the latest value and measure the difference.** Compute the features twice on validation (latest vs point in time), and fix only if the results differ.
- **R2-c: initial ranker without category features.**

Proposal: R2-a. Because AC7 asks for a test that proves there is no leakage, category features with the latest value would not pass that test.

### Model choice (R3)

Packages in `~/venvs/ecomrec` (checked 2026-12-17 with `pip list`): numpy 2.5.5, pandas 3.1.2, matplotlib, pytest, and Jupyter support packages. **scikit-learn, LightGBM, XGBoost and scipy are not installed.**

| Option | New dependencies | Pros | Cons |
|---|---|---|---|
| **R3-a: linear model with numpy** (logistic regression per candidate, or pairwise linear RankNet, written by hand with gradient descent; standardised features) | none | No new packages; weights are easy to read; fast; suits small training data | Optimisation code written and tested by hand; does not capture feature interactions unless built manually (e.g. echo × position); usually loses to trees on tasks like this |
| **R3-b: LightGBM LambdaRank** (`lambdarank` objective, groups per request) | `lightgbm`, which pulls in `scipy` | Optimises NDCG directly; captures interactions and missing values; already in the plan (Components table); standard in two-stage systems | Two new packages, recorded in `setup.md`; more hyperparameters, prone to overfitting with 418 groups (R1-a); results can shift slightly between versions |
| R3-c: scikit-learn `HistGradientBoostingClassifier` (per candidate) | `scikit-learn`, which pulls in `scipy`, `joblib`, `threadpoolctl` | Trees without a dedicated ranking objective; general API | More packages than R3-b, while lacking a ranking objective. Not proposed |

Staged proposal to decide on:

1. R3-a first as the first ranker. Without dependencies, it already tests whether the features above beat the E07-first order.
2. R3-b afterwards if approved, with R3-a as the comparison.

If the portfolio goal is to show LambdaRank, going straight to R3-b also makes sense. The cost is two new packages.

### Second round on validation (decided 2026-12-17)

The first round (`experiments.md`, E08) did not beat E07-first on validation. Test was held back, and two changes were tried, with a selection rule written before the run:

- **Ranker only for buyers with history (a):** buyers without history (no events before pred_ts) keep the E07-first order. Because the ranker is only used for buyers with history, it is also trained only on groups with history, and early stopping uses the val groups with history that have a positive.
- **Grid (b) and number of windows:** learning rate {0.05; 0.02} × minimum rows per leaf {50; 200} × number of label windows {2; 4; 6} = 12 combinations. Other parameters fixed (31 leaves, at most 1000 rounds, early stopping 50 rounds, seed 42).
- **Selection rule:** highest NDCG@10 for all buyers on validation, computed by the harness; ties broken by Recall@10. The selected combination and its best iteration are written to `configs/ranker.yaml` (`n_windows`, `learning_rate`, `min_data_in_leaf`, `test_boost_round`).
- **Test** is run once with the selected combination, after the project owner has checked the validation results. If E08 still loses to E07-first, the result is recorded as it is and E07-first stays the main model.
- **Result and decision (2026-12-17):** on test, NDCG@10 rises significantly but Recall@10 for all buyers does not, so R4 is not met (`experiments.md`, E08). E07-first stays the main model; E08 is kept as an optional reranker for buyers with history.
- **Note:** the 12 combinations were selected on the same validation used for early stopping, so the val numbers of the selected combination are optimistic.

### Success criteria (R4)

- **Reference:** E07-first, same harness and same buyers.
- **Main:** NDCG@10 and Recall@10 on test, all buyers. Paired bootstrap per buyer (`evaluation/compare.py`, 5,000 times, seed 42), with the 95% interval of the ranker − E07-first difference above zero. This is the same as AC4.
- **Also reported:** MAP@10, per segment including without history and with history, coverage, and long-tail share. For the without-history segment, the ranker can only reorder the popularity filling.
- **Proposed extra condition:** Recall@10 for the with-history segment does not drop, i.e. the 95% interval is not entirely below zero.
- **Stochastic models** (R3-b with bagging or subsampling): seeds 42, 43, 44; report mean and standard deviation (Evaluation standard).
- Because the room for improvement is narrow (84 val buyers), the bootstrap interval is likely wide. A "no significant difference" result is still recorded as it is.

### Implementation steps (estimate)

1. If R2-a is chosen: category at a point in time (`data/load.py` or a new module) and a test. About half a day.
2. A candidate builder that returns rows [request, item, source, position, co-visitation score], not just ranks (small refactor of `covisit.py`). About half a day.
3. `src/recsys/features/`: the feature functions in the table above and leakage tests. About 1 to 2 days.
4. A training data builder for R1-a or R1-b (windows, labels, groups). About 1 day (R1-b longer).
5. `src/recsys/ranker/`: R3-a or R3-b, with hyperparameters in `configs/ranker.yaml`. About 1 day.
6. `scripts/run_ranker.py val|test`: select on val, test once, bootstrap vs E07-first, table per segment. Record E08 in `experiments.md`; dependency changes in `setup.md`.

### Decisions needed

| ID | Question | Proposal |
|---|---|---|
| R1 | Label window: val only (R1-a), or several windows in train with val purely for selection (R1-b)? | R1-b |
| R2 | Category: fix it per point in time first (R2-a), measure first (R2-b), or no category features (R2-c)? | R2-a |
| R3 | Model: numpy linear (R3-a), LightGBM LambdaRank (R3-b, adds `lightgbm` + `scipy`), or staged? | staged: R3-a then R3-b |
| R4 | The success criteria above, including the with-history segment condition? | as written |
| R5 | Keep N at 200 for the ranker, or try shorter (e.g. 100) to make the training data smaller? | keep 200 (`candidate_n`) |

## Model card (fill in for the main model E07-first, plus the optional E08 reranker)

- **Intended use:** ranking products for visitors of one online store; portfolio demonstration.
- **Training data:** RetailRocket 2015, after cleaning; cutoff dates per split.
- **Metrics:** results table above, by segment.
- **Limitations:** 2015 data from one store; hashed item properties; most buyers are new; bot filtering is heuristic.
- **Not for:** decisions about individual people; other stores without retraining.

## Code rules

- `src/` package with type hints; tests in `tests/` with pytest; `ruff` for lint.
- One source of truth for hyperparameters (configs) and for feature code (shared by training and API).
- Every change to the environment goes in `docs/setup.md`. Every experiment goes in `docs/experiments.md`.
- Small commits with conventional commit messages.

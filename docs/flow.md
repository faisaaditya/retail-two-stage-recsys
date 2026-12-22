# Flow: system and data

Last updated: 2026-12-22. How a request and the training data move through the system, and what happens when something goes wrong. Fallbacks here are requirements: each one gets a test.

## Offline flow (training)

```
data/raw/*.csv
  -> load + validate schema         (src/recsys/data/load.py)
  -> clean (heavy visitors)          (src/recsys/data/clean.py, week 2)
  -> temporal split                  (src/recsys/data/split.py)
  -> candidate sources on train      (popularity, category, item-kNN, ALS/BPR)
  -> features from events before cutoff
  -> LightGBM ranker, labels from validation window
  -> evaluate on test window         (one harness for every model)
  -> artifacts + MLflow run          (model files, config, metrics, train cutoff date)
```

## Request flow (serving), happy path

```
GET /recommend?user_id=..&k=10[&item_id=..]
  -> look up visitor history
  -> candidates from every source (merged top-N)
  -> features (same code as training)
  -> LightGBM scores -> top-k
  -> response with a short reason per item
  -> log request and result (Postgres)   [Planned, not implemented]
```

The last step is **Planned, not implemented**: the API does not log requests anywhere yet (no Postgres, no request log).

## Fallbacks

| Situation | What the system does | Expected share |
|---|---|---|
| New visitor, no context | Rolling popularity over the 7 days before the request (E04, chosen on validation; A2 in `research.md`). Accepted as a cold-start limit (decision 2026-12-18, option D; `experiments.md`, "Buyers without history") | most test buyers (about 81% of test buyers have no events in train + val; 58.9% (623 of 1,057) of test buyers have no events at all before their purchase session, including earlier visits in the test window (`session-gap.md`)) |
| New visitor with `item_id` | Item-kNN neighbours of that item, then popularity of its category, then global popularity | not built; the API has no `item_id` yet. Offline scenario deferred (option B, 2026-12-18): with D1 unchanged it would be a separate comparison, see `experiments.md`, "Buyers without history" |
| Returning visitor with only views | Normal path; the ranker uses view features | |
| `item_id` not in training data | Category popularity if the item's category is known, else global popularity | small (95% of bought items are known) |
| Item without category | Skip category sources for it | about 21% of event items |
| Fewer candidates than `k` | Fill the rest with global popularity, no duplicates | |
| Visitor looks like a bot (over the cleaning threshold) (**Planned, not implemented**: the API has no bot check at request time) | Serve global popularity, do not log as a normal request (there is no request log yet either). Today the API only reuses the D3 training cleaning: a heavy visitor dropped from train or validation has no history there, so they get the no-history list (7-day popularity, then static popularity) unless they have test-window events, which are not cleaned | |

## Loading and slow inference

- Model artifacts load once at startup. Until they are loaded, `/health` returns `loading` and `/recommend` serves global popularity.
- Each request has a time budget inside the 100 ms p95 target (budget per stage **to decide** after the first load test). If ranking exceeds its budget, return the merged candidate order without ranking and mark the response `degraded`.
- The demo UI shows a placeholder while waiting and stops waiting after a fixed time (**to decide**).

## Errors

| Error | Behaviour |
|---|---|
| Ranker or candidate artifact fails to load | Serve popularity, `/health` reports `degraded`, error logged |
| Postgres logging unavailable (**Planned, not implemented**: there is no Postgres logging yet) | Response still returned; log line written to stderr |
| Raw data fails schema validation | Training stops with a clear error; previous artifacts stay in place; nothing partial is written |
| Feature code mismatch between training and serving | Prevented by using one module for both; a test compares feature output on a fixed sample |

## Stale model

- Every artifact stores its training cutoff date. `/health` shows the model age.
- **Planned, not implemented:** a drift script that compares item popularity in the request log with the training data, and retrains when the difference passes a threshold. Neither the script nor the request log exists yet, and the retrain threshold is not set.
- With a static 2015 dataset, staleness is demonstrated, not experienced. Say so in the README.

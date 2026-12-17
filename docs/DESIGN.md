# Design: system, data contracts and evaluation standard

Last updated: 2026-12-17. Status column: **done** exists in the repo, **planned** follows the roadmap in the README.

## Components

| Component | Module | Status |
|---|---|---|
| Data loader and schema checks | `src/recsys/data/load.py` | done |
| Temporal split | `src/recsys/data/split.py` | done |
| Cleaning (heavy visitors, aturan D3) | `src/recsys/data/clean.py`, ambang di `configs/clean.yaml` | done (2026-12-17) |
| Metrics and evaluation harness | `src/recsys/evaluation/` | planned, week 2 |
| Candidate sources | `src/recsys/candidates/` (popularity, category, itemknn, mf) | planned, weeks 2 to 4 |
| Feature builder (shared by training and API) | `src/recsys/features/` | planned, week 5 |
| Ranker (LightGBM LambdaRank) | `src/recsys/ranker/` | planned, week 5 |
| API service (FastAPI) | `src/recsys/api/` | planned, week 7 |
| Demo UI (Streamlit) | `demo/` | planned, week 8 |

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

- One file per concern in `configs/`. Today `configs/split.yaml` holds `val_days` and `test_days`, and `configs/clean.yaml` holds `max_events` (ambang cleaning D3 = 47), read as simple `key: value` lines without a YAML library (`recsys.config.read_simple_yaml`).
- Hyperparameters live in config files only, never as literals in code. A run logs its config to MLflow.
- A config value changes only with a measurement that justifies it, recorded in `experiments.md`.

## Evaluation standard

These rules apply to every number in the README and in `experiments.md`.

- **Split:** temporal, from `configs/split.yaml` (train, then 14 days validation, then 14 days test). Candidate sources fit on train; the ranker learns from validation labels; final numbers come from test. Final models may refit on train + validation before the test run; write down which.
- **Evaluated users:** visitors with at least one transaction in the window. Relevant items: the unique items they bought in that window.
- **Bot dan evaluasi (keputusan D3 di `PRD.md`, diputuskan 2026-12-17):** semua pembeli ikut dievaluasi, termasuk visitor berat. Laporan tambahan menghitung metrik yang sama tanpa visitor di atas 47 event (p99,9 event per visitor, `bot-threshold.md`).
- **Cleaning train dan validation (D3, rinciannya diputuskan 2026-12-17):**
  - Ambang 47 adalah p99,9 event per visitor di jendela train. Nilainya diambil dari train saja dan dipakai juga untuk validation.
  - Train: dibuang visitor yang punya lebih dari 47 event di jendela train dan tidak pernah addtocart atau transaction di jendela train. Visitor berat yang pernah addtocart atau transaction tetap ada.
  - Validation: dibersihkan dengan aturan yang sama dan ambang 47 dari train; jumlah event dan syarat addtocart/transaction dihitung di jendela validation. Karena pembeli selalu punya transaction, label pembeli validation tidak ikut terbuang.
  - Test: tidak dibersihkan; semua pembeli test dievaluasi (D3).
- **History available at prediction time:** every event of the user strictly before the purchase timestamp, test-window session events included (decision D1 in `PRD.md`, decided 2026-12-17). Must be the same for all models.
- **Recall@K (keputusan D2 di `PRD.md`, diputuskan 2026-12-17):** per pembeli, jumlah item unik yang dibeli di jendela uji yang muncul di top-K, dibagi jumlah item unik yang dibeli (bukan min(K, ...)); lalu dirata-rata per pembeli. Metrik utama K = 10.
- **NDCG@K:** binary relevance, log2 discount, divided by the ideal DCG for that user, averaged over users.
- **Also reported:** MAP@10, coverage (unique items recommended / items in catalogue), long-tail share, candidate recall@N.
- **Segments:** all buyers, returning buyers, new buyers; plus all buyers tanpa visitor di atas 47 event (D3). Popular vs long-tail items for the final model.
- **Seeds:** stochastic models run with seeds 42, 43, 44 (proposed); report mean and standard deviation.
- **Significance:** paired Wilcoxon signed-rank test on per-user NDCG@10 for the main comparisons.
- **Results table format:**

| Model | Seg | Recall@10 | NDCG@10 | MAP@10 | Coverage | Run |
|---|---|---|---|---|---|---|
| popularity | all | | | | | `<mlflow run id>` |

## Model card (fill in after the final ranker)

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

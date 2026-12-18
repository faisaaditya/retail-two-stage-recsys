# Two-stage e-commerce recommender (RetailRocket)

[![ci](https://github.com/faisaaditya/retail-two-stage-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/faisaaditya/retail-two-stage-recsys/actions/workflows/ci.yml)

Recommends the products a visitor is most likely to **buy** in their next visit, from the views, add-to-carts and purchases of one online store. Every model goes through the same time-based evaluation harness, with leakage tests, experiments written down before they run, and paired bootstrap tests.

**Live demo:** https://faisaaditya.github.io/retail-two-stage-recsys/demo/. It is a static page with 12 test buyers, failures included, showing the events before each buyer's visit and the top-10 of E07-first and E08.

```bash
python3 -m venv ~/venvs/ecomrec && source ~/venvs/ecomrec/bin/activate
pip install -r requirements-dev.txt -e .
make test                                  # pytest on synthetic data, no download needed
```

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Run it](#run-it) · [Serve it](#serve-it) · [Layout](#layout) · [Limitations](#limitations-and-next-steps) · [Docs](#docs)

## Results

Test window: the last 14 days, 1,057 buyers. Each experiment is chosen on validation and run once on test. All numbers come from [docs/experiments.md](docs/experiments.md).

| Run | Model | Recall@10 | NDCG@10 | Recall@10 with history (434) | Recall@10 without history (623) | Candidate recall@200 |
|---|---|---|---|---|---|---|
| E00 | Random | 0.0009 | 0.0003 | 0.0000 | 0.0016 | 0.0002 |
| E01 | Global popularity | 0.0284 | 0.0253 | 0.0351 | 0.0238 | 0.0902 |
| E02 | Category popularity | 0.0932 | 0.0623 | 0.1928 | 0.0238 | 0.2544 |
| E03 | Echo (own add-to-carts, then views), filled with E01 | 0.2660 | 0.2426 | 0.6137 | 0.0238 | 0.3189 |
| E04 | 7-day rolling popularity | 0.0362 | 0.0256 | 0.0449 | 0.0300 | 0.1177 |
| E05 | Echo, filled with E04 | 0.2709 | 0.2430 | 0.6167 | 0.0300 | 0.3357 |
| E06 | Co-visitation alone | 0.0716 | 0.0441 | 0.1313 | 0.0300 | 0.1926 |
| **E07-first** | **Echo, then co-visitation, then E04 (main model)** | **0.2772** | **0.2457** | **0.6320** | **0.0300** | **0.3540** |
| E08 | LightGBM LambdaRank on E07-first candidates, buyers with history only | 0.2815 | 0.2524 | 0.6425 | 0.0300 | same as E07-first |

Paired bootstrap differences (95% CI):

| Comparison | Segment | Recall@10 | NDCG@10 | Candidate recall@200 |
|---|---|---|---|---|
| E07-first vs E05 | all buyers | +0.0063 [0.0002, 0.0132] | +0.0027 [0.0001, 0.0058] | +0.0184 [0.0098, 0.0278] |
| E08 vs E07-first | all buyers | +0.0043 [-0.0006, 0.0097] | +0.0067 [0.0025, 0.0110] | same candidates |
| E08 vs E07-first | with history | +0.0105 [-0.0014, 0.0227] | +0.0162 [0.0065, 0.0270] | same candidates |

What the numbers say:

- **The buyer's own recent add-to-carts and views are the strongest signal.** Echo alone (E03) lifts Recall@10 from 0.0284 to 0.2660.
- **Co-visitation is weak alone but helps as an addition.** Placed after the echo items (E07-first), it gives a small, significant gain on all three metrics.
- **The reranker improves order, not coverage.** E08 raises NDCG@10 significantly, but its Recall@10 gain is not significant. The success rule fixed before the test run required both, so E07-first stays the main model and E08 is an optional reranker.
- **Buyers without history are the open problem.** 623 of 1,057 test buyers (58.9%) have no event before their purchase session. Every model falls back to popularity for them: Recall@10 0.0300, candidate recall@200 0.1049.

Serving: `/recommend` with E07-first has p95 59–75 ms at 8 concurrent requests on a laptop, which meets the p95 < 100 ms target (AC8). Details are in [docs/latency.md](docs/latency.md).

## How it works

**Data.** RetailRocket ([Kaggle `retailrocket/ecommerce-dataset`](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)): 2,756,101 events from 1,407,580 visitors over 139 days (2015-05-03 to 2015-09-18). 96.67% are views, 2.52% add-to-carts and 0.81% purchases. Item properties other than the category are hashed. The data is not in this repository. Measured facts are in [docs/research.md](docs/research.md).

**Evaluation** (full rules: [docs/DESIGN.md](docs/DESIGN.md), Evaluation standard):

- **Time-based split:** train, then 14 days of validation, then 14 days of test.
- **One prediction per buyer,** at the start of the session that holds their first purchase in the window (30-minute gap between sessions). The model never sees the purchase session itself.
- **Recall@10** is hits divided by unique items bought, averaged per buyer. NDCG@10 uses binary relevance.
- **No leakage:** the model sees only the buyer's own events before the prediction time, plus other visitors' events from before that time. Item categories are looked up as of the prediction time. Pytest checks that adding later events does not change the output.
- **Bots:** in train and validation, visitors with more than 47 events and no add-to-cart or purchase are removed. All test buyers are scored, plus a report without heavy visitors.
- **Significance:** paired bootstrap per buyer, 5,000 resamples, seed 42.

**Models:**

1. **Candidates (E07-first), 200 per buyer:** the buyer's add-to-carts then views (most recent first), then items co-visited with the buyer's 5 latest items, then 7-day rolling popularity, then global popularity.
2. **Reranker (E08, optional):** LightGBM LambdaRank on 28 features: buyer counts and recency, buyer-item interactions, co-visitation scores, 7-day item counts, point-in-time category features, and candidate source and position. Labels come from four 14-day windows at the end of train. It reranks buyers with history only; the others keep the E07-first order.

All settings live in `configs/*.yaml`.

## Run it

Tested on WSL Ubuntu 24.04 with Python 3.12. Dependencies are pinned in `requirements.txt` (numpy, pandas, lightgbm, scipy, fastapi, uvicorn), `requirements-dev.txt` (pytest, httpx2) and the optional `requirements-mlflow.txt`.

Get the data: put the Kaggle zip (`archive.zip`) into `data/raw/`, then:

```bash
make data      # extracts the 4 CSVs, writes docs/data-files.md
make check     # data summary and time split, writes docs/data-check.md
```

To try the scripts without the real data:

```bash
python scripts/make_sample_data.py                # writes data/sample/
python scripts/check_data.py --raw-dir data/sample --out /tmp/sample-check.md
```

Experiments. Each script prints Markdown tables that are copied into `docs/experiments.md`:

```bash
python scripts/run_baselines.py                 # E00-E03, validation and test
python scripts/run_recent_popularity.py val     # E04/E05: choose N days on validation
python scripts/run_recent_popularity.py test    #          then test once
python scripts/run_extra_metrics.py             # MAP@10, coverage, long-tail share, candidate recall@N
python scripts/run_covisit.py val               # E06/E07: choose co-visitation settings
python scripts/run_covisit.py test              #          then test once (about 1.5 minutes)
python scripts/run_ranker.py val2               # E08: choose windows and hyperparameters
python scripts/run_ranker.py test               #      then test once (about 13 minutes)
python scripts/run_nohistory_val.py             # buyers without history: measurements on validation only
```

**Optional MLflow logging.** `run_covisit.py` and `run_ranker.py` accept `--mlflow`. Without it, MLflow is not imported, so tests, CI and the API image do not need it.

```bash
pip install -r requirements-mlflow.txt                   # mlflow-skinny client
mkdir -p mlruns
docker compose --profile mlflow up -d --build mlflow     # server and UI at http://localhost:5000, data in ./mlruns
python scripts/run_ranker.py test --mlflow
docker compose --profile mlflow down
```

Each parent run holds the config values as parameters and the printed tables as `output.md`; it has no metrics. Metrics are in one child run per model (E05, E07-first, E08, ...), per segment. The E08 child run also holds the booster as `model/e08_booster.txt`. Details: [docs/setup.md](docs/setup.md), MLflow.

**Demo page.** This rebuilds `demo/index.html` (about 70 KB, no JavaScript):

```bash
python scripts/make_demo.py      # about 10 minutes the first time (trains E08 into data/models/)
```

## Serve it

The API loads the data once at startup: about 20 s and about 1.4 GB of process memory on the full data. E08 is used only if `data/models/e08_lgbm.txt` exists; `make_demo.py` creates it.

```bash
uvicorn recsys.api.app:app --port 8000
curl "localhost:8000/recommend?visitorid=2656&k=5"               # E07-first (main model)
curl "localhost:8000/recommend?visitorid=2656&k=5&rerank=true"   # E08, buyers with history only
curl "localhost:8000/health"
```

An unknown visitor gets rolling popularity, not an error. The response format is in [docs/DESIGN.md](docs/DESIGN.md), API format.

With Docker Compose (data and model are mounted read-only, not baked into the image):

```bash
docker compose up -d --build     # image about 620 MB; healthy after about 20 s
curl "localhost:8000/recommend?visitorid=2656&k=5"
docker compose down
```

Latency:

```bash
python scripts/load_test.py --requests 300 --concurrency 1 4 8   # needs the API running
python scripts/profile_rerank.py --visitors 30                    # time per stage of one request, no HTTP
```

Measure memory as process RSS, not `docker stats`, which also counts the page cache of the CSV files ([docs/latency.md](docs/latency.md), "Cara mengukur memori").

## Layout

```
configs/                 split, cleaning, evaluation, popularity, co-visitation and ranker settings
scripts/                 data download and check, one run script per experiment, demo, load test, profiling
src/recsys/data/         load and validate CSVs, time-based split, cleaning, synthetic sample
src/recsys/evaluation/   harness (prediction time, segments), metrics, paired bootstrap
src/recsys/candidates/   baselines, rolling popularity, co-visitation
src/recsys/features/     E07-first candidates, ranker features, point-in-time categories
src/recsys/ranker/       LightGBM LambdaRank training and reranking
src/recsys/api/          FastAPI app (/recommend, /health) around E07-first and E08
src/recsys/report.py     demo page: buyer selection and HTML rendering
src/recsys/tracking.py   optional MLflow logging (--mlflow)
tests/                   pytest on synthetic data, including leakage tests
notebooks/01_eda.ipynb   events per day, events per visitor
demo/index.html          static demo page (from scripts/make_demo.py)
docs/                    research, PRD, design, experiment log, latency, setup notes
```

## Limitations and next steps

Limitations:

- The data is from one store in 2015.
- Item properties are hashed, so the category is the only content feature.
- Bot filtering is a heuristic.
- Most test buyers have no history, and no current model does well for them. This is accepted as a cold-start limit (decision 2026-12-18): on validation, even the best possible single list for them reaches only Recall@10 0.0712, against 0.0499 now (`scripts/run_nohistory_val.py`, [docs/experiments.md](docs/experiments.md)).
- MLflow covers only the E07 and E08 test runs. E00–E06 are logged in `docs/experiments.md` only, and the API loads the model from a file.

Next steps:

- Deferred: an item-context comparison for buyers without history, predicting after the first event of the purchase session. The main numbers would stay as they are.
- Item-kNN or ALS as extra candidate sources.
- Faster E08 under concurrent load. One E08 request takes about 40 ms, but a single process queues: p95 is 548–577 ms at 8 concurrent requests (options C and D in [docs/latency.md](docs/latency.md), deferred).

## Docs

- [docs/research.md](docs/research.md): measured facts about the data, assumptions to test, baselines to beat
- [docs/PRD.md](docs/PRD.md): problem, metrics, acceptance criteria, decisions
- [docs/flow.md](docs/flow.md): training and request flow, fallbacks, error handling
- [docs/DESIGN.md](docs/DESIGN.md): components, data contracts, API format, evaluation standard, ranker design
- [docs/experiments.md](docs/experiments.md): one change per experiment, with hypothesis, result and decision
- [docs/latency.md](docs/latency.md): `/recommend` latency, memory, and where the E08 time goes
- [docs/setup.md](docs/setup.md): environment changes, Docker Engine, Docker Compose, MLflow

## License

[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Attribution-NonCommercial-ShareAlike 4.0 International). Full text: [LICENSE](LICENSE).

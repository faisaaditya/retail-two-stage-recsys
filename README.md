# Two-stage e-commerce recommender (RetailRocket)

An online store wants to show each visitor a short list of the products they are most likely to buy on their next visit.

[![Demo page: each test buyer's events before the visit, the two models' top-10 lists, and the hit rate by group](docs/img/demo.jpg)](https://faisaaditya.github.io/retail-two-stage-recsys/demo/)

Live demo: https://faisaaditya.github.io/retail-two-stage-recsys/demo/

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Global popularity | 0.0284 | 0.0253 |
| Rule-based candidate list (main model) | 0.2772 | 0.2457 |
| LightGBM reranker | 0.2815 | 0.2524 |

With the main model, 31.0% of the 1,057 test buyers find at least one product they went on to buy in their top 10 (68.9% of buyers with earlier visits, 4.7% of buyers without).

Test window: the last 14 days of the data, 1,057 buyers, each model run once after it was chosen on validation. Contents: [How it works](#how-it-works) · [Data at a glance](#data-at-a-glance) · [What I found](#what-i-found) · [Why I built this](#why-i-built-this) · [Run it](#run-it) · [Serve it](#serve-it) · [Full results](#full-results) · [Layout](#layout) · [Limitations](#limitations-and-next-steps) · [Docs](#docs)

## How it works

```mermaid
flowchart LR
    E["Events<br/>views, add-to-carts, purchases"] --> C
    subgraph C["Candidates, 200 per visitor"]
        direction TB
        C1["1. Own history<br/>add-to-carts, then views"] --> C2["2. Co-visitation<br/>items other visitors viewed with them"] --> C3["3. Popularity<br/>last 7 days"]
    end
    C --> R["Optional LightGBM reranker<br/>visitors with history only"]
    C -- "main model" --> A["FastAPI /recommend"]
    R -- "rerank=true" --> A
```

The rule-based candidate list is the main model. It puts the visitor's own add-to-carts and views first, most recent first, then items that other visitors viewed in the same session as the visitor's 5 latest items, then the products with the most buyers in the 7 days before the request. Global popularity fills any remaining slots.

The LightGBM reranker (LambdaRank, 28 features) reorders the same 200 candidates. It is trained on four 14-day windows at the end of the training data and is used only for visitors with earlier events.

The data is the RetailRocket dataset ([Kaggle `retailrocket/ecommerce-dataset`](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)): 2,756,101 events from 1,407,580 visitors over 139 days (2015-05-03 to 2015-09-18). 96.67% of events are views, 2.52% add-to-carts and 0.81% purchases. Item properties other than the category are hashed. The data is not in this repository. The dataset is licensed CC BY-NC-SA 4.0 by its publisher ([Kaggle page](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)).

Evaluation rules (full version in [docs/DESIGN.md](docs/DESIGN.md), Evaluation standard):

- The data is split by time: training, then 14 days of validation, then 14 days of test. Settings are chosen on validation and each model is run once on test.
- Each buyer gets one prediction, at the start of the session that holds their first purchase in the window. A session ends after a 30-minute gap, so the model never sees the purchase session itself.
- Recall@10 is the number of bought items in the top 10 divided by the number of unique items bought, averaged over buyers. NDCG@10 uses binary relevance.
- The model sees only the buyer's own events before the prediction time, and other visitors' events from before that time. Item categories are looked up as of that time. Pytest checks that adding later events does not change the output.
- In training and validation, visitors with more than 47 events and no add-to-cart or purchase are removed as likely bots. All test buyers are scored.
- Differences between models are tested with a paired bootstrap per buyer (5,000 resamples, seed 42, 95% CI).

The full experiment log in [docs/experiments.md](docs/experiments.md) uses internal codes: runs E00 to E08 in the order of the [Full results](#full-results) table, with the main model as E07-first and the reranker as E08.

## Data at a glance

Four facts from the data shaped the design. The checks are in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) and [docs/data-check.md](docs/data-check.md).

- Most visitors barely show up. 71.15% of visitors have a single event, and the median is 1 event per visitor. So there is little history to learn from per person.
- Most test buyers are new. Only 18.83% of test buyers were seen in training or validation, and 623 of 1,057 (58.9%) have no event at all before their purchase session. That is why popularity over the last 7 days is the fallback, not an afterthought.
- A few visitors are extreme. Events per visitor go up to 7,757. Visitors above 47 events (the 99.9th percentile, the same in the training window alone) are 1,352 visitors with 8.0% of all events, but 37.4% of them bought something. So only those who never added to cart or bought are dropped as likely bots ([docs/bot-threshold.md](docs/bot-threshold.md)).
- Visits split cleanly from each other. The median gap between a visitor's events is 2.3 minutes, but many gaps last days, and gaps from 15 to 120 minutes are only about 8% of all gaps. A 30-minute gap marks a new session ([docs/session-gap.md](docs/session-gap.md)).

![Events per visitor on log scales: the number of visitors with exactly n events, and the share with at least n events, with lines at p99 = 13 and p99.9 = 47](docs/img/events-per-visitor.png)

## What I found

- The buyer's own recent add-to-carts and views are the strongest signal. On their own, filled with global popularity, they lift Recall@10 from 0.0284 to 0.2660.
- Co-visitation is weak alone (Recall@10 0.0716) but adds a small, significant gain when placed after the buyer's own items.
- The LightGBM reranker improves the order more than the coverage. Its NDCG@10 gain is significant (+0.0067, 95% CI [0.0025, 0.0110]) but its Recall@10 gain is not (+0.0043, CI [-0.0006, 0.0097]). The success rule written before the test run required both, so the rule-based list stays the main model and the reranker is optional.
- 623 of the 1,057 test buyers (58.9%) have no event before their purchase session. Every model falls back to popularity for them (Recall@10 0.0300). This is accepted as a cold-start limit: on validation, even the best possible single list for these buyers reaches Recall@10 0.0712, against 0.0499 now.

## Why I built this

I picked this because my thesis was on sequential recommendation, and I wanted to build something closer to what a real online store would ship. RetailRocket has months of real view, add-to-cart and purchase logs.

The result that surprised me most was how much the buyer's own recent history does: a simple rule-based list beat global popularity almost tenfold, and the LightGBM reranker on top only added a little.

What I got wrong first was predicting at the moment of purchase. That gave a Recall@10 of 0.95, which looked too good to be true. When I checked, the model was mostly echoing items the buyer had just viewed in that same session, so I moved the prediction point to the start of the session.

With two more weeks I'd work on buyers with no earlier visits. They are almost 60% of test buyers, and for them the model simply falls back to popularity. I'd probably use the first few clicks of their session. If this were a real store, I'd care less about offline recall, run an A/B test on clicks and sales, and update the event data and co-visitation table every day.

## Run it

[![ci](https://github.com/faisaaditya/retail-two-stage-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/faisaaditya/retail-two-stage-recsys/actions/workflows/ci.yml)

Tested on WSL Ubuntu 24.04 with Python 3.12. Dependencies are pinned in `requirements.txt` (numpy, pandas, lightgbm, scipy, fastapi, uvicorn), `requirements-dev.txt` (pytest, httpx2) and the optional `requirements-mlflow.txt`.

```bash
python3 -m venv ~/venvs/ecomrec && source ~/venvs/ecomrec/bin/activate
pip install -r requirements-dev.txt -e .
make test                                  # pytest on synthetic data, no download needed
```

Get the data by putting the Kaggle zip (`archive.zip`) into `data/raw/`, then:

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
python scripts/run_baselines.py                 # random, popularity, category popularity, own history
python scripts/run_recent_popularity.py val     # 7-day popularity: choose the window on validation
python scripts/run_recent_popularity.py test    #                   then test once
python scripts/run_extra_metrics.py             # MAP@10, coverage, long-tail share, candidate recall@N
python scripts/run_covisit.py val               # co-visitation and the main model: choose settings
python scripts/run_covisit.py test              #                                   then test once (about 1.5 minutes)
python scripts/run_ranker.py val2               # LightGBM reranker: choose windows and hyperparameters
python scripts/run_ranker.py test               #                    then test once (about 13 minutes)
python scripts/run_nohistory_val.py             # buyers without history: measurements on validation only
```

Logging to MLflow is optional. `run_covisit.py` and `run_ranker.py` accept `--mlflow`; without it MLflow is not imported, so tests, CI and the API image do not need it.

```bash
pip install -r requirements-mlflow.txt                   # mlflow-skinny client
mkdir -p mlruns
docker compose --profile mlflow up -d --build mlflow     # server and UI at http://localhost:5000, data in ./mlruns
python scripts/run_ranker.py test --mlflow
docker compose --profile mlflow down
```

Each parent run holds the config values as parameters and the printed tables as `output.md`, and has no metrics. The metrics are in one child run per model, per segment. The reranker's child run also holds the trained model as `model/e08_booster.txt`. Details are in [docs/setup.md](docs/setup.md), MLflow.

To rebuild the demo page `demo/index.html` (about 70 KB, no JavaScript):

```bash
python scripts/make_demo.py      # about 10 minutes the first time (trains the reranker into data/models/)
```

## Serve it

The API loads the data once at startup, which takes about 20 s and about 1.4 GB of process memory on the full data. The reranker is used only if `data/models/e08_lgbm.txt` exists; `make_demo.py` creates it.

```bash
uvicorn recsys.api.app:app --port 8000
curl "localhost:8000/recommend?visitorid=2656&k=5"               # main model
curl "localhost:8000/recommend?visitorid=2656&k=5&rerank=true"   # LightGBM reranker, visitors with history only
curl "localhost:8000/health"
```

An unknown visitor gets 7-day popularity, not an error. The response format is in [docs/DESIGN.md](docs/DESIGN.md), API format.

With Docker Compose, the data and the model are mounted read-only and are not baked into the image:

```bash
docker compose up -d --build     # image about 620 MB; healthy after about 20 s
curl "localhost:8000/recommend?visitorid=2656&k=5"
docker compose down
```

The latency target is p95 under 100 ms for `/recommend` with the main model, at 8 concurrent requests on a laptop. It is met: p95 59–75 ms. Details are in [docs/latency.md](docs/latency.md).

```bash
python scripts/load_test.py --requests 300 --concurrency 1 4 8   # needs the API running
python scripts/profile_rerank.py --visitors 30                    # time per stage of one request, no HTTP
```

Measure memory as process RSS, not `docker stats`, which also counts the page cache of the CSV files ([docs/latency.md](docs/latency.md), "Cara mengukur memori").

## Full results

Test window, 1,057 buyers: 434 with earlier events, 623 without. All numbers are copied from [docs/experiments.md](docs/experiments.md).

| Model | Recall@10 | NDCG@10 | Recall@10, with history | Recall@10, without history | Candidate recall@200 |
|---|---|---|---|---|---|
| Random | 0.0009 | 0.0003 | 0.0000 | 0.0016 | 0.0002 |
| Global popularity (unique buyers in training data) | 0.0284 | 0.0253 | 0.0351 | 0.0238 | 0.0902 |
| Category popularity (category of the latest item seen) | 0.0932 | 0.0623 | 0.1928 | 0.0238 | 0.2544 |
| Own history (add-to-carts, then views), filled with global popularity | 0.2660 | 0.2426 | 0.6137 | 0.0238 | 0.3189 |
| 7-day popularity | 0.0362 | 0.0256 | 0.0449 | 0.0300 | 0.1177 |
| Own history, filled with 7-day popularity | 0.2709 | 0.2430 | 0.6167 | 0.0300 | 0.3357 |
| Co-visitation alone | 0.0716 | 0.0441 | 0.1313 | 0.0300 | 0.1926 |
| Rule-based candidate list: own history, then co-visitation, then 7-day popularity (main model) | 0.2772 | 0.2457 | 0.6320 | 0.0300 | 0.3540 |
| LightGBM reranker on the main model's candidates, visitors with history only | 0.2815 | 0.2524 | 0.6425 | 0.0300 | same 200 candidates |

Paired bootstrap differences (95% CI):

| Comparison | Segment | Recall@10 | NDCG@10 | Candidate recall@200 |
|---|---|---|---|---|
| Main model vs own history filled with 7-day popularity | all buyers | +0.0063 [0.0002, 0.0132] | +0.0027 [0.0001, 0.0058] | +0.0184 [0.0098, 0.0278] |
| LightGBM reranker vs main model | all buyers | +0.0043 [-0.0006, 0.0097] | +0.0067 [0.0025, 0.0110] | same candidates |
| LightGBM reranker vs main model | with history | +0.0105 [-0.0014, 0.0227] | +0.0162 [0.0065, 0.0270] | same candidates |

## Layout

```
configs/                 split, cleaning, evaluation, popularity, co-visitation and reranker settings
scripts/                 data download and check, one run script per experiment, demo, load test, profiling
src/recsys/data/         load and validate CSVs, time-based split, cleaning, synthetic sample
src/recsys/evaluation/   harness (prediction time, segments), metrics, paired bootstrap
src/recsys/candidates/   baselines, rolling popularity, co-visitation
src/recsys/features/     main-model candidates, reranker features, point-in-time categories
src/recsys/ranker/       LightGBM LambdaRank training and reranking
src/recsys/api/          FastAPI app (/recommend, /health) around the main model and the reranker
src/recsys/report.py     demo page: buyer selection and HTML rendering
src/recsys/tracking.py   optional MLflow logging (--mlflow)
tests/                   pytest on synthetic data, including leakage tests
notebooks/01_eda.ipynb   events per day, events per visitor
demo/index.html          static demo page (from scripts/make_demo.py)
docs/                    research, PRD, design, experiment log, latency, setup notes, demo screenshot, EDA chart
```

## Limitations and next steps

Limitations:

- The data is from one store in 2015.
- Item properties are hashed, so the category is the only content feature.
- Bot filtering is a heuristic.
- Most test buyers have no earlier events, and no current model does well for them. This is accepted as a cold-start limit (measurements on validation: `scripts/run_nohistory_val.py`, [docs/experiments.md](docs/experiments.md)).
- MLflow covers only the test runs of the main model and the reranker. The earlier runs are logged in `docs/experiments.md` only, and the API loads the model from a file.

Next steps:

- Deferred: an item-context comparison for buyers without history, predicting after the first event of the purchase session. The main numbers would stay as they are.
- Item-kNN or ALS as extra candidate sources.
- Faster reranking under concurrent load. One reranked request takes about 40 ms, but a single process queues: p95 is 548–577 ms at 8 concurrent requests (deferred options in [docs/latency.md](docs/latency.md)).

## Docs

- [docs/research.md](docs/research.md): measured facts about the data, assumptions to test, baselines to beat
- [docs/PRD.md](docs/PRD.md): problem, metrics, acceptance criteria, decisions
- [docs/flow.md](docs/flow.md): training and request flow, fallbacks, error handling
- [docs/DESIGN.md](docs/DESIGN.md): components, data contracts, API format, evaluation standard, reranker design
- [docs/experiments.md](docs/experiments.md): one change per experiment, with hypothesis, result and decision
- [docs/latency.md](docs/latency.md): `/recommend` latency, memory, and where the reranker's time goes
- [docs/setup.md](docs/setup.md): environment changes, Docker Engine, Docker Compose, MLflow

## License

[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Attribution-NonCommercial-ShareAlike 4.0 International). Full text: [LICENSE](LICENSE).

The RetailRocket dataset is not part of this repository and is not covered by its LICENSE file; its publisher licenses it separately under CC BY-NC-SA 4.0 ([Kaggle `retailrocket/ecommerce-dataset`](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)), the same license as this repository.

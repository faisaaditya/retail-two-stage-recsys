# Two-stage e-commerce recommender (RetailRocket)

Recommends the products a visitor is most likely to **buy** in their next visit, from views, add-to-carts and purchases of one online store. Built and evaluated like production work: a strict time-based split, one evaluation harness for every model, leakage tests, pre-registered experiments and paired bootstrap tests.

> Status (2026-12-17): offline modelling done up to a LightGBM LambdaRank reranker, plus a static HTML demo of test buyers (`demo/index.html`), a FastAPI `/recommend` endpoint with Docker Compose, and a load test (AC8 met for E07-first). Full experiment log: [docs/experiments.md](docs/experiments.md).

## Results at a glance

Test window (last 14 days, 1,057 buyers, run once after selection on validation):

- **Main model: E07-first**, a candidate list with no learned ranker:
  1. the buyer's own add-to-carts and views;
  2. then items co-visited with them by other visitors;
  3. then 7-day rolling popularity.

  It scores **Recall@10 0.2772 and NDCG@10 0.2457**, against 0.0284 and 0.0253 for global popularity.
- **LightGBM LambdaRank reranker (E08)** on top of the 200 E07-first candidates:
  - NDCG@10 rises significantly to 0.2524 (+0.0067, 95% CI [0.0025, 0.0110]).
  - Recall@10 rises to 0.2815, but the gain is not significant (CI [-0.0006, 0.0097]).

  It therefore fails the success rule written before the test run, and is kept as an optional reranker for buyers with history.
- **The limit is the candidate stage.** 623 of 1,057 test buyers (58.9%) have no event before their purchase session. For them every model falls back to popularity: Recall@10 0.0300, and candidate recall@200 only 0.1049.

## Problem

An online store wants a short list of products a visitor is likely to buy.

- **Primary offline KPI:** Recall@10 and NDCG@10 on **purchases** in a held-out time window (not on views).
- **Secondary:** MAP@10, catalogue coverage, long-tail share, candidate recall@200, and results per segment.
- **System target (not built yet):** p95 latency under 100 ms for `/recommend` on a laptop.

## Data

RetailRocket e-commerce dataset (Kaggle `retailrocket/ecommerce-dataset`). Item properties other than the category are hashed, so content features are limited to the category. The data is not committed to this repository.

| Fact (from [docs/research.md](docs/research.md)) | Value |
|---|---|
| Files | `events.csv` (view / addtocart / transaction), `item_properties_part1.csv`, `item_properties_part2.csv`, `category_tree.csv` |
| Events | 2,756,101 |
| Visitors | 1,407,580 |
| Time span | 139 days, 2015-05-03 to 2015-09-18 |
| Event mix | view 96.67%, addtocart 2.52%, transaction 0.81% |

## Evaluation protocol

Full rules: [docs/DESIGN.md](docs/DESIGN.md), Evaluation standard.

- **Time-based split:** train, then 14 days validation, then 14 days test. Choices are made on validation; test is run once per experiment.
- **One prediction per buyer**, at the **start of the session that contains their first purchase** in the window (a session ends after a 30-minute gap). The task is "what will this visitor buy in this visit", without seeing the purchase session itself.
- **Relevant items:** all unique items the buyer bought in the window. Recall@10 = hits / bought items, averaged per buyer.
- **No leakage:**
  - The model sees only the buyer's own events before the prediction time.
  - Other visitors' events may be used only if they happened before that time. A pytest adds events at or after the prediction time and checks that the output does not change.
  - Item categories are looked up as of the prediction time.
- **Bots:** in train and validation, visitors with more than 47 events and no add-to-cart or purchase are removed. All test buyers are evaluated, with an extra report that leaves out heavy visitors.
- **Segments:** new vs returning buyers, and buyers **with vs without history** (any event before the prediction time).
- **Significance:** paired bootstrap per buyer (5,000 resamples, seed 42, 95% CI).

## Approach

1. **Candidates**, 200 per buyer (E07-first):
   - **echo:** the buyer's add-to-carts, then views, most recent first;
   - **co-visitation:** items viewed in the same session by other visitors, built from events before the evaluation window and seeded by the buyer's 5 latest items;
   - **7-day rolling popularity:** unique buyers in the 7 days before the prediction time;
   - global popularity as a last fallback.
2. **Reranker** (E08, optional): LightGBM LambdaRank on 28 features:
   - buyer history counts and recency;
   - buyer-item interactions;
   - co-visitation scores;
   - 7-day item counts;
   - point-in-time category features;
   - candidate source and position.

   Labels come from four 14-day windows at the end of train. Validation is used only for selection. The ranker is applied only to buyers with history; buyers without history keep the E07-first order.

## Results (test window)

Buyers: 1,057 in total, 434 with history, 623 without. Numbers are copied from [docs/experiments.md](docs/experiments.md).

| Run | Model | Recall@10 | NDCG@10 | MAP@10 | Recall@10, with history | Recall@10, without history | Candidate recall@200 |
|---|---|---|---|---|---|---|---|
| E00 | Random | 0.0009 | 0.0003 | 0.0001 | 0.0000 | 0.0016 | 0.0002 |
| E01 | Global popularity (unique buyers in train) | 0.0284 | 0.0253 | 0.0195 | 0.0351 | 0.0238 | 0.0902 |
| E02 | Category popularity (category of latest history item) | 0.0932 | 0.0623 | 0.0483 | 0.1928 | 0.0238 | 0.2544 |
| E03 | Echo (add-to-carts, then views), filled with E01 | 0.2660 | 0.2426 | 0.2270 | 0.6137 | 0.0238 | 0.3189 |
| E04 | 7-day rolling popularity | 0.0362 | 0.0256 | 0.0171 | 0.0449 | 0.0300 | 0.1177 |
| E05 | Echo, filled with E04 | 0.2709 | 0.2430 | 0.2258 | 0.6167 | 0.0300 | 0.3357 |
| E06 | Co-visitation alone | 0.0716 | 0.0441 | 0.0313 | 0.1313 | 0.0300 | 0.1926 |
| **E07-first** | **Echo, then co-visitation, then E04 (main model)** | **0.2772** | **0.2457** | **0.2276** | **0.6320** | **0.0300** | **0.3540** |
| E08 | LambdaRank on E07-first candidates, buyers with history only | 0.2815 | 0.2524 | 0.2352 | 0.6425 | 0.0300 | same 200 candidates as E07-first |

Paired bootstrap differences (95% CI):

| Comparison | Segment | Recall@10 | NDCG@10 | Candidate recall@200 |
|---|---|---|---|---|
| E07-first vs E05 | all buyers | +0.0063 [0.0002, 0.0132] | +0.0027 [0.0001, 0.0058] | +0.0184 [0.0098, 0.0278] |
| E08 vs E07-first | all buyers | +0.0043 [-0.0006, 0.0097] | +0.0067 [0.0025, 0.0110] | (same candidates) |
| E08 vs E07-first | with history | +0.0105 [-0.0014, 0.0227] | +0.0162 [0.0065, 0.0270] | (same candidates) |

## Findings

- **The buyer's own recent add-to-carts and views are by far the strongest signal.** E03 lifts Recall@10 from 0.0284 (E01) to 0.2660, and for buyers with history to 0.6137.
- **Co-visitation alone is weak (E06), but useful as an addition.** Placed after the echo items (E07-first), it gives a small but significant gain over E05 on Recall@10, NDCG@10 and candidate recall@200. Interleaving it with the echo items instead lowered NDCG@10.
- **The reranker improves order, not coverage.** E08 moves bought items higher inside the top-10 (NDCG@10 up significantly), but adds few new hits (Recall@10 gain not significant).
  - The success rule (R4) was fixed before the test run and required a significant Recall@10 gain, so E07-first stays the main model.
  - The first ranker version, which also reranked buyers without history, was worse than E07-first on validation. This led to the "history only" setup.
- **Buyers without history are the open problem.** No current source does well for them: their best candidate recall@200 is 0.1049, from rolling popularity.

## Run it

WSL Ubuntu 24.04, Python 3.12. Dependencies are pinned in `requirements*.txt`: numpy, pandas, lightgbm 4.6.0, scipy, fastapi and uvicorn, plus pytest and httpx2 for tests, and optionally mlflow-skinny (`requirements-mlflow.txt`).

```bash
python3 -m venv ~/venvs/ecomrec
source ~/venvs/ecomrec/bin/activate
pip install -r requirements-dev.txt -e .
python -m pytest -q                       # synthetic data, no download needed

# put the Kaggle zip (archive.zip) into data/raw/, then:
python scripts/download_data.py           # extracts the 4 CSVs and writes docs/data-files.md
python scripts/check_data.py              # writes docs/data-check.md
```

Experiments (each prints Markdown tables that are copied into `docs/experiments.md`):

```bash
python scripts/run_baselines.py                 # E00-E03 on validation and test
python scripts/run_recent_popularity.py val     # E04/E05: choose N days on validation
python scripts/run_recent_popularity.py test    #          then test once
python scripts/run_extra_metrics.py             # MAP@10, coverage, long-tail share, candidate recall@N
python scripts/run_covisit.py val               # E06/E07: choose co-visitation settings on validation
python scripts/run_covisit.py test              #          then test once
python scripts/run_ranker.py val2               # E08: choose windows and hyperparameters on validation
python scripts/run_ranker.py test               #      then test once (about 10 minutes)
```

Optional MLflow logging (`--mlflow` on `run_covisit.py` and `run_ranker.py`; without it nothing is imported, and tests and the API image do not need MLflow). Each run logs all config values as parameters, the printed tables as `output.md`, one child run per model with per-segment metrics, and in `run_ranker.py test` the E08 booster as an artifact. Details: `docs/setup.md`, MLflow.

```bash
pip install -r requirements-mlflow.txt                  # mlflow-skinny client only
mkdir -p mlruns
docker compose --profile mlflow up -d --build mlflow     # MLflow server, UI at http://localhost:5000, data in ./mlruns
python scripts/run_ranker.py test --mlflow
docker compose --profile mlflow down
```

Demo: a static HTML page (`demo/index.html`, about 70 KB, no JavaScript and no external files). It shows 12 test buyers, two per group, picked with a fixed seed and including failures. For each buyer you see the events before the visit, and the top-10 of E07-first and E08 with bought items marked:

```bash
python scripts/make_demo.py          # about 10 minutes the first time (trains E08); later runs reuse data/models/
xdg-open demo/index.html             # or open the file in any browser (from WSL: explorer.exe demo\index.html)
```

API (loads the data once at startup, about 20 s and about 1.4 GB process memory (RSS; `docker stats` also counts data-file page cache, see `docs/latency.md`) on the full data; E08 is used only if `data/models/e08_lgbm.txt` exists, made by `make_demo.py`):

```bash
uvicorn recsys.api.app:app --port 8000
curl "localhost:8000/recommend?visitorid=2656&k=5"               # E07-first (main model)
curl "localhost:8000/recommend?visitorid=2656&k=5&rerank=true"   # E08 reranker, buyers with history only
curl "localhost:8000/health"
```

An unknown visitor gets rolling popularity, not an error. Response format: `docs/DESIGN.md`, API format.

With Docker Compose (Docker Engine in WSL Ubuntu; data and model mounted read-only, not baked into the image):

```bash
docker compose up -d --build                   # image about 620 MB; healthy after about 20 s
curl "localhost:8000/recommend?visitorid=2656&k=5"
docker compose down
```

Latency (AC8 met for E07-first; results in `docs/latency.md`):

```bash
python scripts/load_test.py --requests 300 --concurrency 1 4 8   # needs the API running
python scripts/profile_rerank.py --visitors 30                    # per-stage time of one request, no HTTP
```

Dry run without the real data:

```bash
python scripts/make_sample_data.py
python scripts/check_data.py --raw-dir data/sample --out /tmp/sample-check.md
```

## Layout

```
configs/                  split, cleaning, evaluation, popularity, co-visitation and ranker settings
scripts/                  data download and check, one run script per experiment, make_demo.py, load_test.py, profile_rerank.py
demo/index.html           static demo page (generated by scripts/make_demo.py)
src/recsys/data/          load and validate CSVs, time-based split, cleaning, synthetic sample
src/recsys/evaluation/    harness (prediction time, segments), metrics, paired bootstrap
src/recsys/candidates/    baselines, rolling popularity, co-visitation
src/recsys/features/      E07-first candidates and ranker features, point-in-time categories
src/recsys/ranker/        LightGBM LambdaRank training and reranking
src/recsys/report.py      demo page: buyer selection and HTML rendering
src/recsys/tracking.py    optional MLflow logging for the experiment scripts (--mlflow)
src/recsys/api/           FastAPI app (/recommend, /health) and the serving wrapper around E07-first / E08
tests/                    pytest on synthetic data, including leakage tests
notebooks/01_eda.ipynb    events per day, events per visitor
docs/                     research, PRD, design, experiment log, setup notes
```

## Limitations and next steps

**Limitations:**
- 2015 data from one store.
- Hashed item properties, so content features are limited to the category.
- Bot filtering is a heuristic.
- Most test buyers have no history.
- Experiments are logged in Markdown (`docs/experiments.md`). MLflow logging is optional and covers only the E07 and E08 test runs; the API still loads the model from a file, not from MLflow.

**Next steps:**
- Better candidates for buyers without history.
- Item-kNN / ALS candidate sources.
- Faster E08 reranking under concurrent load (options C and D in `docs/latency.md`, deferred). The FastAPI endpoint, Docker Compose and the AC8 load test exist; after caching the 7-day item statistics and sorting the category history once, one E08 request takes about 40 ms (was about 0.2 s) and E07-first about 3 ms; under concurrency the single process still queues (`docs/latency.md`).
- An interactive demo or API front end. A static demo page already exists: `demo/index.html`.

## Project docs

- [docs/research.md](docs/research.md): measured facts about the data, assumptions to test, baselines to beat
- [docs/PRD.md](docs/PRD.md): problem, metrics, constraints, acceptance criteria, open decisions
- [docs/flow.md](docs/flow.md): training and request flow, fallbacks, error handling
- [docs/DESIGN.md](docs/DESIGN.md): components, data contracts, evaluation standard, ranker design
- [docs/experiments.md](docs/experiments.md): one change per experiment, with hypothesis, result and decision
- [docs/latency.md](docs/latency.md): exploratory `/recommend` latency and where the E08 time goes
- [docs/setup.md](docs/setup.md): environment changes

## License

Attribution-NonCommercial-ShareAlike 4.0 International

=======================================================================

Creative Commons Corporation ("Creative Commons") is not a law firm and
does not provide legal services or legal advice. Distribution of
Creative Commons public licenses does not create a lawyer-client or
other relationship. Creative Commons makes its licenses and related
information available on an "as-is" basis. Creative Commons gives no
warranties regarding its licenses, any material licensed under their
terms and conditions, or any related information. Creative Commons
disclaims all liability for damages resulting from their use to the
fullest extent possible.

Using Creative Commons Public Licenses

Creative Commons public licenses provide a standard set of terms and
conditions that creators and other rights holders may use to share
original works of authorship and other material subject to copyright
and certain other rights specified in the public license below. The
following considerations are for informational purposes only, are not
exhaustive, and do not form part of our licenses.

     Considerations for licensors: Our public licenses are
     intended for use by those authorized to give the public
     permission to use material in ways otherwise restricted by
     copyright and certain other rights. Our licenses are
     irrevocable. Licensors should read and understand the terms
     and conditions of the license they choose before applying it.
     Licensors should also secure all rights necessary before
     applying our licenses so that the public can reuse the
     material as expected. Licensors should clearly mark any
     material not subject to the license. This includes other CC-
     licensed material, or material used under an exception or
     limitation to copyright. More considerations for licensors:
    wiki.creativecommons.org/Considerations_for_licensors

     Considerations for the public: By using one of our public
     licenses, a licensor grants the public permission to use the
     licensed material under specified terms and conditions. If
     the licensor's permission is not necessary for any reason--for
     example, because of any applicable exception or limitation to
     copyright--then that use is not regulated by the license. Our
     licenses grant only permissions under copyright and certain
     other rights that a licensor has authority to grant. Use of
     the licensed material may still be restricted for other
     reasons, including because others have copyright or other
     rights in the material. A licensor may make special requests,
     such as asking that all changes be marked or described.
     Although not required by our licenses, you are encouraged to
     respect those requests where reasonable. More considerations
     for the public:
    wiki.creativecommons.org/Considerations_for_licensees

=======================================================================

Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
Public License

By exercising the Licensed Rights (defined below), You accept and agree
to be bound by the terms and conditions of this Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International Public License
("Public License"). To the extent this Public License may be
interpreted as a contract, You are granted the Licensed Rights in
consideration of Your acceptance of these terms and conditions, and the
Licensor grants You such rights in consideration of benefits the
Licensor receives from making the Licensed Material available under
these terms and conditions.


Section 1 -- Definitions.

  a. Adapted Material means material subject to Copyright and Similar
     Rights that is derived from or based upon the Licensed Material
     and in which the Licensed Material is translated, altered,
     arranged, transformed, or otherwise modified in a manner requiring
     permission under the Copyright and Similar Rights held by the
     Licensor. For purposes of this Public License, where the Licensed
     Material is a musical work, performance, or sound recording,
     Adapted Material is always produced where the Licensed Material is
     synched in timed relation with a moving image.

  b. Adapter's License means the license You apply to Your Copyright
     and Similar Rights in Your contributions to Adapted Material in
     accordance with the terms and conditions of this Public License.

  c. BY-NC-SA Compatible License means a license listed at
     creativecommons.org/compatiblelicenses, approved by Creative
     Commons as essentially the equivalent of this Public License.

  d. Copyright and Similar Rights means copyright and/or similar rights
     closely related to copyright including, without limitation,
     performance, broadcast, sound recording, and Sui Generis Database
     Rights, without regard to how the rights are labeled or
     categorized. For purposes of this Public License, the rights
     specified in Section 2(b)(1)-(2) are not Copyright and Similar
     Rights.

  e. Effective Technological Measures means those measures that, in the
     absence of proper authority, may not be circumvented under laws
     fulfilling obligations under Article 11 of the WIPO Copyright
     Treaty adopted on December 20, 1996, and/or similar international
     agreements.

  f. Exceptions and Limitations means fair use, fair dealing, and/or
     any other exception or limitation to Copyright and Similar Rights
     that applies to Your use of the Licensed Material.

  g. License Elements means the license attributes listed in the name
     of a Creative Commons Public License. The License Elements of this
     Public License are Attribution, NonCommercial, and ShareAlike.

  h. Licensed Material means the artistic or literary work, database,
     or other material to which the Licensor applied this Public
     License.

  i. Licensed Rights means the rights granted to You subject to the
     terms and conditions of this Public License, which are limited to
     all Copyright and Similar Rights that apply to Your use of the
     Licensed Material and that the Licensor has authority to license.

  j. Licensor means the individual(s) or entity(ies) granting rights
     under this Public License.

  k. NonCommercial means not primarily intended for or directed towards
     commercial advantage or monetary compensation. For purposes of
     this Public License, the exchange of the Licensed Material for
     other material subject to Copyright and Similar Rights by digital
     file-sharing or similar means is NonCommercial provided there is
     no payment of monetary compensation in connection with the
     exchange.

  l. Share means to provide material to the public by any means or
     process that requires permission under the Licensed Rights, such
     as reproduction, public display, public performance, distribution,
     dissemination, communication, or importation, and to make material
     available to the public including in ways that members of the
     public may access the material from a place and at a time
     individually chosen by them.

  m. Sui Generis Database Rights means rights other than copyright
     resulting from Directive 96/9/EC of the European Parliament and of
     the Council of 11 March 1996 on the legal protection of databases,
     as amended and/or succeeded, as well as other essentially
     equivalent rights anywhere in the world.

  n. You means the individual or entity exercising the Licensed Rights
     under this Public License. Your has a corresponding meaning.


Section 2 -- Scope.

  a. License grant.

       1. Subject to the terms and conditions of this Public License,
          the Licensor hereby grants You a worldwide, royalty-free,
          non-sublicensable, non-exclusive, irrevocable license to
          exercise the Licensed Rights in the Licensed Material to:

            a. reproduce and Share the Licensed Material, in whole or
               in part, for NonCommercial purposes only; and

            b. produce, reproduce, and Share Adapted Material for
               NonCommercial purposes only.

       2. Exceptions and Limitations. For the avoidance of doubt, where
          Exceptions and Limitations apply to Your use, this Public
          License does not apply, and You do not need to comply with
          its terms and conditions.

       3. Term. The term of this Public License is specified in Section
          6(a).

       4. Media and formats; technical modifications allowed. The
          Licensor authorizes You to exercise the Licensed Rights in
          all media and formats whether now known or hereafter created,
          and to make technical modifications necessary to do so. The
          Licensor waives and/or agrees not to assert any right or
          authority to forbid You from making technical modifications
          necessary to exercise the Licensed Rights, including
          technical modifications necessary to circumvent Effective
          Technological Measures. For purposes of this Public License,
          simply making modifications authorized by this Section 2(a)
          (4) never produces Adapted Material.

       5. Downstream recipients.

            a. Offer from the Licensor -- Licensed Material. Every
               recipient of the Licensed Material automatically
               receives an offer from the Licensor to exercise the
               Licensed Rights under the terms and conditions of this
               Public License.

            b. Additional offer from the Licensor -- Adapted Material.
               Every recipient of Adapted Material from You
               automatically receives an offer from the Licensor to
               exercise the Licensed Rights in the Adapted Material
               under the conditions of the Adapter's License You apply.

            c. No downstream restrictions. You may not offer or impose
               any additional or different terms or conditions on, or
               apply any Effective Technological Measures to, the
               Licensed Material if doing so restricts exercise of the
               Licensed Rights by any recipient of the Licensed
               Material.

       6. No endorsement. Nothing in this Public License constitutes or
          may be construed as permission to assert or imply that You
          are, or that Your use of the Licensed Material is, connected
          with, or sponsored, endorsed, or granted official status by,
          the Licensor or others designated to receive attribution as
          provided in Section 3(a)(1)(A)(i).

  b. Other rights.

       1. Moral rights, such as the right of integrity, are not
          licensed under this Public License, nor are publicity,
          privacy, and/or other similar personality rights; however, to
          the extent possible, the Licensor waives and/or agrees not to
          assert any such rights held by the Licensor to the limited
          extent necessary to allow You to exercise the Licensed
          Rights, but not otherwise.

       2. Patent and trademark rights are not licensed under this
          Public License.

       3. To the extent possible, the Licensor waives any right to
          collect royalties from You for the exercise of the Licensed
          Rights, whether directly or through a collecting society
          under any voluntary or waivable statutory or compulsory
          licensing scheme. In all other cases the Licensor expressly
          reserves any right to collect such royalties, including when
          the Licensed Material is used other than for NonCommercial
          purposes.


Section 3 -- License Conditions.

Your exercise of the Licensed Rights is expressly made subject to the
following conditions.

  a. Attribution.

       1. If You Share the Licensed Material (including in modified
          form), You must:

            a. retain the following if it is supplied by the Licensor
               with the Licensed Material:

                 i. identification of the creator(s) of the Licensed
                    Material and any others designated to receive
                    attribution, in any reasonable manner requested by
                    the Licensor (including by pseudonym if
                    designated);

                ii. a copyright notice;

               iii. a notice that refers to this Public License;

                iv. a notice that refers to the disclaimer of
                    warranties;

                 v. a URI or hyperlink to the Licensed Material to the
                    extent reasonably practicable;

            b. indicate if You modified the Licensed Material and
               retain an indication of any previous modifications; and

            c. indicate the Licensed Material is licensed under this
               Public License, and include the text of, or the URI or
               hyperlink to, this Public License.

       2. You may satisfy the conditions in Section 3(a)(1) in any
          reasonable manner based on the medium, means, and context in
          which You Share the Licensed Material. For example, it may be
          reasonable to satisfy the conditions by providing a URI or
          hyperlink to a resource that includes the required
          information.
       3. If requested by the Licensor, You must remove any of the
          information required by Section 3(a)(1)(A) to the extent
          reasonably practicable.

  b. ShareAlike.

     In addition to the conditions in Section 3(a), if You Share
     Adapted Material You produce, the following conditions also apply.

       1. The Adapter's License You apply must be a Creative Commons
          license with the same License Elements, this version or
          later, or a BY-NC-SA Compatible License.

       2. You must include the text of, or the URI or hyperlink to, the
          Adapter's License You apply. You may satisfy this condition
          in any reasonable manner based on the medium, means, and
          context in which You Share Adapted Material.

       3. You may not offer or impose any additional or different terms
          or conditions on, or apply any Effective Technological
          Measures to, Adapted Material that restrict exercise of the
          rights granted under the Adapter's License You apply.


Section 4 -- Sui Generis Database Rights.

Where the Licensed Rights include Sui Generis Database Rights that
apply to Your use of the Licensed Material:

  a. for the avoidance of doubt, Section 2(a)(1) grants You the right
     to extract, reuse, reproduce, and Share all or a substantial
     portion of the contents of the database for NonCommercial purposes
     only;

  b. if You include all or a substantial portion of the database
     contents in a database in which You have Sui Generis Database
     Rights, then the database in which You have Sui Generis Database
     Rights (but not its individual contents) is Adapted Material,
     including for purposes of Section 3(b); and

  c. You must comply with the conditions in Section 3(a) if You Share
     all or a substantial portion of the contents of the database.

For the avoidance of doubt, this Section 4 supplements and does not
replace Your obligations under this Public License where the Licensed
Rights include other Copyright and Similar Rights.


Section 5 -- Disclaimer of Warranties and Limitation of Liability.

  a. UNLESS OTHERWISE SEPARATELY UNDERTAKEN BY THE LICENSOR, TO THE
     EXTENT POSSIBLE, THE LICENSOR OFFERS THE LICENSED MATERIAL AS-IS
     AND AS-AVAILABLE, AND MAKES NO REPRESENTATIONS OR WARRANTIES OF
     ANY KIND CONCERNING THE LICENSED MATERIAL, WHETHER EXPRESS,
     IMPLIED, STATUTORY, OR OTHER. THIS INCLUDES, WITHOUT LIMITATION,
     WARRANTIES OF TITLE, MERCHANTABILITY, FITNESS FOR A PARTICULAR
     PURPOSE, NON-INFRINGEMENT, ABSENCE OF LATENT OR OTHER DEFECTS,
     ACCURACY, OR THE PRESENCE OR ABSENCE OF ERRORS, WHETHER OR NOT
     KNOWN OR DISCOVERABLE. WHERE DISCLAIMERS OF WARRANTIES ARE NOT
     ALLOWED IN FULL OR IN PART, THIS DISCLAIMER MAY NOT APPLY TO YOU.

  b. TO THE EXTENT POSSIBLE, IN NO EVENT WILL THE LICENSOR BE LIABLE
     TO YOU ON ANY LEGAL THEORY (INCLUDING, WITHOUT LIMITATION,
     NEGLIGENCE) OR OTHERWISE FOR ANY DIRECT, SPECIAL, INDIRECT,
     INCIDENTAL, CONSEQUENTIAL, PUNITIVE, EXEMPLARY, OR OTHER LOSSES,
     COSTS, EXPENSES, OR DAMAGES ARISING OUT OF THIS PUBLIC LICENSE OR
     USE OF THE LICENSED MATERIAL, EVEN IF THE LICENSOR HAS BEEN
     ADVISED OF THE POSSIBILITY OF SUCH LOSSES, COSTS, EXPENSES, OR
     DAMAGES. WHERE A LIMITATION OF LIABILITY IS NOT ALLOWED IN FULL OR
     IN PART, THIS LIMITATION MAY NOT APPLY TO YOU.

  c. The disclaimer of warranties and limitation of liability provided
     above shall be interpreted in a manner that, to the extent
     possible, most closely approximates an absolute disclaimer and
     waiver of all liability.


Section 6 -- Term and Termination.

  a. This Public License applies for the term of the Copyright and
     Similar Rights licensed here. However, if You fail to comply with
     this Public License, then Your rights under this Public License
     terminate automatically.

  b. Where Your right to use the Licensed Material has terminated under
     Section 6(a), it reinstates:

       1. automatically as of the date the violation is cured, provided
          it is cured within 30 days of Your discovery of the
          violation; or

       2. upon express reinstatement by the Licensor.

     For the avoidance of doubt, this Section 6(b) does not affect any
     right the Licensor may have to seek remedies for Your violations
     of this Public License.

  c. For the avoidance of doubt, the Licensor may also offer the
     Licensed Material under separate terms or conditions or stop
     distributing the Licensed Material at any time; however, doing so
     will not terminate this Public License.

  d. Sections 1, 5, 6, 7, and 8 survive termination of this Public
     License.


Section 7 -- Other Terms and Conditions.

  a. The Licensor shall not be bound by any additional or different
     terms or conditions communicated by You unless expressly agreed.

  b. Any arrangements, understandings, or agreements regarding the
     Licensed Material not stated herein are separate from and
     independent of the terms and conditions of this Public License.


Section 8 -- Interpretation.

  a. For the avoidance of doubt, this Public License does not, and
     shall not be interpreted to, reduce, limit, restrict, or impose
     conditions on any use of the Licensed Material that could lawfully
     be made without permission under this Public License.

  b. To the extent possible, if any provision of this Public License is
     deemed unenforceable, it shall be automatically reformed to the
     minimum extent necessary to make it enforceable. If the provision
     cannot be reformed, it shall be severed from this Public License
     without affecting the enforceability of the remaining terms and
     conditions.

  c. No term or condition of this Public License will be waived and no
     failure to comply consented to unless expressly agreed to by the
     Licensor.

  d. Nothing in this Public License constitutes or may be interpreted
     as a limitation upon, or waiver of, any privileges and immunities
     that apply to the Licensor or You, including from the legal
     processes of any jurisdiction or authority.

=======================================================================

Creative Commons is not a party to its public
licenses. Notwithstanding, Creative Commons may elect to apply one of
its public licenses to material it publishes and in those instances
will be considered the “Licensor.” The text of the Creative Commons
public licenses is dedicated to the public domain under the CC0 Public
Domain Dedication. Except for the limited purpose of indicating that
material is shared under a Creative Commons public license or as
otherwise permitted by the Creative Commons policies published at
creativecommons.org/policies, Creative Commons does not authorize the
use of the trademark "Creative Commons" or any other trademark or logo
of Creative Commons without its prior written consent including,
without limitation, in connection with any unauthorized modifications
to any of its public licenses or any other arrangements,
understandings, or agreements concerning use of licensed material. For
the avoidance of doubt, this paragraph does not form part of the
public licenses.

Creative Commons may be contacted at creativecommons.org.

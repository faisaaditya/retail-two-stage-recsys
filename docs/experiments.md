# Experiment log

One change per experiment. Every run uses the same harness and split (`DESIGN.md`, Evaluation standard). Write the hypothesis before running, and the decision right after.

## How to add a row

1. Pick the next ID (E00, E01, ...).
2. Write the hypothesis and the single change compared with the reference run.
3. Run, log to MLflow, copy the numbers and the run id here.
4. Decide: **keep** (becomes the new reference), **drop**, or **rerun** (with the reason).
5. If the result settles an assumption in `research.md`, update its status there.

## Runs

| ID | Date | Hypothesis | Change vs reference | Reference | Recall@10 all / new / returning | NDCG@10 all / new / returning | MLflow run | Decision |
|---|---|---|---|---|---|---|---|---|
| E00 | planned, week 2 | The harness is correct: random scores near zero | Random recommender | none | | | | |
| E01 | planned, week 2 | Global popularity from the train window is a fair first bar | Global popularity | E00 | | | | |
| E02 | planned, week 2 | Category popularity beats global popularity (A3) | Category popularity instead of global | E01 | | | | |
| E03 | planned, week 2 | Cart-echo lower bound: much of the purchase signal is the buyer's own cart and last views (D1). Any complex model must beat this, or it only repeats the cart | Most recent add-to-cart items, then most recent viewed items, before the purchase timestamp; fill the rest with E01 | E01 | | | | |

## Notes per run

Write a few lines per run only when something needs explaining (a surprise, a bug found, why a rerun).

### E00

### E01

### E02

### E03

Also report the share of test purchases whose item was in the buyer's cart or views before the purchase: that is the ceiling of cart-echoing.

## Planned ablations (week 6)

Run after the first full ranker works. Each removes one part and measures the drop.

| Ablation | Removes | Shows |
|---|---|---|
| no-popularity | popularity candidates and features | contribution of popularity |
| no-category | category candidates and features | contribution of category signals |
| no-itemknn | item-kNN candidates and scores | contribution of item-to-item signals (A4) |
| no-mf | ALS and BPR candidates | contribution of matrix factorisation |
| no-view-features | features built from views and add-to-carts | value of non-purchase events (A4) |

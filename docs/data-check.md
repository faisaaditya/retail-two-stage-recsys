# Data check: RetailRocket

Generated 2026-12-14 13:28 UTC from `/home/faisaaditya/AI-ENGINEERING/projects/retail-two-stage-recsys/data/raw`.

## Overview

| Measure | Value |
|---|---|
| Events | 2,756,101 |
| Unique visitors | 1,407,580 |
| Unique items | 235,061 |
| Transactions (unique ids) | 17,672 |
| Visitors with >= 1 purchase | 11,719 |

### Event types

| Event | Count | Share |
|---|---|---|
| view | 2,664,312 | 96.67% |
| addtocart | 69,332 | 2.52% |
| transaction | 22,457 | 0.81% |

Funnel: addtocart / view = 2.60%, transaction / addtocart = 32.39%.

## Time range

| Measure | Value |
|---|---|
| First event (UTC) | 2015-05-03 03:00 |
| Last event (UTC) | 2015-09-18 02:59 |
| Days covered | 139 |
| Events per day: min / median / max | 1,528 / 20,621 / 32,703 |

## Sparsity and activity

| Measure | Value | Note |
|---|---|---|
| Visitor-item pairs, all events | 2,145,179 | sparsity 100.00% |
| Visitor-item pairs, purchases | 21,270 | sparsity 99.98% |
| Events per visitor: median / p90 / p99 / max | 1 / 3 / 13 / 7,757 |  |
| Visitors with a single event | 1,001,560 | 71.15% |

Heaviest visitors (bot candidates for the cleaning step):

| visitorid | Events |
|---|---|
| 1150086 | 7,757 |
| 530559 | 4,328 |
| 152963 | 3,024 |
| 895999 | 2,474 |
| 163561 | 2,410 |

## Categories

| Measure | Value |
|---|---|
| Items with a categoryid | 417,053 |
| Event items that have a category | 78.81% |
| Categories in category_tree.csv | 1,669 |
| Root categories (no parent) | 25 |

## Time-based split

Validation = 14 days, test = last 14 days (edit `configs/split.yaml`).

| Window | From | To | Events | Visitors | Items | Purchases |
|---|---|---|---|---|---|---|
| train | 2015-05-03 | 2015-08-21 | 2,262,404 | 1,152,791 | 215,521 | 18,482 |
| val | 2015-08-21 | 2015-09-04 | 246,734 | 141,772 | 72,827 | 2,078 |
| test | 2015-09-04 | 2015-09-18 | 246,963 | 142,025 | 72,440 | 1,897 |

Cold-start check (purchases are the label):

| Measure | Share |
|---|---|
| Val buyers seen in train | 17.06% |
| Val bought items seen in train | 97.40% |
| Test buyers seen in train + val | 18.83% |
| Test bought items seen in train + val | 95.45% |

A low share of buyers seen before means many test buyers are new visitors, so popularity and category fallbacks will matter.

_Report took 8 s._

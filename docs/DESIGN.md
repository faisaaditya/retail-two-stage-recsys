# Design: system, data contracts and evaluation standard

Last updated: 2026-12-17. Status column: **done** exists in the repo, **planned** follows the roadmap in the README.

## Components

| Component | Module | Status |
|---|---|---|
| Data loader and schema checks | `src/recsys/data/load.py` | done |
| Temporal split | `src/recsys/data/split.py` | done |
| Cleaning (heavy visitors, aturan D3) | `src/recsys/data/clean.py`, ambang di `configs/clean.yaml` | done (2026-12-17) |
| Metrics and evaluation harness | `src/recsys/evaluation/` (`metrics.py`, `harness.py`) | done (2026-12-17): Recall@K, NDCG@K, MAP@K, coverage, long-tail share, candidate recall@N, segmen, waktu prediksi di awal sesi pembelian |
| Candidate sources | `src/recsys/candidates/` (popularity, category, itemknn, mf) | popularity, category, cart-echo: done (2026-12-17, `baselines.py`, dijalankan oleh `scripts/run_baselines.py`); popularitas bergulir: done (2026-12-17, `recent.py`, `scripts/run_recent_popularity.py`); co-visitation: done (2026-12-17, `covisit.py`, `scripts/run_covisit.py`; diputuskan 2026-12-17: digabung dengan cara "first", yaitu echo dulu lalu co-visitation lalu popularitas bergulir (E07-first, acuan baru); tabel statis dari event sebelum jendela evaluasi; versi bergulir dan tuning parameter tetap ditunda); itemknn, mf: planned, weeks 3 to 4 |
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

- One file per concern in `configs/`. Today `configs/split.yaml` holds `val_days` and `test_days`, `configs/clean.yaml` holds `max_events` (ambang cleaning D3 = 47), `configs/eval.yaml` holds `session_gap_minutes` (30), `long_tail_head_percent` (50) and `candidate_n` (200), `bootstrap_samples` (5000) and `bootstrap_seed` (42), `configs/popularity.yaml` holds `recent_days` (7, popularitas bergulir E04/E05), and `configs/covisit.yaml` holds the co-visitation settings (E06/E07), read as simple `key: value` lines without a YAML library (`recsys.config.read_simple_yaml`).
- Hyperparameters live in config files only, never as literals in code. A run logs its config to MLflow. **Keputusan 2026-12-17:** MLflow belum dipasang; dipasang saat eksperimen mulai banyak. Sementara itu config dan angka run dicatat di `experiments.md`.
- A config value changes only with a measurement that justifies it, recorded in `experiments.md`.

## Evaluation standard

These rules apply to every number in the README and in `experiments.md`.

- **Split:** temporal, from `configs/split.yaml` (train, then 14 days validation, then 14 days test). Candidate sources fit on train; the ranker learns from validation labels; final numbers come from test. Final models may refit on train + validation before the test run; write down which.
- **Evaluated users:** visitors with at least one transaction in the window. Relevant items: the unique items they bought in that window.
- **Waktu prediksi (diputuskan 2026-12-17):** satu prediksi per pembeli, pada **awal sesi yang berisi pembelian pertamanya** di jendela evaluasi. Sesi baru dimulai bila jeda antar event visitor lebih dari `session_gap_minutes` (30, `configs/eval.yaml`; cek data di `session-gap.md`). Sesi dihitung dari semua event pembeli, jadi bisa mulai sebelum jendela evaluasi. Tugasnya: apa yang akan dibeli di kunjungan ini. Item relevan tetap semua item unik yang ia beli di jendela itu (D2), termasuk yang dibeli belakangan. Di test, 211 dari 1.057 pembeli membeli di lebih dari satu timestamp.
- **Pembanding:** angka dengan waktu prediksi di pembelian pertama (`cutoff="purchase"`) ikut dilaporkan, tapi tidak dipakai untuk memilih model.
- **Bot dan evaluasi (keputusan D3 di `PRD.md`, diputuskan 2026-12-17):** semua pembeli ikut dievaluasi, termasuk visitor berat. Laporan tambahan menghitung metrik yang sama tanpa visitor di atas 47 event (p99,9 event per visitor, `bot-threshold.md`).
- **Cleaning train dan validation (D3, rinciannya diputuskan 2026-12-17):**
  - Ambang 47 adalah p99,9 event per visitor di jendela train. Nilainya diambil dari train saja dan dipakai juga untuk validation.
  - Train: dibuang visitor yang punya lebih dari 47 event di jendela train dan tidak pernah addtocart atau transaction di jendela train. Visitor berat yang pernah addtocart atau transaction tetap ada.
  - Validation: dibersihkan dengan aturan yang sama dan ambang 47 dari train; jumlah event dan syarat addtocart/transaction dihitung di jendela validation. Karena pembeli selalu punya transaction, label pembeli validation tidak ikut terbuang.
  - Test: tidak dibersihkan; semua pembeli test dievaluasi (D3).
- **History available at prediction time:** every event of the user strictly before the prediction time (decision D1 in `PRD.md`, decided 2026-12-17; prediction time = awal sesi pembelian sejak 2026-12-17). Kunjungan sebelumnya di jendela evaluasi ikut terlihat, sesi pembelian itu sendiri tidak. Must be the same for all models.
- **Sinyal dari visitor lain (diputuskan 2026-12-17):** model boleh memakai event semua visitor yang terjadi sebelum waktu prediksi, termasuk event visitor lain di jendela evaluasi (val atau test) yang sudah terjadi sebelum pred_ts. Syaratnya: setiap permintaan hanya memakai event dengan timestamp < pred_ts miliknya, dan sebuah tes pytest membuktikan bahwa menambah event pada atau sesudah pred_ts tidak mengubah hasil (contoh: `candidates/recent.py`, `tests/test_recent.py`). Model yang tidak butuh data terbaru (mis. E01) cukup dilatih dari train atau train + val sebelum evaluasi. Sumber event ini sama dengan `history` yang diberikan ke harness.
- **Antarmuka harness (`recsys.evaluation.harness.evaluate`):** model adalah fungsi `recommend(requests, history, k)` yang menerima `requests` [visitorid, pred_ts] (pred_ts = awal sesi pembelian, atau pembelian pertama untuk pembanding) dan `history` berisi hanya event milik pembeli itu sendiri dengan timestamp < pred_ts, lalu mengembalikan [visitorid, itemid, rank]. Label tidak pernah dikirim ke model. Pembeli tanpa rekomendasi bernilai 0 dan dihitung di kolom "tanpa rekomendasi".
- **Kategori item (kebocoran kecil yang diketahui, dicatat 2026-12-17):** `load_category_map` memakai nilai `categoryid` terbaru per item dari seluruh item properties, bukan nilai yang berlaku saat waktu prediksi. Kategori jarang berubah, jadi dampaknya diperkirakan kecil. Belum diperbaiki; perbaiki (kategori per waktu) sebelum fitur kategori dipakai ranker kalau dampaknya ternyata terukur.
- **Recall@K (keputusan D2 di `PRD.md`, diputuskan 2026-12-17):** per pembeli, jumlah item unik yang dibeli di jendela uji yang muncul di top-K, dibagi jumlah item unik yang dibeli (bukan min(K, ...)); lalu dirata-rata per pembeli. Metrik utama K = 10.
- **NDCG@K:** binary relevance, log2 discount, divided by the ideal DCG for that user, averaged over users.
- **Also reported (definisi ditulis 2026-12-17, `evaluation/metrics.py`):**
  - **MAP@10:** per pembeli AP@10 = jumlah precision@i di posisi i ≤ 10 yang berisi item relevan, dibagi min(10, jumlah item unik yang dibeli); lalu dirata-rata per pembeli. Penyebut min(K, ...) adalah definisi baku AP@K; ini berbeda dari penyebut Recall@K (D2), yang sengaja memakai semua item yang dibeli.
  - **Coverage@10:** item unik katalog yang muncul di minimal satu daftar top-10, dibagi ukuran katalog. Katalog (diputuskan 2026-12-17): keduanya dilaporkan. Angka utama memakai item dengan event di train bersih (212.665 item); pembandingnya item yang dibeli di train bersih (10.344 item). Kolom jumlah item unik ikut dilaporkan karena angka utama sangat kecil.
  - **Long-tail share@10 (APLT):** rata-rata per pembeli dari porsi item di daftar top-10-nya yang bukan item head. Item head = item terpopuler (pembeli unik di train bersih, sama dengan E01) yang bersama-sama mencakup X% pembelian train. X = 50% (diputuskan 2026-12-17; `long_tail_head_percent` di `configs/eval.yaml`; 2.395 item). Opsi 20% (422 item) dan 80% (6.841 item) dihitung sebagai pembanding di `experiments.md`.
  - **Candidate recall@N:** Recall@N per pembeli dengan definisi D2, untuk daftar sepanjang N dari satu sumber kandidat; batas atas yang bisa dicapai ranker di atas sumber itu. N = 200 (diputuskan 2026-12-17; `candidate_n` di `configs/eval.yaml`; AC6 di `PRD.md`). Opsi 50, 100, 500 dihitung sebagai pembanding di `experiments.md`.
  - Dihitung dengan `scripts/run_extra_metrics.py`. Coverage dan long-tail share dihitung per segmen dari kolom `recommended` di hasil per pembeli harness.
- **Segments:** all buyers, returning buyers, new buyers; plus all buyers tanpa visitor di atas 47 event (D3). Returning = punya event di train + val mentah (sama dengan `research.md`); new = tidak punya. Untuk laporan D3, jumlah event dihitung di jendela evaluasi itu sendiri (diputuskan 2026-12-17; di test: 35 dari 1.057 pembeli). Tanpa history / dengan history (ditambahkan 2026-12-17): pembeli yang tidak / yang punya event di history yang dikirim ke model, yaitu sebelum waktu prediksi; dengan cutoff sesi artinya sebelum sesi pembelian (test: 623 tanpa, 434 dengan). Karena dihitung dari history yang dikirim ke model, visitor yang event train-nya terbuang oleh cleaning ikut tanpa history (test: 1 pembeli kembali). Popular vs long-tail items for the final model.
- **Seeds:** stochastic models run with seeds 42, 43, 44 (proposed); report mean and standard deviation.
- **Significance (diputuskan 2026-12-17):** bootstrap berpasangan per pembeli dengan numpy, bukan uji Wilcoxon (scipy tidak dipasang). Hitung selisih metrik per pembeli (model − pembanding, pembeli yang sama), ambil ulang pembeli 5.000 kali dengan seed 42 (`configs/eval.yaml`; `evaluation/compare.py`), laporkan rata-rata selisih, selang 95%, dan jumlah pembeli yang menang / kalah. Dipakai untuk Recall@10 dan NDCG@10 pada perbandingan utama, untuk semua pembeli dan segmen yang relevan (contoh: E04 vs E01 di `experiments.md`).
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

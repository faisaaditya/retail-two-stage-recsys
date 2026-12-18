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
| Feature builder (shared by training and API) | `src/recsys/features/` | done untuk E08 (2026-12-17): `category.py` (kategori per waktu, R2-a), `build.py` (kandidat E07-first dan 28 fitur); tes kebocoran di `tests/test_features.py` dan `tests/test_category.py` |
| Ranker (LightGBM LambdaRank) | `src/recsys/ranker/` | in progress (2026-12-17): `lgbm.py`, `scripts/run_ranker.py`, `configs/ranker.yaml`; done sebagai reranker opsional (2026-12-17): validation dan test sudah dijalankan (`experiments.md`, E08: NDCG@10 naik nyata, Recall@10 semua pembeli tidak, jadi R4 tidak terpenuhi). Keputusan 2026-12-17: tidak dipakai sebagai model utama; E07-first tetap model utama, dan ranker disimpan sebagai reranker opsional untuk pembeli dengan history; rancangan dan keputusan R1 sampai R5 di bagian "Rancangan ranker" |
| API service (FastAPI) | `src/recsys/api/` | done langkah 1 (2026-12-17): `service.py` (artefak dimuat sekali saat startup, E07-first, E08 opsional), `app.py` (`/recommend`, `/health`), `tests/test_api.py`; format di bagian "API format". Docker Compose: done (2026-12-17, `Dockerfile`, `docker-compose.yml`, `setup.md`); load test: done (AC8 terpenuhi, `latency.md`); MLflow: done (2026-12-17, opsional; `--mlflow` di skrip eksperimen, server di service `mlflow` docker-compose, `setup.md`) |
| Demo UI (Streamlit) | `demo/` | demo HTML statis done (2026-12-17; keputusan pemilik proyek: HTML dulu, tanpa dependensi baru): `scripts/make_demo.py` -> `demo/index.html`, `src/recsys/report.py`, `tests/test_report.py`. Streamlit belum dibuat |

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

### Yang sudah dibuat (langkah 1, 2026-12-17)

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

- **Model:** default E07-first (model utama). `rerank=true` memakai E08 hanya untuk visitor dengan history (`configs/ranker.yaml` history_only); visitor lain tetap mendapat E07-first dengan `reranked: false`. Tanpa file model E08, `rerank=true` dijawab `503`.
- **Startup:** event dibagi dan dibersihkan seperti evaluasi (D3 untuk train dan validation, test utuh), lalu digabung. Tabel co-visitation dibangun dari train + val bersih dan popularitas statis dari train bersih, sama dengan evaluasi test (diputuskan 2026-12-17), supaya daftar API sama dengan daftar offline; dicek di `tests/test_api.py` terhadap `scripts/run_ranker.py`. Di laptop dengan data penuh: sekitar 26 s dan sekitar 1,1 GB RSS (sekali coba, 2026-12-17, bukan ukuran resmi).
- **Latensi** (opsi A dan B, 2026-12-17, `latency.md`): statistik item 7 hari dan daftar popularitas 7 hari disimpan per `pred_ts` (`FeatureContext.window_stats`, `recent_popularity`), riwayat kategori diurutkan sekali (`CategoryIndex`). Hasil identik dengan kode sebelumnya.
- **Waktu prediksi:** semua permintaan memakai `pred_ts` = 1 ms sesudah event terakhir di data. History = event visitor itu sendiri sebelum `pred_ts`.
- **Visitor tidak dikenal** (AC9): bukan error; daftar E07-first tanpa history (popularitas 7 hari, lalu popularitas statis), `has_history: false`.
- **Error:** `422` untuk parameter salah (`visitorid` hilang atau negatif, `k` di luar 1..candidate_n), `503` untuk `rerank=true` tanpa model E08.
- **Format ini yang dipakai** (diputuskan 2026-12-17): nama field mengikuti data (`visitorid`/`itemid`, bukan `user_id`/`item_id`), dan `source` per item.
- **Later** (dari rencana awal di bawah, belum dibuat): `item_id` (konteks halaman produk), `score` dan `reason`, `model_version`, `fallback`/`degraded`, `/similar`, `/metrics`.

### Rencana awal (sebelum langkah 1; bagian yang belum dibuat: later)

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

- One file per concern in `configs/`. Today `configs/split.yaml` holds `val_days` and `test_days`, `configs/clean.yaml` holds `max_events` (ambang cleaning D3 = 47), `configs/eval.yaml` holds `session_gap_minutes` (30), `long_tail_head_percent` (50) and `candidate_n` (200), `bootstrap_samples` (5000) and `bootstrap_seed` (42), `configs/popularity.yaml` holds `recent_days` (7, popularitas bergulir E04/E05), `configs/covisit.yaml` holds the co-visitation settings (E06/E07), and `configs/ranker.yaml` holds the ranker settings (E08), read as simple `key: value` lines without a YAML library (`recsys.config.read_simple_yaml`).
- Hyperparameters live in config files only, never as literals in code. A run logs its config to MLflow. **Keputusan F1 sampai F7, 2026-12-17:** MLflow dipasang sebagai opsi (`--mlflow` di `run_covisit.py` dan `run_ranker.py`; `setup.md`, bagian MLflow). Run dengan `--mlflow` mencatat semua config sebagai parameter di run induk, metrik per segmen di run anak (satu per model), dan booster E08 sebagai artefak `model/e08_booster.txt` di run anak E08. E00 sampai E06 tetap hanya di `experiments.md`. API tetap memuat model dari file; memuat dari MLflow ditunda (F6).
- A config value changes only with a measurement that justifies it, recorded in `experiments.md`.

## Evaluation standard

These rules apply to every number in the README and in `experiments.md`.

- **Split:** temporal, from `configs/split.yaml` (train, then 14 days validation, then 14 days test). Candidate sources fit on train; the ranker learns from labels in several 14-day windows at the end of train, and validation is used only to select (R1-b, diputuskan 2026-12-17; bagian "Rancangan ranker"); final numbers come from test. Final models may refit on train + validation before the test run; write down which.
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
  - **Candidate recall@N:** Recall@N per pembeli dengan definisi D2, untuk daftar sepanjang N dari satu sumber kandidat; batas atas yang bisa dicapai ranker di atas sumber itu. N = 200 (diputuskan 2026-12-17; `candidate_n` di `configs/eval.yaml`; AC6 di `PRD.md`). Opsi 50, 100, 500 dihitung sebagai pembanding di `experiments.md`. Minimum AC6 (diputuskan 2026-12-17, batas regresi sesudah pengukuran E07-first): ≥ 0,35 untuk semua pembeli dan ≥ 0,70 untuk pembeli dengan history, di test.
  - Dihitung dengan `scripts/run_extra_metrics.py`. Coverage dan long-tail share dihitung per segmen dari kolom `recommended` di hasil per pembeli harness.
- **Segments:** all buyers, returning buyers, new buyers; plus all buyers tanpa visitor di atas 47 event (D3). Returning = punya event di train + val mentah (sama dengan `research.md`); new = tidak punya. Untuk laporan D3, jumlah event dihitung di jendela evaluasi itu sendiri (diputuskan 2026-12-17; di test: 35 dari 1.057 pembeli). Tanpa history / dengan history (ditambahkan 2026-12-17): pembeli yang tidak / yang punya event di history yang dikirim ke model, yaitu sebelum waktu prediksi; dengan cutoff sesi artinya sebelum sesi pembelian (test: 623 tanpa, 434 dengan). Karena dihitung dari history yang dikirim ke model, visitor yang event train-nya terbuang oleh cleaning ikut tanpa history (test: 1 pembeli kembali). Popular vs long-tail items for the final model.
- **Seeds:** stochastic models run with seeds 42, 43, 44 (proposed); report mean and standard deviation.
- **Significance (diputuskan 2026-12-17):** bootstrap berpasangan per pembeli dengan numpy, bukan uji Wilcoxon (scipy tidak dipasang). Hitung selisih metrik per pembeli (model − pembanding, pembeli yang sama), ambil ulang pembeli 5.000 kali dengan seed 42 (`configs/eval.yaml`; `evaluation/compare.py`), laporkan rata-rata selisih, selang 95%, dan jumlah pembeli yang menang / kalah. Dipakai untuk Recall@10 dan NDCG@10 pada perbandingan utama, untuk semua pembeli dan segmen yang relevan (contoh: E04 vs E01 di `experiments.md`).
- **Results table format:**

| Model | Seg | Recall@10 | NDCG@10 | MAP@10 | Coverage | Run |
|---|---|---|---|---|---|---|
| popularity | all | | | | | `<mlflow run id>` |

## Rancangan ranker (usulan 2026-12-17; R1 sampai R5 diputuskan 2026-12-17)

**Keputusan 2026-12-17 (pemilik proyek):**

- **R1 = R1-b:** label diambil dari beberapa jendela 14 hari di akhir train. Validation murni untuk memilih model.
- **R2 = R2-a:** kategori diperbaiki dulu, yaitu kategori yang berlaku sebelum pred_ts, dengan tes kebocoran AC7.
- **R3 = R3-b:** langsung LightGBM LambdaRank, tanpa tahap model linear. Menambah `lightgbm` dan `scipy`.
- **R4:** kriteria keberhasilan seperti di bawah.
- **R5:** `candidate_n` tetap 200.

Pilihan R1 sampai R5 di bawah dibiarkan sebagai catatan alasannya. Hipotesisnya dicatat sebagai E08 di `experiments.md`.

### Kandidat masuk

Satu daftar per permintaan: E07-first (echo E05, lalu co-visitation, lalu isian E04) sepanjang `candidate_n` (200, `configs/eval.yaml`). Ranker hanya mengurutkan ulang daftar ini, jadi batas atasnya adalah candidate recall@200. Untuk tiap kandidat disimpan juga sumbernya (echo / co-visitation / isian) dan posisinya di daftar E07-first.

Ruang naik yang tersedia (diukur 2026-12-17, validation, E07-first):

- Dari 1.131 pembeli val, hanya 418 yang punya minimal satu item yang dibeli di top-200: 322 dengan history dan 96 tanpa history. Hanya grup ini yang memberi sinyal belajar untuk ranker.
- Dari 418 itu, 84 pembeli punya item benar di top-200 tapi tidak satu pun di top-10. Mereka sumber utama kenaikan Recall@10.
- Batas atas Recall@10: candidate recall@200 = 0,3413 di val dan 0,3540 di test, dibanding Recall@10 E07-first 0,2757 dan 0,2772.

### Data latih, label, dan pemilihan model (R1)

Label satu permintaan = item unik yang dibeli pembeli di jendela label (D2). Contoh positif = kandidat yang ada di label; negatif = kandidat lain di daftar yang sama (semua 200, tanpa sampling). Permintaan tanpa positif di top-200 tidak memberi sinyal untuk loss ranking. Permintaan itu dibuang dari data latih, tapi tetap dievaluasi.

Dua opsi jendela label:

- **R1-a: label dari validation saja.** Ini sesuai kalimat lama di Evaluation standard ("the ranker learns from validation labels"). Kandidat dan fitur val dibangun dari train bersih, seperti di E07. Pemilihan model memakai validasi silang 5 lipatan dengan pembagian per pembeli di dalam val. Untuk test, ranker dilatih ulang di seluruh val, dan kandidat test dibangun dari train + val.
  - Kelebihan: sederhana, sama dengan rencana awal.
  - Kekurangan: data latih kecil (418 grup bersinyal), dan val dipakai untuk melatih sekaligus memilih, jadi angka val optimis.
- **R1-b: beberapa jendela label di train, lalu val murni untuk memilih.** Contoh: 4 jendela 14 hari di bagian akhir train. Jendela 14 hari terakhir train bersih saja sudah berisi 1.078 pembeli. Untuk tiap jendela, kandidat dan fitur dibangun dari event sebelum jendela itu, sesuai aturan D1. Val tidak dipakai untuk melatih, hanya untuk memilih fitur dan hiperparameter. Untuk test, ranker dilatih ulang dengan jendela val ikut sebagai jendela label.
  - Kelebihan: data latih kira-kira 3 sampai 4 kali lebih banyak, dan angka val tidak bias.
  - Kekurangan: pipeline lebih panjang (tabel co-visitation dan popularitas dibangun per jendela), dan waktu jalan naik. Pola awal train (Mei 2015) mungkin agak berbeda dari Agustus/September.

Usulan: R1-b, karena 418 grup terlalu sedikit untuk memilih model dengan tenang, dan val tetap bersih. Kalau pipeline per jendela dirasa terlalu berat untuk minggu 5, R1-a bisa dipakai lebih dulu dengan catatan bahwa angka val optimis.

### Pencegahan kebocoran (AC7)

- Setiap fitur untuk permintaan (visitor, pred_ts) hanya memakai event dengan timestamp < pred_ts: history pembeli sendiri (D1) dan event semua visitor sebelum pred_ts (aturan 2026-12-17). Statistik yang tidak perlu terbaru boleh dibangun sekali dari event sebelum awal jendela label, seperti tabel co-visitation di E07.
- Label (pembelian di jendela) tidak pernah masuk fitur, termasuk tidak lewat statistik "pembeli unik per item" yang dihitung sampai akhir jendela.
- Satu modul fitur (`src/recsys/features/`) dipakai bersama oleh training, evaluasi, dan API.
- Tes pytest seperti `tests/test_recent.py`: menambah event pada atau sesudah pred_ts, termasuk transaksi label, tidak boleh mengubah satu nilai fitur pun.
- Test disentuh sekali, setelah semua pilihan dibuat di validation.

### Fitur awal

| Kelompok | Fitur |
|---|---|
| Permintaan / pembeli | jumlah event di history per jenis (view, addtocart, transaction); punya history atau tidak; jam sejak event terakhir; jumlah sesi sebelumnya |
| Pembeli × item | item pernah dilihat / dimasukkan keranjang / dibeli pembeli; jumlah view pembeli pada item; jam sejak interaksi terakhir dengan item; posisi item di daftar echo |
| Co-visitation | jumlah skor dari semua seed; skor maksimum; jumlah seed yang menghubungkan; peringkat seed terbaik |
| Item global (sebelum pred_ts) | pembeli unik 7 hari (E04); view 7 hari; rasio pembeli / pemirsa 7 hari; popularitas statis (E01); umur item sejak event pertama; item head (`long_tail_head_percent`) |
| Kategori | item satu kategori dengan item terbaru pembeli; jumlah event pembeli di kategori item; popularitas kategori 7 hari |
| Sumber | sumber kandidat (echo / co-visitation / isian) dan posisinya di daftar E07-first |

Properti item lain di-hash, jadi tidak dipakai di versi awal. Properti `available` bisa ditambahkan nanti dengan aturan waktu yang sama dengan kategori.

### Kebocoran kategori (R2)

`load_category_map` memakai `categoryid` terbaru per item, termasuk nilai yang tercatat sesudah pred_ts. Diukur 2026-12-17:

- 23.352 dari 417.053 item (5,6%) pernah berganti kategori. Dari jumlah itu, 13.260 item muncul di event dan 737 pernah dibeli.
- 2.948 item yang muncul di event baru punya catatan `categoryid` pertama sesudah awal val.

Bagi baseline E02, dampaknya kecil. Bagi ranker lain halnya: fitur kategori dipakai untuk semua 200 kandidat, dan pohon keputusan bisa menemukan pola dari nilai yang bocor. Opsi:

- **R2-a: perbaiki dulu.** Ambil kategori per waktu (nilai terakhir dengan timestamp < pred_ts, lewat `merge_asof`). Item tanpa nilai sebelum pred_ts dianggap tanpa kategori. Usahanya kecil: satu fungsi baru dan satu tes.
- **R2-b: pakai nilai terbaru, ukur selisihnya.** Hitung fitur dua kali di validation (terbaru vs per waktu), lalu perbaiki hanya kalau hasilnya berbeda.
- **R2-c: ranker awal tanpa fitur kategori.**

Usulan: R2-a. Karena AC7 meminta tes yang membuktikan tidak ada kebocoran, fitur kategori dengan nilai terbaru tidak akan lulus tes itu.

### Pilihan model (R3)

Paket di `~/venvs/ecomrec` (dicek 2026-12-17 dengan `pip list`): numpy 2.5.5, pandas 3.1.2, matplotlib, pytest, dan pendukung Jupyter. **scikit-learn, LightGBM, XGBoost, dan scipy belum terpasang.**

| Opsi | Dependensi baru | Kelebihan | Kekurangan |
|---|---|---|---|
| **R3-a: model linear dengan numpy** (regresi logistik per kandidat, atau RankNet linear berpasangan, ditulis sendiri dengan gradient descent; fitur distandardisasi) | tidak ada | Tanpa paket baru; bobot mudah dibaca; cepat; cocok dengan data latih kecil | Kode optimisasi ditulis dan dites sendiri; tidak menangkap interaksi fitur, kecuali dibuat manual (mis. echo × posisi); biasanya kalah dari pohon di tugas seperti ini |
| **R3-b: LightGBM LambdaRank** (objektif `lambdarank`, grup per permintaan) | `lightgbm`, yang menarik `scipy` | Langsung mengoptimalkan NDCG; menangkap interaksi dan nilai hilang; sudah tertulis di rencana (tabel Components); standar di sistem dua tahap | Dua paket baru, dicatat di `setup.md`; lebih banyak hiperparameter, rawan overfit dengan 418 grup (R1-a); hasil bisa sedikit berubah antar versi |
| R3-c: scikit-learn `HistGradientBoostingClassifier` (per kandidat) | `scikit-learn`, yang menarik `scipy`, `joblib`, `threadpoolctl` | Pohon tanpa objektif ranking khusus; API umum | Lebih banyak paket daripada R3-b, padahal tidak punya objektif ranking. Tidak diusulkan |

Usulan bertahap untuk diputuskan:

1. R3-a lebih dulu sebagai ranker pertama. Tanpa dependensi, ia sudah menguji apakah fitur di atas mengalahkan urutan E07-first.
2. R3-b sesudahnya bila disetujui, dengan R3-a sebagai pembanding.

Kalau tujuan portofolio memang menampilkan LambdaRank, langsung ke R3-b juga masuk akal. Biayanya dua paket baru.

### Putaran kedua di validation (diputuskan 2026-12-17)

Putaran pertama (`experiments.md`, E08) tidak mengalahkan E07-first di validation. Test ditahan, lalu dicoba dua perubahan dengan aturan pemilihan yang ditulis sebelum run:

- **Ranker hanya untuk pembeli dengan history (a):** pembeli tanpa history (tanpa event sebelum pred_ts) tetap mendapat urutan E07-first. Karena ranker hanya dipakai untuk pembeli dengan history, ia juga hanya dilatih dari grup dengan history, dan early stopping memakai grup val dengan history yang punya positif.
- **Grid (b) dan jumlah jendela:** learning rate {0,05; 0,02} × minimal baris per daun {50; 200} × jumlah jendela label {2; 4; 6} = 12 kombinasi. Parameter lain tetap (31 daun, paling lama 1000 ronde, early stopping 50 ronde, seed 42).
- **Aturan pilih:** NDCG@10 semua pembeli di validation, dihitung harness, tertinggi; seri dipecah dengan Recall@10. Kombinasi terpilih dan iterasi terbaiknya ditulis ke `configs/ranker.yaml` (`n_windows`, `learning_rate`, `min_data_in_leaf`, `test_boost_round`).
- **Test** dijalankan sekali dengan kombinasi terpilih, setelah pemilik proyek memeriksa hasil validation. Kalau E08 tetap kalah dari E07-first, hasilnya dicatat apa adanya dan E07-first tetap menjadi model utama.
- **Hasil dan keputusan (2026-12-17):** di test, NDCG@10 naik nyata tapi Recall@10 semua pembeli tidak, jadi R4 tidak terpenuhi (`experiments.md`, E08). E07-first tetap model utama; E08 disimpan sebagai reranker opsional untuk pembeli dengan history.
- **Catatan:** 12 kombinasi dipilih di validation yang juga dipakai untuk early stopping, jadi angka val kombinasi terpilih optimis.

### Kriteria keberhasilan (R4)

- **Acuan:** E07-first, harness dan pembeli yang sama.
- **Utama:** NDCG@10 dan Recall@10 di test, semua pembeli. Bootstrap berpasangan per pembeli (`evaluation/compare.py`, 5.000 kali, seed 42), selang 95% selisih ranker − E07-first di atas nol. Ini sama dengan AC4.
- **Juga dilaporkan:** MAP@10, per segmen termasuk tanpa history dan dengan history, coverage, dan long-tail share. Untuk segmen tanpa history, ranker hanya bisa mengurutkan ulang isian popularitas.
- **Syarat tambahan yang diusulkan:** Recall@10 segmen dengan history tidak turun, yaitu selang 95% tidak seluruhnya di bawah nol.
- **Model stokastik** (R3-b dengan bagging atau subsampling): seed 42, 43, 44; laporkan rata-rata dan simpangan baku (Evaluation standard).
- Karena ruang naiknya sempit (84 pembeli val), selang bootstrap kemungkinan lebar. Hasil "tidak beda nyata" tetap dicatat apa adanya.

### Langkah implementasi (perkiraan)

1. Bila R2-a dipilih: kategori per waktu (`data/load.py` atau modul baru) dan tes. Sekitar setengah hari.
2. Pembuat kandidat yang mengembalikan baris [permintaan, item, sumber, posisi, skor co-visitation], bukan hanya peringkat (refaktor kecil `covisit.py`). Sekitar setengah hari.
3. `src/recsys/features/`: fungsi fitur di tabel di atas dan tes kebocoran. Sekitar 1 sampai 2 hari.
4. Pembuat data latih untuk R1-a atau R1-b (jendela, label, grup). Sekitar 1 hari (R1-b lebih lama).
5. `src/recsys/ranker/`: R3-a atau R3-b, dengan hiperparameter di `configs/ranker.yaml`. Sekitar 1 hari.
6. `scripts/run_ranker.py val|test`: pilih di val, test sekali, bootstrap vs E07-first, tabel per segmen. Catat E08 di `experiments.md`; perubahan dependensi di `setup.md`.

### Keputusan yang dibutuhkan

| ID | Pertanyaan | Usulan |
|---|---|---|
| R1 | Jendela label: val saja (R1-a), atau beberapa jendela di train dengan val murni untuk memilih (R1-b)? | R1-b |
| R2 | Kategori: perbaiki per waktu dulu (R2-a), ukur dulu (R2-b), atau tanpa fitur kategori (R2-c)? | R2-a |
| R3 | Model: linear numpy (R3-a), LightGBM LambdaRank (R3-b, menambah `lightgbm` + `scipy`), atau bertahap? | bertahap: R3-a lalu R3-b |
| R4 | Kriteria keberhasilan di atas, termasuk syarat segmen dengan history? | seperti tertulis |
| R5 | N tetap 200 untuk ranker, atau dicoba lebih pendek (mis. 100) supaya data latih lebih kecil? | tetap 200 (`candidate_n`) |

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

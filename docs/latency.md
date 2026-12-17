# Latensi `/recommend`: pengukuran eksploratif

> **Status AC8 (diputuskan 2026-12-17, `PRD.md`):** kondisi ukur ditetapkan sesudah pengukuran di bawah. AC8 diukur pada E07-first: 8 request bersamaan, 300 request sesudah 20 pemanasan, separuh visitor tanpa history, satu proses uvicorn, mesin di bagian Kondisi. Hasil sesudah opsi A dan B: p95 59–75 ms, **terpenuhi**. E08 (`rerank=true`) opsional, dilaporkan terpisah dan tidak termasuk AC8. Pengukuran sebelum opsi A dan B bersifat eksploratif. Angka di sini **bukan** keputusan AC8 terpenuhi atau gagal. Belum ada kode atau config yang diubah untuk mengoptimasi.

Diukur 2026-12-17 (malam), API dari `src/recsys/api/` sesudah lima keputusan langkah 1 diterapkan. Dua keadaan kode, setelan ukur sama:

- **Sebelum:** kode sebelum opsi A dan B. Ini bagian "Hasil" dan "Rincian satu request E08".
- **Sesudah A + B:** opsi A dan B dikerjakan (disetujui pemilik proyek 2026-12-17). Ini bagian "Sesudah opsi A dan B" di bawah.

## Kondisi

Setup API: tabel co-visitation dari train + val bersih, popularitas statis dari train bersih, sama dengan evaluasi test (keputusan 2026-12-17). Startup dan request pemanasan tidak dihitung (keputusan AC8, 2026-12-17). Kondisi AC8 lainnya diputuskan sesudah pengukuran ini (lihat status di atas).

| Hal | Nilai |
|---|---|
| Mesin | AMD Ryzen 7 260 w/ Radeon 780M Graphics, 16 CPU terlihat di WSL, 7,8 GB RAM terlihat di WSL; Linux 6.18.58.1-microsoft-standard-WSL2, Ubuntu 24.04.5, Python 3.12 (`~/venvs/ecomrec`) |
| Server | `uvicorn recsys.api.app:app --port 8000 --log-level warning`: 1 proses, 1 worker, tanpa Docker; data RetailRocket penuh; model E08 `data/models/e08_lgbm.txt` dimuat |
| Klien | `scripts/load_test.py` di mesin yang sama: thread + `http.client`, satu koneksi keep-alive per thread; latensi diukur di klien (kirim sampai body selesai dibaca) |
| Request | 300 terukur per baris, sesudah 20 request pemanasan yang tidak dihitung; k = 10 |
| Campuran visitor | 50% visitorid acak dari `events.csv` (punya history di API), 50% id yang tidak ada di data (tanpa history); seed 42 (run 1) dan 7 (run 2) |
| Concurrency | 1, 4, 8 thread klien |
| Startup dan memori | startup 28 s; RSS server 1,29 GB sesudah startup, 1,88 GB sesudah kedua run (belum diselidiki: cache allocator atau pertumbuhan memori) |

`rerank=true` hanya memakai E08 untuk visitor dengan history, jadi pada baris `rerank=true` separuh request (tanpa history) tetap berjalan lewat E07-first. Itu sebabnya p50 rendah dan p95 tinggi.

## Hasil (sebelum opsi A dan B)

Run 1 (seed 42):

| Model | Concurrency | Request | Dengan history | Error | Request/s | p50 ms | p95 ms | p99 ms | Maks ms |
|---|---|---|---|---|---|---|---|---|---|
| E07-first | 1 | 300 | 150 | 0 | 78.5 | 11.7 | 16.1 | 41.1 | 45.7 |
| E07-first | 4 | 300 | 150 | 0 | 76.8 | 47.4 | 80.2 | 127.7 | 130.2 |
| E07-first | 8 | 300 | 150 | 0 | 75.7 | 100.2 | 143.5 | 177.5 | 231.0 |
| rerank=true (E08 bila ada history) | 1 | 300 | 150 | 0 | 10.2 | 23.3 | 214.7 | 233.6 | 290.5 |
| rerank=true (E08 bila ada history) | 4 | 300 | 150 | 0 | 9.2 | 215.5 | 865.5 | 921.6 | 941.9 |
| rerank=true (E08 bila ada history) | 8 | 300 | 150 | 0 | 9.0 | 434.1 | 1749.3 | 1859.4 | 1992.7 |

Run 2 (seed 7, untuk melihat variasi):

| Model | Concurrency | Request | Dengan history | Error | Request/s | p50 ms | p95 ms | p99 ms | Maks ms |
|---|---|---|---|---|---|---|---|---|---|
| E07-first | 1 | 300 | 150 | 0 | 80.2 | 12.0 | 15.4 | 17.1 | 46.8 |
| E07-first | 4 | 300 | 150 | 0 | 80.4 | 48.3 | 62.9 | 105.0 | 122.9 |
| E07-first | 8 | 300 | 150 | 0 | 75.0 | 101.6 | 144.4 | 159.4 | 171.3 |
| rerank=true (E08 bila ada history) | 1 | 300 | 150 | 0 | 9.9 | 25.4 | 214.1 | 239.0 | 242.2 |
| rerank=true (E08 bila ada history) | 4 | 300 | 149 | 0 | 9.4 | 234.3 | 842.7 | 972.6 | 1048.9 |
| rerank=true (E08 bila ada history) | 8 | 300 | 150 | 0 | 9.2 | 396.2 | 1661.4 | 1943.0 | 2518.0 |

Yang terlihat:

- E07-first di concurrency 1: p95 sekitar 15 sampai 16 ms.
- Throughput berhenti di sekitar 75 sampai 80 request/s untuk E07-first, dan sekitar 9 sampai 10 untuk `rerank=true`, berapa pun concurrency-nya. Kerjanya Python/pandas dalam satu proses (GIL), jadi thread tambahan hanya menambah antrean: p95 naik kira-kira sebanding dengan concurrency (E07-first 4 thread sekitar 63 sampai 80 ms, 8 thread sekitar 144 ms).
- `rerank=true`: p95 sekitar 214 ms bahkan di concurrency 1, karena satu request E08 sekitar 0,2 s (rincian di bawah).
- Run sebelumnya dengan setup lama (tabel dari semua event) memberi angka yang mirip; setup tabel tidak mengubah latensi secara berarti.

Ulangi: jalankan server di satu terminal, lalu `python scripts/load_test.py --requests 300 --concurrency 1 4 8 [--seed 7]`.

## Rincian satu request E08 (sebelum opsi A dan B)

`python scripts/profile_rerank.py --visitors 30 --cprofile`: di dalam proses, tanpa HTTP, 30 visitor dengan history (seed 42), sesudah satu pemanasan. Median per request:

| Tahap | Median ms | p95 ms |
|---|---|---|
| history lookup | 0.5 | 0.8 |
| E08: kandidat E07-first (n = 200) | 9.8 | 15.6 |
| ↳ di dalamnya, popularitas 7 hari (`ctx.fill`) | 6.6 | 11.0 |
| E08: fitur pembeli dan pembeli x item | 11.3 | 17.5 |
| E08: fitur co-visitation | 1.6 | 2.3 |
| **E08: fitur item 7 hari dan kategori** | **150.9** | **203.0** |
| E08: rapikan frame | 2.0 | 2.7 |
| E08: `build_features` total | 177.9 | 230.4 |
| E08: LightGBM predict (200 baris) | 1.7 | 3.8 |
| E08: `rank_frame` (predict + urut) | 4.1 | 9.8 |
| semua tahap | 207.4 | 257.9 |

Model LightGBM-nya sendiri murah (sekitar 2 ms). Sekitar 85% waktu ada di `_item_and_category_features` (`features/build.py`). Menurut cProfile (30 request, 6,6 s di `build_features`; mesin sedikit lebih sibuk daripada tabel di atas):

1. **`_Stream.unique_visitor_counts`: sekitar 80 ms per request.** Untuk tiap request, `np.unique(..., axis=1)` dijalankan atas semua pasangan (item, visitor) di jendela 7 hari (transaksi dan view), lalu `bincount` atas sekitar 233 ribu item. Hasilnya hanya bergantung pada `pred_ts`, dan di API semua request memakai `pred_ts` yang sama.
2. **`category_at`: sekitar 74 ms per request.** Dipanggil 3 kali per request (kandidat, history, transaksi 7 hari); tiap panggilan mengurutkan ulang seluruh riwayat kategori (788.214 baris) lalu `merge_asof`.
3. Sisanya: hitungan view/addtocart 7 hari (`bincount`, juga hanya bergantung pada `pred_ts`), `ctx.fill` (popularitas 7 hari untuk isian kandidat, sekitar 7 ms per request, juga hanya bergantung pada `pred_ts`), dan overhead pandas kecil-kecil.

E07-first (k = 10) sekitar 10 ms, dan sekitar 7 ms di antaranya juga `ctx.fill`.

## Opsi optimasi (A dan B dikerjakan 2026-12-17; C dan D ditunda 2026-12-17; E tidak dikerjakan)

Semua opsi A sampai C tidak mengubah angka offline: keluaran harus identik bit per bit, dan bisa dibuktikan dengan tes yang membandingkan dengan jalur sekarang.

| # | Opsi | Perkiraan dampak | Risiko / catatan |
|---|---|---|---|
| A (dikerjakan) | **Cache per `pred_ts`** untuk semua hasil yang hanya bergantung pada waktu: hitungan item 7 hari (pembeli unik, viewer unik, view, addtocart), daftar popularitas 7 hari (`ctx.fill`), dan transaksi 7 hari per kategori. Di API `pred_ts` tetap, jadi praktis dihitung sekali saat startup; di evaluasi offline banyak request juga berbagi `pred_ts` per sesi | E08 sekitar −75 sampai −90 ms (unique_visitor_counts, bincount, fill); E07-first sekitar −7 ms (dari ~10 ke ~3 ms) | Perubahan kode di `features/build.py` dan `candidates/recent.py`; perlu tes kesamaan. Memori tambahan kecil (beberapa array sepanjang jumlah item) |
| B (dikerjakan) | **Urutkan riwayat kategori sekali** saat `FeatureContext` dibuat, bukan di tiap `category_at`; atau, untuk `pred_ts` tetap, peta item → kategori saat itu sebagai array | E08 sekitar −30 sampai −45 ms | Perubahan kecil; aturan R2-a (catatan < pred_ts) tetap |
| C (ditunda) | Kurangi overhead pandas untuk satu request (groupby/merge kecil di `_request_features`, `rank_frame`) | E08 sekitar −10 sampai −20 ms | Lebih banyak kode; hasil kecil. Kerjakan sesudah A dan B diukur |
| D (ditunda) | **Beberapa worker uvicorn** (`--workers N`) | Throughput naik kira-kira N kali; p95 pada concurrency tinggi turun | Tiap worker memuat data sendiri: sekitar 1,1 sampai 1,5 GB per worker, sedangkan WSL melihat 7,8 GB RAM. Ini keputusan config dan memori (PRD: memori serving masih **to decide**) |
| E | Ranker dengan fitur lebih sedikit atau tanpa kategori | Tidak jelas | Mengubah model dan angka offline; perlu eksperimen baru. Tidak disarankan sebelum A dan B |

Perkiraan kasar sebelum dikerjakan (hasil sebenarnya di bagian berikut): A + B membawa satu request E08 dari sekitar 210 ms ke sekitar 90 sampai 110 ms (masih dekat batas 100 ms, jadi C atau D mungkin tetap perlu), dan E07-first ke sekitar 3 sampai 5 ms. Ini belum diukur; tiap opsi diukur sebelum dan sesudah dengan `scripts/profile_rerank.py` dan `scripts/load_test.py`.

## Sesudah opsi A dan B

**Perubahan kode** (tanpa perubahan config, model, atau fitur):

- **A:**
  - `FeatureContext.window_stats(pred_ts)` (`features/build.py`) menyimpan hitungan item 7 hari dan transaksi 7 hari per kategori untuk 4 `pred_ts` terakhir (`WINDOW_CACHE`), dengan lock supaya aman dipakai beberapa thread.
  - `ranking_at` di `candidates/recent.py` (daftar popularitas 7 hari) disimpan dengan `lru_cache` untuk 64 pasangan (pred_ts, k) terakhir (`RANKING_CACHE`).
- **B:** `CategoryIndex` (`features/category.py`) mengurutkan riwayat kategori sekali saat `FeatureContext` dibuat, lalu menjawab tiap pertanyaan dengan satu `searchsorted`. Aturannya sama dengan `category_at`: catatan terakhir dengan timestamp < pred_ts (R2-a). `category_at` tetap ada sebagai acuan.

**Bukti hasil tidak berubah:**

- **Dibandingkan dengan kode lama (git HEAD) di data penuh**, sekali jalan, skrip sementara di luar repo. Hasilnya identik bit per bit (`assert_frame_equal`, `check_exact=True`) untuk:
  - fitur E08 semua pembeli test, 211.400 baris dengan pred_ts berbeda-beda;
  - fitur 300 visitor acak pada pred_ts API, 60.000 baris;
  - daftar E07-first mereka.
- **Tes baru:**
  - `tests/test_category.py`: `CategoryIndex` = `category_at` pada 2.000 pertanyaan acak, dengan banyak seri timestamp, item tanpa catatan, dan waktu di luar rentang.
  - `tests/test_features.py`: fitur dengan cache = fitur dari konteks baru, juga sesudah cache penuh dan pred_ts lama dihitung ulang.
- **`tests/test_api.py`:** daftar API = daftar offline untuk E07-first dan E08, tetap lulus.

**Load test sesudah A + B** (setelan sama: 300 request + 20 pemanasan, concurrency 1/4/8, 50% visitor tidak dikenal, seed 42 dan 7, mesin sama):

Run 1 (seed 42):

| Model | Concurrency | Request | Dengan history | Error | Request/s | p50 ms | p95 ms | p99 ms | Maks ms |
|---|---|---|---|---|---|---|---|---|---|
| E07-first | 1 | 300 | 150 | 0 | 192.6 | 4.9 | 7.7 | 11.9 | 14.7 |
| E07-first | 4 | 300 | 150 | 0 | 177.5 | 20.1 | 31.6 | 106.5 | 115.0 |
| E07-first | 8 | 300 | 150 | 0 | 171.2 | 43.9 | 74.6 | 92.8 | 103.9 |
| rerank=true (E08 bila ada history) | 1 | 300 | 150 | 0 | 48.1 | 9.5 | 44.3 | 57.2 | 92.0 |
| rerank=true (E08 bila ada history) | 4 | 300 | 150 | 0 | 30.2 | 69.8 | 291.6 | 317.6 | 370.6 |
| rerank=true (E08 bila ada history) | 8 | 300 | 150 | 0 | 30.4 | 145.4 | 548.3 | 641.2 | 666.1 |

Run 2 (seed 7):

| Model | Concurrency | Request | Dengan history | Error | Request/s | p50 ms | p95 ms | p99 ms | Maks ms |
|---|---|---|---|---|---|---|---|---|---|
| E07-first | 1 | 300 | 150 | 0 | 195.2 | 4.5 | 8.9 | 10.8 | 13.2 |
| E07-first | 4 | 300 | 150 | 0 | 168.7 | 22.6 | 34.8 | 39.7 | 41.8 |
| E07-first | 8 | 300 | 150 | 0 | 181.0 | 44.0 | 58.5 | 73.7 | 74.9 |
| rerank=true (E08 bila ada history) | 1 | 300 | 150 | 0 | 44.8 | 11.5 | 47.2 | 64.8 | 127.6 |
| rerank=true (E08 bila ada history) | 4 | 300 | 149 | 0 | 30.2 | 66.8 | 290.3 | 326.7 | 401.2 |
| rerank=true (E08 bila ada history) | 8 | 300 | 150 | 0 | 30.3 | 147.8 | 576.7 | 652.7 | 684.7 |

Ringkasan p95 (kisaran dua run):

| Model | Concurrency | Sebelum | Sesudah A + B |
|---|---|---|---|
| E07-first | 1 | 15–16 ms | 8–9 ms |
| E07-first | 4 | 63–80 ms | 32–35 ms |
| E07-first | 8 | 143–144 ms | 59–75 ms |
| rerank=true | 1 | 214–215 ms | 44–47 ms |
| rerank=true | 4 | 843–866 ms | 290–292 ms |
| rerank=true | 8 | 1661–1749 ms | 548–577 ms |

Throughput naik dari sekitar 75–80 ke sekitar 170–195 request/s (E07-first), dan dari sekitar 9–10 ke sekitar 30–48 (`rerank=true`). Antrean karena satu proses (GIL) tetap ada: p95 `rerank=true` naik tajam di concurrency 4 dan 8. Opsi C dan D belum dikerjakan.

**Rincian satu request E08 sesudah A + B** (`python scripts/profile_rerank.py --visitors 30 --cprofile`, setelan sama):

| Tahap | Median ms sebelum | Median ms sesudah | p95 ms sesudah |
|---|---|---|---|
| E07: `candidates()` utuh, k = 10 | 9.8 | 2.6 | 4.5 |
| E08: kandidat (n = 200) | 9.8 | 2.9 | 4.1 |
| E08: fitur pembeli dan pembeli x item | 11.3 | 11.7 | 14.6 |
| E08: fitur co-visitation | 1.6 | 1.4 | 1.9 |
| E08: fitur item 7 hari dan kategori | 150.9 | 9.7 | 13.8 |
| E08: `build_features` total | 177.9 | 28.6 | 34.9 |
| E08: `rank_frame` (predict + urut) | 4.1 | 3.6 | 5.2 |
| semua tahap | 207.4 | 40.7 | 49.5 |

Sisa waktu sekarang tersebar di overhead pandas kecil-kecil (groupby, merge, join per request); tahap terbesar adalah fitur pembeli (sekitar 12 ms). Ini wilayah opsi C.

**Memori dan startup:**

| | Sebelum | Sesudah A + B |
|---|---|---|
| Startup | 28 s | 19 s |
| RSS sesudah startup | 1,29 GB | 1,33 GB |
| RSS sesudah dua run load test | 1,88 GB | 1,35 GB |

Kenaikan memori sebelumnya tidak muncul lagi sesudah A + B. Dugaan (belum diselidiki): kenaikan itu berasal dari array sementara besar per request (pengurutan riwayat kategori dan `np.unique` atas jendela 7 hari) yang tertahan oleh allocator. Cache baru sendiri kecil: 4 x 4 array sepanjang jumlah item (sekitar 30 MB) ditambah 64 daftar.

**Keputusan 2026-12-17:** opsi C dan D **ditunda**, karena E08 hanya opsional dan E07-first sudah memenuhi AC8. Antrean E08 pada 4 dan 8 request bersamaan tetap tercatat di atas.

## Di dalam Docker Compose (eksploratif, 2026-12-17)

Bukan bagian dari AC8, karena AC8 diukur dengan satu proses uvicorn langsung di WSL. Ini hanya pembanding.

- **Setup:**
  - container `docker compose up` (image `python:3.12-slim`, Python 3.12.16; numpy, pandas dan lightgbm sama versinya), Docker Engine 29.10.2 di WSL Ubuntu;
  - klien `scripts/load_test.py` di WSL ke `localhost:8000`, mesin yang sama;
  - kondisi AC8: 8 request bersamaan, 300 request sesudah 20 pemanasan, 50% visitor tanpa history.

| Model | Seed | Request/s | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|
| E07-first | 42 | 108.2 | 67.5 | 106.4 | 118.5 |
| E07-first | 7 | 153.4 | 49.7 | 80.5 | 98.3 |
| E07-first | 42 (ulang) | 146.8 | 52.3 | 76.7 | 116.7 |
| E07-first | 7 (ulang) | 145.4 | 54.9 | 70.9 | 84.1 |
| E07-first | 42 (ulang ke-2) | 147.4 | 51.6 | 80.3 | 104.3 |
| rerank=true | 42 | 26.6 | 182.0 | 611.4 | 725.4 |
| rerank=true | 7 | 24.7 | 233.7 | 706.1 | 793.4 |

Hasilnya:

- **E07-first:** di container p95 71–106 ms dalam lima run; satu dari lima di atas 100 ms, yaitu run pertama, segera sesudah startup. Di luar container p95 59–75 ms. Container sedikit lebih lambat dan lebih bervariasi; penyebabnya belum diselidiki.
- **Memori container:** 1,22 GiB sesudah startup, 2,17 GiB sesudah run ini. Angka 2,17 ternyata page cache file CSV yang menjadi aktif, bukan memori proses; lihat bagian Diagnosis.
- **Satu run p95 106 ms:** tidak terulang di 10 run berikutnya (59–76 ms); lihat bagian Diagnosis.

## Diagnosis: latensi container dan memori (2026-12-17, hanya pengukuran, belum ada perbaikan)

### Memori

Container baru (`docker compose up`), lalu 4 run E07-first dan 3 run `rerank=true`, masing-masing dengan 8 request bersamaan dan 300 request. Sesudah tiap run diukur `docker stats`, RSS proses uvicorn (`/proc/1/status`), dan memory.stat cgroup:

| Saat | docker stats | RSS proses | cgroup anon | cgroup file (page cache) |
|---|---|---|---|---|
| sesudah startup | 1,29 GiB | 1.320 MB | 1.285 MB | 1.070 MB |
| sesudah E07-first run 1 | 1,45 GiB | 1.394 MB | 1.355 MB | 1.070 MB |
| sesudah E07-first run 2 sampai 4 | 1,45 GiB | 1.394 MB | 1.358 MB | 1.070 MB |
| sesudah rerank run 1 | 1,47 GiB | 1.409 MB | 1.370 MB | 1.070 MB |
| sesudah rerank run 2 dan 3 | 1,47 GiB | 1.409 MB | 1.370–1.373 MB | 1.070 MB |
| sesudah host membaca file CSV (`cat data/raw/*.csv > /dev/null`) | **2,30 GiB** | 1.409 MB | 1.370 MB | 1.070 MB (active_file 113 -> 965 MB) |

Temuan:

- **Proses tidak bocor memori.** RSS naik sekitar 75 MB pada run pertama, sekitar 15 MB pada run rerank pertama, lalu datar (VmHWM 1.458 MB tetap). Penyebab yang paling mungkin: arena malloc per thread dan cache A + B yang terisi; cache window paling banyak 4 pred_ts.
- **Angka 2,17 GiB sebelumnya adalah page cache file data, bukan proses.** Container membaca CSV (sekitar 940 MB) saat startup, dan page cache itu dibebankan ke cgroup container. Selama halaman itu "inactive", `docker stats` tidak menghitungnya. Begitu file yang sama dibaca lagi dari host (sebelumnya oleh skrip pembanding yang membaca `events.csv`; di sini dengan `cat`), halaman itu menjadi "active" dan ikut terhitung. Memori ini bisa diambil kembali oleh kernel bila perlu. Tanpa batas memori di compose, tidak ada efeknya selain angka yang tampak besar.
- **Kenaikan lokal 1,29 -> 1,88 GB sebelum A + B** (RSS proses, bukan page cache) tidak muncul lagi sesudah A + B (stabil sekitar 1,35 GB). Itu cocok dengan array sementara besar per request di kode lama (pengurutan 788 ribu baris kategori dan `np.unique` atas jendela 7 hari) yang tertahan di arena malloc. Ini kesimpulan dari perbandingan sebelum dan sesudah, tanpa profil allocator.

### Latensi E07-first di container

| | Container: restart 1 | Container: restart 2 | Lokal: start 1 | Lokal: start 2 |
|---|---|---|---|---|
| p95 run 1 (langsung sesudah startup + 20 pemanasan) | 75,5 ms | 59,0 ms | 60,7 ms | 66,5 ms |
| p95 run 2 | 65,6 ms | 67,3 ms | 63,7 ms | 60,4 ms |
| p95 run 3 | 64,7 ms | 67,3 ms | 65,5 ms | 72,2 ms |
| request/s | 161–167 | 161–173 | 166–174 | 167–172 |

Kondisi: AC8 (8 request bersamaan, 300 request, seed 42, 50% tanpa history), dijalankan berurutan pada malam yang sama. Ditambah 4 run container pada uji memori di atas (seed 41–44): p95 61,9–73,4 ms.

Temuan:

- **Container tidak lebih lambat.** Dalam 10 run container, p95 59–76 ms; lokal 60–72 ms. Selisihnya di dalam variasi antar-run.
- **Konfigurasinya sama.** Container melihat 16 CPU tanpa batas (`cpu.max` = max). Perintah uvicorn sama (1 proses, loop dan worker default). Tidak ada variabel thread (OMP, OpenBLAS) di kedua tempat. numpy, pandas dan lightgbm versinya sama; Python 3.12.16 di container, 3.12.3 lokal.
- **Efek run pertama tidak terulang.** Run pertama sesudah startup tidak konsisten lebih lambat (75,5 dan 59,0 ms).
- **Klien load test memakai sekitar 2 s CPU per run**, kira-kira satu core dari 16. Klien tidak kehabisan CPU, tapi thread kliennya ikut berebut GIL di prosesnya sendiri; ini berlaku sama untuk container dan lokal.
- **Penyebab run 106 ms sebelumnya tidak bisa dibuktikan.** Run itu dijalankan tepat sesudah skrip pembanding (pandas membaca `events.csv`) dan sesudah server lokal kedua dimatikan, jadi kemungkinan besar mesin sedang sibuk. p99 di atas 100 ms juga sesekali muncul di lokal (114,7 ms). Artinya satu run 300 request cukup bising di dekat batas.

### Opsi (keputusan 2026-12-17: M1 dikerjakan; M2, L1, L2 ditunda)

| # | Opsi | Untuk |
|---|---|---|
| M1 (dikerjakan) | Biarkan; catat di `setup.md` bahwa `docker stats` ikut menghitung page cache aktif, dan pakai RSS proses atau `cgroup anon` untuk memori proses | memori |
| M2 (ditunda) | Batas memori di compose (mis. `mem_limit` sekitar 2 GB) supaya page cache ditekan lebih dulu; perlu diuji agar container tidak OOM saat startup (puncak 1.458 MB) | memori |
| L1 (ditunda) | Protokol AC8 lebih kuat: beberapa run (mis. 5) dan laporkan median dan maksimum p95, dan jalankan saat mesin diam; ini mengubah kondisi ukur AC8, jadi perlu keputusan | variasi latensi |
| L2 (ditunda) | Klien load test dengan beberapa proses alih-alih thread, supaya GIL klien tidak ikut terukur | variasi latensi |

### Cara mengukur memori (keputusan M1, 2026-12-17)

Memori serving dilaporkan sebagai **memori proses**: RSS proses uvicorn (VmRSS di `/proc/<pid>/status`), atau `anon` di `memory.stat` cgroup untuk container. **Bukan** angka `docker stats`, karena angka itu ikut menghitung page cache file data yang aktif, dan bisa naik sekitar 1 GB hanya karena file CSV dibaca lagi dari host.

```bash
# di luar container (pid uvicorn)
ps -o rss= -p <pid> | awk '{print $1/1024 " MB"}'
# di dalam container (uvicorn = PID 1)
docker compose exec api sh -c 'grep -E "VmRSS|VmHWM" /proc/1/status; grep "^anon " /sys/fs/cgroup/memory.stat'
```

Angka acuan sesudah A + B: sekitar 1,32 sampai 1,41 GB RSS (puncak 1.458 MB), datar sesudah load test berulang.


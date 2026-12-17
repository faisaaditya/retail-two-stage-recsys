# Experiment log

One change per experiment. Every run uses the same harness and split (`DESIGN.md`, Evaluation standard). Write the hypothesis before running, and the decision right after.

## How to add a row

1. Pick the next ID (E00, E01, ...).
2. Write the hypothesis and the single change compared with the reference run.
3. Run, log to MLflow, copy the numbers and the run id here. **Keputusan 2026-12-17:** MLflow belum dipasang; dipasang nanti saat eksperimen mulai banyak. Sampai saat itu, angka dicatat di dokumen ini dan skrip run (mis. `scripts/run_baselines.py`) ditulis di kolom MLflow run supaya bisa diulang.
4. Decide: **keep** (becomes the new reference), **drop**, or **rerun** (with the reason).
5. If the result settles an assumption in `research.md`, update its status there.

## Runs

| ID | Date | Hypothesis | Change vs reference | Reference | Recall@10 all / new / returning | NDCG@10 all / new / returning | MLflow run | Decision |
|---|---|---|---|---|---|---|---|---|
| E00 | 2026-12-17 | The harness is correct: random scores near zero | Random recommender (seed 42) | none | 0,0009 / 0,0012 / 0,0000 | 0,0003 / 0,0004 / 0,0000 | belum (MLflow belum dipasang); `scripts/run_baselines.py` | |
| E01 | 2026-12-17 | Global popularity from the train window is a fair first bar | Global popularity (jumlah pembeli unik di train bersih) | E00 | 0,0284 / 0,0284 / 0,0285 | 0,0253 / 0,0244 / 0,0289 | belum (MLflow belum dipasang); `scripts/run_baselines.py` | |
| E02 | 2026-12-17 | Category popularity beats global popularity (A3) | Category popularity instead of global (kategori item terbaru di history; tanpa history = E01) | E01 | 0,0932 / 0,0830 / 0,1373 | 0,0623 / 0,0536 / 0,1000 | belum (MLflow belum dipasang); `scripts/run_baselines.py` | |
| E03 | 2026-12-17 | Cart-echo dari kunjungan sebelumnya (cutoff awal sesi pembelian): lebih baik dari E01 untuk pembeli kembali; sama dengan E01 untuk pembeli tanpa history sebelum sesi pembelian (58,9% pembeli test), karena isinya murni popularitas; Recall@10 keseluruhan sedikit di atas 0,24. Menjadi angka pertama yang wajib dikalahkan ranker | Item yang pernah addtocart di kunjungan sebelum sesi pembelian dulu, lalu item yang pernah dilihat, masing-masing dari yang paling baru; sisa slot diisi E01 | E01 | 0,2660 / 0,2318 / 0,4136 | 0,2426 / 0,2176 / 0,3504 | belum (MLflow belum dipasang); `scripts/run_baselines.py` | |
| E03-purchase | 2026-12-17 | Pembanding, bukan untuk dibandingkan dengan model lain: dengan cutoff di waktu pembelian pertama, mengulang keranjang dan view di sesi pembelian sudah hampir menyelesaikan tugas (uji "ulangi history sendiri": Recall@10 0,94). Hanya dicatat sebagai bukti tugas itu terlalu mudah | Aturan yang sama dengan E03, tapi `cutoff="purchase"` | none | 0,9503 / 0,9650 / 0,8869 | 0,9432 / 0,9588 / 0,8758 | belum (MLflow belum dipasang); `scripts/run_baselines.py` | |
| E04 | 2026-12-17 | A2: popularitas terbaru (bergulir per waktu prediksi) lebih baik dari E01, terutama untuk pembeli tanpa history, karena E01 sudah berumur 2 sampai 4 minggu saat test | Popularitas = pembeli unik per item dari event semua visitor dalam N hari sebelum pred_ts (termasuk event visitor lain di jendela evaluasi yang sudah terjadi), urutan seri sama dengan E01; N dipilih di validation: 7 hari (`configs/popularity.yaml`) | E01 | 0,0362 / 0,0337 / 0,0466 | 0,0256 / 0,0237 / 0,0337 | belum (MLflow belum dipasang); `scripts/run_recent_popularity.py` | |
| E05 | 2026-12-17 | E03 dengan isian E04: sama dengan E04 untuk pembeli tanpa history, dan tidak lebih buruk dari E03 untuk pembeli dengan history | Sisa slot E03 diisi E04 (N yang sama), bukan E01 | E03 | 0,2709 / 0,2377 / 0,4143 | 0,2430 / 0,2182 / 0,3497 | belum (MLflow belum dipasang); `scripts/run_recent_popularity.py` | |

## Notes per run

Write a few lines per run only when something needs explaining (a surprise, a bug found, why a rerun).

### Baseline minggu 2 (E00 sampai E03, 2026-12-17)

Angka di tabel Runs adalah jendela **test** (semua / baru / kembali). Pengaturan yang sama untuk semua run:

- Popularitas = jumlah pembeli unik per item di train yang sudah dibersihkan (D3); seri diurutkan dengan jumlah addtocart, lalu view, lalu itemid. Dipakai juga untuk mengisi sisa slot E02 dan E03.
- Model dilatih dari train saja, dievaluasi di validation dan test. Cutoff awal sesi pembelian (jeda 30 menit), kecuali E03-purchase.
- validation: history = train bersih + val bersih, prior = train mentah. test: history = train bersih + val bersih + test, prior = train + val mentah.
- Kategori item dari `load_category_map` (nilai `categoryid` terbaru per item, tanpa melihat waktu prediksi; kategori jarang berubah, tapi ini kebocoran kecil). Keputusan 2026-12-17: dicatat dulu, belum diperbaiki (lihat `DESIGN.md`).
- Dijalankan dengan `python scripts/run_baselines.py` (18 detik). Belum dicatat di MLflow, kolom Decision belum diisi.

Hasil lengkap per segmen, validation:

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| E00 | semua | 1,131 | 0,0000 | 0,0000 |
| E00 | baru | 938 | 0,0000 | 0,0000 |
| E00 | kembali | 193 | 0,0000 | 0,0000 |
| E00 | semua tanpa berat (D3) | 1,090 | 0,0000 | 0,0000 |
| E00 | tanpa history | 706 | 0,0000 | 0,0000 |
| E00 | dengan history | 425 | 0,0000 | 0,0000 |
| E01 | semua | 1,131 | 0,0128 | 0,0125 |
| E01 | baru | 938 | 0,0115 | 0,0107 |
| E01 | kembali | 193 | 0,0192 | 0,0215 |
| E01 | semua tanpa berat (D3) | 1,090 | 0,0131 | 0,0122 |
| E01 | tanpa history | 706 | 0,0132 | 0,0128 |
| E01 | dengan history | 425 | 0,0122 | 0,0121 |
| E02 | semua | 1,131 | 0,0817 | 0,0522 |
| E02 | baru | 938 | 0,0680 | 0,0422 |
| E02 | kembali | 193 | 0,1482 | 0,1012 |
| E02 | semua tanpa berat (D3) | 1,090 | 0,0846 | 0,0538 |
| E02 | tanpa history | 706 | 0,0132 | 0,0128 |
| E02 | dengan history | 425 | 0,1956 | 0,1177 |
| E03 | semua | 1,131 | 0,2459 | 0,2258 |
| E03 | baru | 938 | 0,1993 | 0,1872 |
| E03 | kembali | 193 | 0,4722 | 0,4134 |
| E03 | semua tanpa berat (D3) | 1,090 | 0,2452 | 0,2255 |
| E03 | tanpa history | 706 | 0,0132 | 0,0128 |
| E03 | dengan history | 425 | 0,6324 | 0,5797 |
| E03-purchase | semua | 1,131 | 0,9417 | 0,9404 |
| E03-purchase | baru | 938 | 0,9564 | 0,9551 |
| E03-purchase | kembali | 193 | 0,8702 | 0,8688 |
| E03-purchase | semua tanpa berat (D3) | 1,090 | 0,9577 | 0,9537 |
| E03-purchase | tanpa history | 12 | 0,0000 | 0,0000 |
| E03-purchase | dengan history | 1,119 | 0,9518 | 0,9505 |

Batas atas cart/view-echo (val, cutoff session): rata-rata per pembeli 0,2399, per item 0,2032
Batas atas cart/view-echo (val, cutoff purchase): rata-rata per pembeli 0,9428, per item 0,7063

Hasil lengkap per segmen, test:

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| E00 | semua | 1,057 | 0,0009 | 0,0003 |
| E00 | baru | 858 | 0,0012 | 0,0004 |
| E00 | kembali | 199 | 0,0000 | 0,0000 |
| E00 | semua tanpa berat (D3) | 1,022 | 0,0010 | 0,0003 |
| E00 | tanpa history | 623 | 0,0016 | 0,0005 |
| E00 | dengan history | 434 | 0,0000 | 0,0000 |
| E01 | semua | 1,057 | 0,0284 | 0,0253 |
| E01 | baru | 858 | 0,0284 | 0,0244 |
| E01 | kembali | 199 | 0,0285 | 0,0289 |
| E01 | semua tanpa berat (D3) | 1,022 | 0,0284 | 0,0242 |
| E01 | tanpa history | 623 | 0,0238 | 0,0196 |
| E01 | dengan history | 434 | 0,0351 | 0,0334 |
| E02 | semua | 1,057 | 0,0932 | 0,0623 |
| E02 | baru | 858 | 0,0830 | 0,0536 |
| E02 | kembali | 199 | 0,1373 | 0,1000 |
| E02 | semua tanpa berat (D3) | 1,022 | 0,0958 | 0,0640 |
| E02 | tanpa history | 623 | 0,0238 | 0,0196 |
| E02 | dengan history | 434 | 0,1928 | 0,1237 |
| E03 | semua | 1,057 | 0,2660 | 0,2426 |
| E03 | baru | 858 | 0,2318 | 0,2176 |
| E03 | kembali | 199 | 0,4136 | 0,3504 |
| E03 | semua tanpa berat (D3) | 1,022 | 0,2686 | 0,2452 |
| E03 | tanpa history | 623 | 0,0238 | 0,0196 |
| E03 | dengan history | 434 | 0,6137 | 0,5626 |
| E03-purchase | semua | 1,057 | 0,9503 | 0,9432 |
| E03-purchase | baru | 858 | 0,9650 | 0,9588 |
| E03-purchase | kembali | 199 | 0,8869 | 0,8758 |
| E03-purchase | semua tanpa berat (D3) | 1,022 | 0,9681 | 0,9576 |
| E03-purchase | tanpa history | 8 | 0,0000 | 0,0000 |
| E03-purchase | dengan history | 1,049 | 0,9575 | 0,9504 |

Batas atas cart/view-echo (test, cutoff session): rata-rata per pembeli 0,2531, per item 0,2266
Batas atas cart/view-echo (test, cutoff purchase): rata-rata per pembeli 0,9475, per item 0,7526

Bacaan:

- E00 hampir 0 di kedua jendela, jadi harness tidak memberi skor gratis (AC2).
- E01 sangat rendah (Recall@10 test 0,0284, val 0,0128). Popularitas train sudah berumur 2 sampai 4 minggu saat test; A2 (popularitas terbaru) layak diuji di validation.
- E02 jauh di atas E01 untuk pembeli dengan history (test 0,1928 vs 0,0351; val 0,1956 vs 0,0122) dan identik untuk pembeli tanpa history, sesuai desainnya. Ini mendukung A3; status A3 di `research.md` diubah menjadi didukung (2026-12-17).
- **Hipotesis E03 terpenuhi.** Di segmen "tanpa history", E03 identik dengan E01 (test 0,0238 / 0,0196; val 0,0132 / 0,0128). Untuk pembeli kembali, E03 jauh di atas E01 (test 0,4136 vs 0,0285). Recall@10 keseluruhan test 0,2660, sedikit di atas 0,24.
- Batas atas cart/view-echo dihitung atas semua pembeli. E03 keseluruhan sedikit melewatinya (0,2660 vs 0,2531 di test), karena isian popularitas menambah sedikit hit.
- E03 adalah angka yang wajib dikalahkan ranker. Ruang terbesar ada di segmen "tanpa history" (623 pembeli test), di mana semua baseline saat ini hanya mencapai 0,0238.

### E00

### E01

### E02

### E03

Dijalankan dengan cutoff utama (`cutoff="session"`, awal sesi yang berisi pembelian pertama; `DESIGN.md`, `session-gap.md`). Laporkan juga porsi item yang dibeli yang sudah ada di keranjang atau view pembeli sebelum awal sesi pembelian: itu batas atas cart-echo.

Hasil run: lihat bagian "Baseline minggu 2" di atas. Batas atas (item yang dibeli yang sudah ada di addtocart/view sebelum awal sesi): test 0,2531 per pembeli, 0,2266 per item; val 0,2399 dan 0,2032.

Angka acuan dari uji "ulangi history sendiri" tanpa isian popularitas (2026-12-17, belum dicatat sebagai run): Recall@10 semua 0,2416, baru 0,2093, kembali 0,3810, tanpa visitor berat 0,2444, tanpa history 0 (623 pembeli), dengan history 0,5885 (434 pembeli).

Bagian hipotesis "sama dengan E01 untuk pembeli tanpa history" diuji lewat segmen harness "tanpa history": angka E03 dan E01 di segmen itu harus identik. Bagian "lebih baik dari E01" paling jelas terlihat di segmen "dengan history".

### E04 dan E05 (uji A2)

Ditulis sebelum run (2026-12-17):

- Data: untuk tiap pembeli, event semua visitor dengan `pred_ts - N hari <= timestamp < pred_ts`. Sumbernya sama dengan history harness: validation = train bersih + val bersih; test = train bersih + val bersih + test. Tidak ada event pada atau sesudah pred_ts yang dipakai (dites di `tests/test_recent.py`). Ini mengubah aturan lama "sinyal visitor lain hanya dari train atau train + val"; lihat `DESIGN.md`.
- Grid N: 1, 3, 7, 14, 30 hari, dan tanpa batas (semua event sebelum pred_ts).
- Aturan pilih: N dengan Recall@10 tertinggi di validation untuk semua pembeli; seri dipecah dengan NDCG@10. Test dijalankan **sekali** dengan N terpilih. E05 memakai N yang sama, tanpa pemilihan ulang.
- A2 di `research.md` diubah hanya bila E04 lebih baik dari E01 di validation dan test, untuk semua pembeli dan segmen tanpa history.

Hasil (2026-12-17). Grid di validation (`python scripts/run_recent_popularity.py val`, 86 detik):

| N | Recall@10 semua | NDCG@10 semua | Recall@10 tanpa history | Recall@10 dengan history |
|---|---|---|---|---|
| E01 (statis) | 0,0128 | 0,0125 | 0,0132 | 0,0122 |
| 1 hari | 0,0354 | 0,0235 | 0,0391 | 0,0291 |
| 3 hari | 0,0449 | 0,0285 | 0,0504 | 0,0359 |
| **7 hari** | **0,0455** | 0,0241 | 0,0499 | 0,0383 |
| 14 hari | 0,0393 | 0,0228 | 0,0425 | 0,0341 |
| 30 hari | 0,0339 | 0,0213 | 0,0386 | 0,0259 |
| tanpa batas | 0,0155 | 0,0133 | 0,0174 | 0,0122 |

N terpilih menurut aturan: 7 hari. Selisihnya dengan 3 hari sangat tipis (Recall@10 0,0455 vs 0,0449), sementara NDCG@10 3 hari lebih tinggi (0,0285 vs 0,0241). Aturan tetap diikuti.

Test, dijalankan sekali dengan N = 7 (`python scripts/run_recent_popularity.py test`, 22 detik):

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| E01 | semua | 1,057 | 0,0284 | 0,0253 |
| E01 | baru | 858 | 0,0284 | 0,0244 |
| E01 | kembali | 199 | 0,0285 | 0,0289 |
| E01 | semua tanpa berat (D3) | 1,022 | 0,0284 | 0,0242 |
| E01 | tanpa history | 623 | 0,0238 | 0,0196 |
| E01 | dengan history | 434 | 0,0351 | 0,0334 |
| E04 (7 hari) | semua | 1,057 | 0,0362 | 0,0256 |
| E04 (7 hari) | baru | 858 | 0,0337 | 0,0237 |
| E04 (7 hari) | kembali | 199 | 0,0466 | 0,0337 |
| E04 (7 hari) | semua tanpa berat (D3) | 1,022 | 0,0350 | 0,0239 |
| E04 (7 hari) | tanpa history | 623 | 0,0300 | 0,0198 |
| E04 (7 hari) | dengan history | 434 | 0,0449 | 0,0339 |
| E03 | semua | 1,057 | 0,2660 | 0,2426 |
| E03 | baru | 858 | 0,2318 | 0,2176 |
| E03 | kembali | 199 | 0,4136 | 0,3504 |
| E03 | semua tanpa berat (D3) | 1,022 | 0,2686 | 0,2452 |
| E03 | tanpa history | 623 | 0,0238 | 0,0196 |
| E03 | dengan history | 434 | 0,6137 | 0,5626 |
| E05 (7 hari) | semua | 1,057 | 0,2709 | 0,2430 |
| E05 (7 hari) | baru | 858 | 0,2377 | 0,2182 |
| E05 (7 hari) | kembali | 199 | 0,4143 | 0,3497 |
| E05 (7 hari) | semua tanpa berat (D3) | 1,022 | 0,2729 | 0,2451 |
| E05 (7 hari) | tanpa history | 623 | 0,0300 | 0,0198 |
| E05 (7 hari) | dengan history | 434 | 0,6167 | 0,5633 |

Selisih berpasangan E04 − E01 per pembeli, bootstrap 5.000 kali (seed 42), selang 95%:

| Jendela | Segmen | Metrik | Selisih | Selang 95% | Pembeli menang / kalah |
|---|---|---|---|---|---|
| val | semua | Recall@10 | +0,0327 | [+0,0219, +0,0436] | 47 / 11 |
| val | semua | NDCG@10 | +0,0115 | [+0,0050, +0,0184] | 47 / 25 |
| val | tanpa history | Recall@10 | +0,0367 | [+0,0231, +0,0516] | 30 / 6 |
| test | semua | Recall@10 | +0,0077 | [−0,0000, +0,0159] | 28 / 9 |
| test | semua | NDCG@10 | +0,0003 | [−0,0037, +0,0043] | 28 / 22 |
| test | tanpa history | Recall@10 | +0,0062 | [−0,0034, +0,0163] | 11 / 4 |
| test | tanpa history | NDCG@10 | +0,0002 | [−0,0049, +0,0045] | 11 / 9 |

Bacaan:

- Validation: popularitas terbaru jelas lebih baik dari E01 (Recall@10 3,5 kali lipat). Tapi N juga dipilih di validation, jadi angka ini optimis.
- Test: Recall@10 naik dari 0,0284 ke 0,0362 dan arah kemenangannya konsisten (28 lawan 9 pembeli), tapi selang 95% menyentuh nol, dan NDCG@10 tidak berubah. Item populer terbaru masuk top-10, tapi tidak di posisi atas.
- **A2 belum diubah statusnya** (tetap open): bukti di test belum jelas menurut aturan di atas.
- **Keputusan 2026-12-17:** E05 menjadi acuan baru (menggantikan E03) untuk run berikutnya, karena tidak pernah lebih buruk dari E03 dan sedikit lebih baik untuk pembeli tanpa history. A2 tetap open. Kolom Decision di tabel Runs diisi pemilik proyek.
- E05 hampir sama dengan E03 (Recall@10 0,2709 vs 0,2660). Kenaikannya hanya dari segmen tanpa history (0,0300 vs 0,0238), dan pembeli dengan history tidak turun (0,6167 vs 0,6137). Hipotesis E05 terpenuhi, tapi efeknya kecil.
- Uji signifikansi memakai bootstrap berpasangan dengan numpy; sejak 2026-12-17 ini cara baku di `DESIGN.md` (Wilcoxon tidak dipakai, scipy tidak dipasang).

### Metrik tambahan E00 sampai E05 (test, 2026-12-17)

`python scripts/run_extra_metrics.py` (97 detik). Pengaturan data sama dengan run E00 sampai E05; E04 dan E05 memakai N = 7 hari dari `configs/popularity.yaml`. Definisi metrik di `DESIGN.md` (Also reported). Tabel di bawah dibuat sebelum pilihan katalog, batas head, dan N diputuskan, jadi semua opsi dihitung berdampingan. **Keputusan 2026-12-17:** coverage dilaporkan atas kedua katalog, dengan item train (212.665) sebagai angka utama; batas head long-tail 50% (2.395 item); candidate recall memakai N = 200. Nilai head dan N ada di `configs/eval.yaml`; `scripts/run_extra_metrics.py` sekarang hanya menghitung pilihan itu (hasilnya sama dengan kolom yang bersangkutan di bawah).

Akurasi per segmen (K = 10):

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| E00 | semua | 1,057 | 0,0009 | 0,0003 | 0,0001 |
| E00 | baru | 858 | 0,0012 | 0,0004 | 0,0002 |
| E00 | kembali | 199 | 0,0000 | 0,0000 | 0,0000 |
| E00 | semua tanpa berat (D3) | 1,022 | 0,0010 | 0,0003 | 0,0001 |
| E00 | tanpa history | 623 | 0,0016 | 0,0005 | 0,0002 |
| E00 | dengan history | 434 | 0,0000 | 0,0000 | 0,0000 |
| E01 | semua | 1,057 | 0,0284 | 0,0253 | 0,0195 |
| E01 | baru | 858 | 0,0284 | 0,0244 | 0,0191 |
| E01 | kembali | 199 | 0,0285 | 0,0289 | 0,0212 |
| E01 | semua tanpa berat (D3) | 1,022 | 0,0284 | 0,0242 | 0,0193 |
| E01 | tanpa history | 623 | 0,0238 | 0,0196 | 0,0153 |
| E01 | dengan history | 434 | 0,0351 | 0,0334 | 0,0255 |
| E02 | semua | 1,057 | 0,0932 | 0,0623 | 0,0483 |
| E02 | baru | 858 | 0,0830 | 0,0536 | 0,0401 |
| E02 | kembali | 199 | 0,1373 | 0,1000 | 0,0836 |
| E02 | semua tanpa berat (D3) | 1,022 | 0,0958 | 0,0640 | 0,0498 |
| E02 | tanpa history | 623 | 0,0238 | 0,0196 | 0,0153 |
| E02 | dengan history | 434 | 0,1928 | 0,1237 | 0,0955 |
| E03 | semua | 1,057 | 0,2660 | 0,2426 | 0,2270 |
| E03 | baru | 858 | 0,2318 | 0,2176 | 0,2063 |
| E03 | kembali | 199 | 0,4136 | 0,3504 | 0,3165 |
| E03 | semua tanpa berat (D3) | 1,022 | 0,2686 | 0,2452 | 0,2305 |
| E03 | tanpa history | 623 | 0,0238 | 0,0196 | 0,0153 |
| E03 | dengan history | 434 | 0,6137 | 0,5626 | 0,5309 |
| E04 | semua | 1,057 | 0,0362 | 0,0256 | 0,0171 |
| E04 | baru | 858 | 0,0337 | 0,0237 | 0,0162 |
| E04 | kembali | 199 | 0,0466 | 0,0337 | 0,0208 |
| E04 | semua tanpa berat (D3) | 1,022 | 0,0350 | 0,0239 | 0,0165 |
| E04 | tanpa history | 623 | 0,0300 | 0,0198 | 0,0138 |
| E04 | dengan history | 434 | 0,0449 | 0,0339 | 0,0217 |
| E05 | semua | 1,057 | 0,2709 | 0,2430 | 0,2258 |
| E05 | baru | 858 | 0,2377 | 0,2182 | 0,2050 |
| E05 | kembali | 199 | 0,4143 | 0,3497 | 0,3153 |
| E05 | semua tanpa berat (D3) | 1,022 | 0,2729 | 0,2451 | 0,2291 |
| E05 | tanpa history | 623 | 0,0300 | 0,0198 | 0,0138 |
| E05 | dengan history | 434 | 0,6167 | 0,5633 | 0,5300 |

Coverage@10 dan long-tail share@10. Kolom "Item unik" = jumlah item berbeda di semua daftar top-10 segmen itu:

| Run | Segmen | Item unik | Coverage: item train | Coverage: item dibeli di train | Long-tail (head 20%) | Long-tail (head 50%) | Long-tail (head 80%) |
|---|---|---|---|---|---|---|---|
| E00 | semua | 10,316 | 0,0485 | 0,0511 | 0,9985 | 0,9878 | 0,9667 |
| E00 | tanpa history | 6,135 | 0,0288 | 0,0293 | 0,9986 | 0,9892 | 0,9687 |
| E00 | dengan history | 4,295 | 0,0202 | 0,0227 | 0,9984 | 0,9857 | 0,9638 |
| E01 | semua | 10 | 0,0000 | 0,0010 | 0,0000 | 0,0000 | 0,0000 |
| E01 | tanpa history | 10 | 0,0000 | 0,0010 | 0,0000 | 0,0000 | 0,0000 |
| E01 | dengan history | 10 | 0,0000 | 0,0010 | 0,0000 | 0,0000 | 0,0000 |
| E02 | semua | 2,037 | 0,0096 | 0,1683 | 0,2816 | 0,1410 | 0,0686 |
| E02 | tanpa history | 10 | 0,0000 | 0,0010 | 0,0000 | 0,0000 | 0,0000 |
| E02 | dengan history | 2,037 | 0,0096 | 0,1683 | 0,6857 | 0,3433 | 0,1671 |
| E03 | semua | 1,466 | 0,0064 | 0,0579 | 0,1373 | 0,1197 | 0,1005 |
| E03 | tanpa history | 10 | 0,0000 | 0,0010 | 0,0000 | 0,0000 | 0,0000 |
| E03 | dengan history | 1,466 | 0,0064 | 0,0579 | 0,3343 | 0,2915 | 0,2447 |
| E04 | semua | 43 | 0,0002 | 0,0029 | 0,2773 | 0,1735 | 0,1143 |
| E04 | tanpa history | 42 | 0,0002 | 0,0029 | 0,2775 | 0,1751 | 0,1148 |
| E04 | dengan history | 43 | 0,0002 | 0,0029 | 0,2770 | 0,1712 | 0,1136 |
| E05 | semua | 1,469 | 0,0065 | 0,0578 | 0,3649 | 0,2597 | 0,1896 |
| E05 | tanpa history | 42 | 0,0002 | 0,0029 | 0,2775 | 0,1751 | 0,1148 |
| E05 | dengan history | 1,466 | 0,0064 | 0,0576 | 0,4903 | 0,3811 | 0,2970 |

Candidate recall@N:

| Run | Segmen | N = 50 | N = 100 | N = 200 | N = 500 |
|---|---|---|---|---|---|
| E00 | semua | 0,0000 | 0,0009 | 0,0002 | 0,0017 |
| E00 | tanpa history | 0,0000 | 0,0000 | 0,0004 | 0,0008 |
| E00 | dengan history | 0,0000 | 0,0023 | 0,0000 | 0,0030 |
| E01 | semua | 0,0523 | 0,0711 | 0,0902 | 0,1341 |
| E01 | tanpa history | 0,0485 | 0,0676 | 0,0849 | 0,1225 |
| E01 | dengan history | 0,0579 | 0,0762 | 0,0979 | 0,1507 |
| E02 | semua | 0,1776 | 0,2151 | 0,2544 | 0,3038 |
| E02 | tanpa history | 0,0485 | 0,0676 | 0,0849 | 0,1225 |
| E02 | dengan history | 0,3630 | 0,4269 | 0,4977 | 0,5640 |
| E03 | semua | 0,2902 | 0,3066 | 0,3189 | 0,3512 |
| E03 | tanpa history | 0,0485 | 0,0676 | 0,0849 | 0,1225 |
| E03 | dengan history | 0,6371 | 0,6497 | 0,6549 | 0,6794 |
| E04 | semua | 0,0635 | 0,0832 | 0,1177 | 0,1693 |
| E04 | tanpa history | 0,0472 | 0,0673 | 0,1049 | 0,1577 |
| E04 | dengan history | 0,0870 | 0,1059 | 0,1361 | 0,1859 |
| E05 | semua | 0,2941 | 0,3093 | 0,3357 | 0,3751 |
| E05 | tanpa history | 0,0472 | 0,0673 | 0,1049 | 0,1577 |
| E05 | dengan history | 0,6485 | 0,6566 | 0,6670 | 0,6872 |

Bacaan:

- MAP@10 mengikuti urutan Recall@10 dan NDCG@10. Satu pengecualian: E04 lebih rendah dari E01 pada MAP@10 (0,0171 vs 0,0195), meski Recall@10-nya lebih tinggi. Item populer terbaru masuk top-10, tapi di posisi bawah; ini sejalan dengan NDCG@10 E04 yang tidak naik.
- Coverage semua baseline sangat kecil terhadap katalog train (paling tinggi E02, 0,96% atau 2.037 item). E01 hanya 10 item untuk semua pembeli, dan E04 43 item. Katalog "item dibeli di train" memberi angka lebih terbaca, tapi tidak menghitung item yang hanya dilihat. Itu sebabnya E03 (1.466 item, banyak dari history pembeli) lebih rendah dari E02 di kolom itu.
- Long-tail share sangat bergantung pada batas head: E02 untuk pembeli dengan history 0,69 dengan head 20%, tapi 0,17 dengan head 80%. Urutan antar run kurang lebih stabil di ketiga batas. E00 hampir 1 di semua batas.
- Candidate recall@N: untuk 623 pembeli tanpa history, semua sumber yang ada masih rendah. Paling tinggi E04/E05 dengan 0,1577 pada N = 500, jadi ranker di atas sumber-sumber ini tidak bisa melampaui angka itu untuk segmen tersebut. Untuk pembeli dengan history, E05 sudah 0,6485 pada N = 50 dan hanya naik ke 0,6872 pada N = 500.
- E00 pada candidate recall tidak naik searah dengan N, karena setiap N memakai sampel acak baru. Angkanya tetap hampir 0, sesuai harapan.

### E03-purchase

Sama dengan E03, tapi `cutoff="purchase"`. Angka acuan dari uji yang sama: Recall@10 semua 0,9391. Hasil run: test 0,9503, val 0,9417. Batas atas dengan cutoff ini: test 0,9475 per pembeli, 0,7526 per item. Tidak masuk tabel hasil dan tidak dipakai untuk memilih model.

## Planned ablations (week 6)

Run after the first full ranker works. Each removes one part and measures the drop.

| Ablation | Removes | Shows |
|---|---|---|
| no-popularity | popularity candidates and features | contribution of popularity |
| no-category | category candidates and features | contribution of category signals |
| no-itemknn | item-kNN candidates and scores | contribution of item-to-item signals (A4) |
| no-mf | ALS and BPR candidates | contribution of matrix factorisation |
| no-view-features | features built from views and add-to-carts | value of non-purchase events (A4) |

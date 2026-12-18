# Experiment log

One change per experiment. Every run uses the same harness and split (`DESIGN.md`, Evaluation standard). Write the hypothesis before running, and the decision right after.

## How to add a row

1. Pick the next ID (E00, E01, ...).
2. Write the hypothesis and the single change compared with the reference run.
3. Run, log to MLflow, copy the numbers and the run id here. **Keputusan 2026-12-17:** MLflow belum dipasang; dipasang nanti saat eksperimen mulai banyak. Sampai saat itu, angka dicatat di dokumen ini dan skrip run (mis. `scripts/run_baselines.py`) ditulis di kolom MLflow run supaya bisa diulang. **Keputusan F1 sampai F7, 2026-12-17:** MLflow dipasang sebagai opsi (`--mlflow`; `setup.md`, bagian MLflow). Hanya E07 dan E08 test yang dijalankan ulang dengan pencatatan (2026-12-18); E00 sampai E06 tetap hanya di dokumen ini. Run id di kolom MLflow run adalah run induk (parameter, config, `output.md`); metriknya ada di run anak per model, dan booster E08 di run anak E08 sebagai `model/e08_booster.txt`. Semuanya di server lokal (`./mlruns/`, tidak masuk git), eksperimen `retail-two-stage-recsys`.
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
| E06 | 2026-12-17 | Co-visitation (item yang dilihat bersama dalam satu sesi oleh visitor lain) menaikkan candidate recall@200 pembeli dengan history di atas E05 (test 0,6670). Untuk pembeli tanpa history tidak berubah (0,1049), karena mereka tidak punya item awal | Kandidat co-visitation dari 5 item terbaru di history pembeli, lalu isian E04; terpilih: skor mentah, bobot seragam | E05 | 0,0716 / 0,0620 / 0,1132 | 0,0441 / 0,0385 / 0,0680 | belum (MLflow belum dipasang); `scripts/run_covisit.py` || drop sebagai model tunggal; dipakai sebagai sumber kandidat di E07-first (diputuskan 2026-12-17) |
| E07 | 2026-12-17 | Menggabungkan echo E05 dan co-visitation: Recall@10 tidak lebih rendah dari E05 dan candidate recall@200 lebih tinggi | Echo E05 + co-visitation, dua cara gabung dihitung berdampingan ("first" dan "interleave"), lalu isian E04. Angka di kolom ini: "first" (interleave: 0,2722 / 0,2426 / 0,4002 dan 0,2387 / 0,2168 / 0,3331) | E05 | 0,2772 / 0,2444 / 0,4186 | 0,2457 / 0,2211 / 0,3516 | `b59f63cd1ea2451ba7f5eeb90ef835f2` (test, `scripts/run_covisit.py test --mlflow`, 2026-12-18; angka sama) || keep: E07-first menjadi acuan baru, cara gabung "first"; interleave tidak dipakai (diputuskan 2026-12-17) |
| E08 | 2026-12-17 | Ranker di atas 200 kandidat E07-first menaikkan NDCG@10 dan Recall@10 test di atas E07-first (bootstrap, selang 95% di atas nol), tanpa menurunkan Recall@10 pembeli dengan history. Kenaikan terbatas: batas atas Recall@10 = candidate recall@200 (val 0,3413; test 0,3540), dan di val hanya 84 pembeli punya item benar di top-200 tapi tidak di top-10 | Urutan E07-first diganti skor LightGBM LambdaRank, hanya untuk pembeli dengan history (putaran kedua; 4 jendela, learning rate 0,02, 388 ronde); label dari beberapa jendela 14 hari di akhir train, pemilihan di validation, kategori per waktu (keputusan R1 sampai R5 2026-12-17, `DESIGN.md`, Rancangan ranker) | E07-first | 0,2815 / 0,2465 / 0,4326 | 0,2524 / 0,2238 / 0,3754 | `bb08cc14db3a49a9be14e26af6ddf0d0` (test, `scripts/run_ranker.py test --mlflow`, 2026-12-18; angka sama, booster di run anak E08) || tidak dipakai sebagai model utama (R4 gagal di Recall@10); disimpan sebagai reranker opsional untuk pembeli dengan history (diputuskan 2026-12-17) |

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

### E06 dan E07 (co-visitation)

Ditulis sebelum run (2026-12-17):

- **Batasan yang sudah diketahui:** 623 pembeli test tanpa history tidak punya event sebelum sesi pembeliannya, jadi co-visitation tidak punya item awal untuk mereka. Hasil mereka sama dengan isian E04, dan sumber ini tidak bisa menaikkan candidate recall segmen itu.
- **Data tabel co-visitation:** event semua visitor sebelum jendela evaluasi. Validation memakai train bersih; test memakai train bersih + val bersih. Sesi dipisah dengan `session_gap_minutes` (30). Tabel dibangun sekali, tidak bergulir.
- **Grid di validation (E06):** skor mentah atau cosine × bobot event seragam atau bobot intent (view 1, addtocart 3, transaction 5).
- **Tetap, tidak dipilih:** 5 seed (item terbaru, bobot 1/r), 100 tetangga per item, 30 item terakhir per sesi.
- **Aturan pilih:** candidate recall@200 (`candidate_n`) tertinggi di validation untuk semua pembeli; seri dipecah dengan Recall@10. Parameter terpilih disimpan di `configs/covisit.yaml`. Test dijalankan sekali.
- **E07:** dua cara gabung (echo dulu lalu co-visitation, atau bergantian) dihitung berdampingan di validation dan test. Cara gabung **tidak** dipilih di sini; itu keputusan pemilik proyek.
- **Perbandingan dengan E05:** bootstrap berpasangan per pembeli (`evaluation/compare.py`) untuk Recall@10, NDCG@10, dan candidate recall@200.

Hasil (2026-12-17). Grid E06 di validation (`python scripts/run_covisit.py val`, 153 detik):

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 | Candidate recall@200 |
|---|---|---|---|---|---|---|
| E06 (mentah, seragam) | semua | 1,131 | 0,0766 | 0,0413 | 0,0286 | 0,1940 |
| E06 (mentah, seragam) | dengan history | 425 | 0,1210 | 0,0678 | 0,0476 | 0,3150 |
| E06 (mentah, intent) | semua | 1,131 | 0,0743 | 0,0409 | 0,0289 | 0,1929 |
| E06 (mentah, intent) | dengan history | 425 | 0,1148 | 0,0666 | 0,0484 | 0,3119 |
| E06 (cosine, seragam) | semua | 1,131 | 0,0700 | 0,0366 | 0,0246 | 0,1895 |
| E06 (cosine, seragam) | dengan history | 425 | 0,1033 | 0,0552 | 0,0369 | 0,3029 |
| E06 (cosine, intent) | semua | 1,131 | 0,0674 | 0,0358 | 0,0248 | 0,1893 |
| E06 (cosine, intent) | dengan history | 425 | 0,0964 | 0,0532 | 0,0375 | 0,3025 |

Terpilih menurut aturan: skor mentah, bobot seragam (`configs/covisit.yaml`: `cosine: 0`, `intent_weights: 0`). Selisih antar varian kecil (candidate recall@200 semua 0,1893 sampai 0,1940). Normalisasi cosine dan bobot intent sama-sama sedikit menurunkan hasil.

E05 sampai E07 di validation dengan parameter terpilih (tabel co-visitation dari train bersih, 105.032 item punya tetangga):

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 | Candidate recall@200 |
|---|---|---|---|---|---|---|
| E05 | semua | 1,131 | 0,2704 | 0,2343 | 0,2177 | 0,3261 |
| E05 | baru | 938 | 0,2283 | 0,1973 | 0,1838 | 0,2856 |
| E05 | kembali | 193 | 0,4748 | 0,4141 | 0,3825 | 0,5226 |
| E05 | semua tanpa berat (D3) | 1,090 | 0,2698 | 0,2343 | 0,2184 | 0,3247 |
| E05 | tanpa history | 706 | 0,0499 | 0,0254 | 0,0172 | 0,1212 |
| E05 | dengan history | 425 | 0,6367 | 0,5815 | 0,5508 | 0,6663 |
| E06 | semua | 1,131 | 0,0766 | 0,0413 | 0,0286 | 0,1940 |
| E06 | baru | 938 | 0,0660 | 0,0351 | 0,0243 | 0,1700 |
| E06 | kembali | 193 | 0,1282 | 0,0717 | 0,0494 | 0,3109 |
| E06 | semua tanpa berat (D3) | 1,090 | 0,0759 | 0,0408 | 0,0284 | 0,1951 |
| E06 | tanpa history | 706 | 0,0499 | 0,0254 | 0,0172 | 0,1212 |
| E06 | dengan history | 425 | 0,1210 | 0,0678 | 0,0476 | 0,3150 |
| E07-first | semua | 1,131 | 0,2757 | 0,2370 | 0,2196 | 0,3413 |
| E07-first | baru | 938 | 0,2347 | 0,2010 | 0,1865 | 0,2989 |
| E07-first | kembali | 193 | 0,4748 | 0,4119 | 0,3807 | 0,5474 |
| E07-first | semua tanpa berat (D3) | 1,090 | 0,2753 | 0,2370 | 0,2204 | 0,3397 |
| E07-first | tanpa history | 706 | 0,0499 | 0,0254 | 0,0172 | 0,1212 |
| E07-first | dengan history | 425 | 0,6508 | 0,5884 | 0,5560 | 0,7069 |
| E07-interleave | semua | 1,131 | 0,2706 | 0,2288 | 0,2092 | 0,3417 |
| E07-interleave | baru | 938 | 0,2327 | 0,1948 | 0,1780 | 0,2989 |
| E07-interleave | kembali | 193 | 0,4545 | 0,3943 | 0,3609 | 0,5499 |
| E07-interleave | semua tanpa berat (D3) | 1,090 | 0,2699 | 0,2294 | 0,2108 | 0,3401 |
| E07-interleave | tanpa history | 706 | 0,0499 | 0,0254 | 0,0172 | 0,1212 |
| E07-interleave | dengan history | 425 | 0,6372 | 0,5668 | 0,5282 | 0,7080 |

Selisih berpasangan terhadap E05 (bootstrap, selang 95%):

| Run | Segmen | Metrik | Selisih | Selang 95% | Menang / kalah |
|---|---|---|---|---|---|
| E06 | semua | recall@10 | -0,1938 | [-0,2181, -0,1702] | 10 / 248 |
| E06 | semua | ndcg@10 | -0,1930 | [-0,2154, -0,1705] | 16 / 282 |
| E06 | semua | recall@200 | -0,1320 | [-0,1549, -0,1102] | 26 / 186 |
| E06 | dengan history | recall@10 | -0,5157 | [-0,5646, -0,4645] | 10 / 248 |
| E06 | dengan history | ndcg@10 | -0,5137 | [-0,5591, -0,4664] | 16 / 282 |
| E06 | dengan history | recall@200 | -0,3514 | [-0,4020, -0,2998] | 26 / 186 |
| E07-first | semua | recall@10 | 0,0053 | [-0,0001, 0,0115] | 11 / 6 |
| E07-first | semua | ndcg@10 | 0,0026 | [-0,0001, 0,0057] | 11 / 6 |
| E07-first | semua | recall@200 | 0,0153 | [0,0075, 0,0235] | 30 / 7 |
| E07-first | dengan history | recall@10 | 0,0141 | [0,0000, 0,0298] | 11 / 6 |
| E07-first | dengan history | ndcg@10 | 0,0069 | [-0,0003, 0,0153] | 11 / 6 |
| E07-first | dengan history | recall@200 | 0,0406 | [0,0206, 0,0629] | 30 / 7 |
| E07-interleave | semua | recall@10 | 0,0002 | [-0,0066, 0,0073] | 13 / 17 |
| E07-interleave | semua | ndcg@10 | -0,0055 | [-0,0091, -0,0017] | 16 / 89 |
| E07-interleave | semua | recall@200 | 0,0157 | [0,0079, 0,0239] | 33 / 8 |
| E07-interleave | dengan history | recall@10 | 0,0005 | [-0,0180, 0,0193] | 13 / 17 |
| E07-interleave | dengan history | ndcg@10 | -0,0147 | [-0,0243, -0,0044] | 16 / 89 |
| E07-interleave | dengan history | recall@200 | 0,0417 | [0,0218, 0,0639] | 33 / 8 |

Test, dijalankan sekali (`python scripts/run_covisit.py test`, 71 detik; tabel dari train bersih + val bersih, 110.976 item punya tetangga):

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 | Candidate recall@200 |
|---|---|---|---|---|---|---|
| E05 | semua | 1,057 | 0,2709 | 0,2430 | 0,2258 | 0,3357 |
| E05 | baru | 858 | 0,2377 | 0,2182 | 0,2050 | 0,2966 |
| E05 | kembali | 199 | 0,4143 | 0,3497 | 0,3153 | 0,5039 |
| E05 | semua tanpa berat (D3) | 1,022 | 0,2729 | 0,2451 | 0,2291 | 0,3373 |
| E05 | tanpa history | 623 | 0,0300 | 0,0198 | 0,0138 | 0,1049 |
| E05 | dengan history | 434 | 0,6167 | 0,5633 | 0,5300 | 0,6670 |
| E06 | semua | 1,057 | 0,0716 | 0,0441 | 0,0313 | 0,1926 |
| E06 | baru | 858 | 0,0620 | 0,0385 | 0,0272 | 0,1669 |
| E06 | kembali | 199 | 0,1132 | 0,0680 | 0,0491 | 0,3037 |
| E06 | semua tanpa berat (D3) | 1,022 | 0,0728 | 0,0444 | 0,0319 | 0,1938 |
| E06 | tanpa history | 623 | 0,0300 | 0,0198 | 0,0138 | 0,1049 |
| E06 | dengan history | 434 | 0,1313 | 0,0789 | 0,0564 | 0,3187 |
| E07-first | semua | 1,057 | 0,2772 | 0,2457 | 0,2276 | 0,3540 |
| E07-first | baru | 858 | 0,2444 | 0,2211 | 0,2070 | 0,3103 |
| E07-first | kembali | 199 | 0,4186 | 0,3516 | 0,3165 | 0,5428 |
| E07-first | semua tanpa berat (D3) | 1,022 | 0,2797 | 0,2480 | 0,2310 | 0,3559 |
| E07-first | tanpa history | 623 | 0,0300 | 0,0198 | 0,0138 | 0,1049 |
| E07-first | dengan history | 434 | 0,6320 | 0,5699 | 0,5346 | 0,7117 |
| E07-interleave | semua | 1,057 | 0,2722 | 0,2387 | 0,2191 | 0,3544 |
| E07-interleave | baru | 858 | 0,2426 | 0,2168 | 0,2009 | 0,3103 |
| E07-interleave | kembali | 199 | 0,4002 | 0,3331 | 0,2977 | 0,5445 |
| E07-interleave | semua tanpa berat (D3) | 1,022 | 0,2753 | 0,2419 | 0,2236 | 0,3557 |
| E07-interleave | tanpa history | 623 | 0,0300 | 0,0198 | 0,0138 | 0,1049 |
| E07-interleave | dengan history | 434 | 0,6199 | 0,5528 | 0,5139 | 0,7125 |

Selisih berpasangan terhadap E05 (bootstrap, selang 95%):

| Run | Segmen | Metrik | Selisih | Selang 95% | Menang / kalah |
|---|---|---|---|---|---|
| E06 | semua | recall@10 | -0,1993 | [-0,2251, -0,1744] | 16 / 246 |
| E06 | semua | ndcg@10 | -0,1989 | [-0,2230, -0,1754] | 31 / 276 |
| E06 | semua | recall@200 | -0,1430 | [-0,1665, -0,1198] | 35 / 200 |
| E06 | dengan history | recall@10 | -0,4854 | [-0,5363, -0,4332] | 16 / 246 |
| E06 | dengan history | ndcg@10 | -0,4844 | [-0,5305, -0,4366] | 31 / 276 |
| E06 | dengan history | recall@200 | -0,3483 | [-0,4003, -0,2944] | 35 / 200 |
| E07-first | semua | recall@10 | 0,0063 | [0,0002, 0,0132] | 14 / 9 |
| E07-first | semua | ndcg@10 | 0,0027 | [0,0001, 0,0058] | 18 / 9 |
| E07-first | semua | recall@200 | 0,0184 | [0,0098, 0,0278] | 34 / 13 |
| E07-first | dengan history | recall@10 | 0,0153 | [0,0001, 0,0316] | 14 / 9 |
| E07-first | dengan history | ndcg@10 | 0,0067 | [0,0000, 0,0137] | 18 / 9 |
| E07-first | dengan history | recall@200 | 0,0447 | [0,0244, 0,0674] | 34 / 13 |
| E07-interleave | semua | recall@10 | 0,0013 | [-0,0067, 0,0097] | 17 / 22 |
| E07-interleave | semua | ndcg@10 | -0,0043 | [-0,0082, -0,0002] | 26 / 82 |
| E07-interleave | semua | recall@200 | 0,0187 | [0,0101, 0,0282] | 39 / 16 |
| E07-interleave | dengan history | recall@10 | 0,0032 | [-0,0175, 0,0245] | 17 / 22 |
| E07-interleave | dengan history | ndcg@10 | -0,0105 | [-0,0200, -0,0004] | 26 / 82 |
| E07-interleave | dengan history | recall@200 | 0,0455 | [0,0248, 0,0684] | 39 / 16 |

Bacaan:

- **E06 sendirian jauh di bawah E05** (Recall@10 test 0,0716 vs 0,2709). Item yang dilihat bersama oleh visitor lain jauh lebih lemah daripada item yang sudah dilihat atau dimasukkan ke keranjang oleh pembeli itu sendiri.
- **E07-first sedikit lebih baik dari E05, dan selang 95%-nya di atas nol di test** untuk Recall@10 (+0,0063), NDCG@10 (+0,0027), dan candidate recall@200 (+0,0184). Untuk pembeli dengan history, candidate recall@200 naik dari 0,6670 ke 0,7117. Validation menunjukkan arah yang sama, tapi selang Recall@10 dan NDCG@10 di sana masih menyentuh nol.
- **E07-interleave** menaikkan candidate recall@200 sama besarnya (+0,0187), tapi menurunkan NDCG@10 (−0,0043, selang di bawah nol), karena item co-visitation mendorong item echo yang lebih kuat ke posisi bawah. Untuk daftar kandidat, keduanya setara; untuk top-10, "first" lebih baik.
- **Pembeli tanpa history (623 di test) tidak berubah** (candidate recall@200 0,1049), sesuai batasan di atas. Co-visitation tidak bisa membantu segmen ini.
- Parameter tetap (5 seed, 100 tetangga, 30 item per sesi) tidak dipilih di validation.
- **Keputusan 2026-12-17 (pemilik proyek):**
  1. Cara gabung: "first" (echo E05 dulu, lalu co-visitation, lalu isian E04). Hanya cara ini yang naik di Recall@10, NDCG@10, dan candidate recall@200 di test; interleave menurunkan NDCG@10.
  2. E07-first menjadi acuan baru (menggantikan E05) untuk run berikutnya. Catatan: di validation kenaikan Recall@10 dan NDCG@10 belum signifikan (selang menyentuh nol); hanya di test selangnya di atas nol.
  3. Tabel co-visitation tetap statis (dibangun sekali dari event sebelum jendela evaluasi). Versi bergulir per waktu prediksi dicoba nanti.
  4. Empat parameter tetap (5 item awal, 100 tetangga, 30 item per sesi, bobot intent 1/3/5) belum dituning, karena selisih antar varian di grid kecil.
  5. **Terbuka:** cara membantu 623 pembeli tanpa history dibahas terpisah. Salah satu opsi, memberi model item pertama dari sesi pembelian sebagai konteks, mengubah D1, jadi belum dikerjakan. **Diputuskan 2026-12-18: opsi D** (terima sebagai batas cold-start; D1 tetap; konteks item ditunda). Pengukuran di validation: bagian "Pembeli tanpa history" di bawah.
- A4 di `research.md` diubah menjadi "didukung sebagian": bagian kandidat terjawab, ablation fitur view di ranker belum.

### E08 (ranker LightGBM LambdaRank)

Ditulis sebelum run (2026-12-17). Rancangan dan keputusan R1 sampai R5 ada di `DESIGN.md`, bagian Rancangan ranker.

- **Kandidat:** E07-first sepanjang 200 (`candidate_n`), dibuat ulang oleh `features/build.py`. Urutannya diuji sama dengan `covisit_model(..., "first")`.
- **Fitur:** 28 kolom di `features/build.py` (`FEATURES`). Tes kebocoran AC7 ada di `tests/test_features.py` dan `tests/test_category.py`. Dua penyederhanaan dari daftar di rancangan:
  - "item head" tidak dipakai sebagai fitur terpisah, karena ia ambang dari urutan popularitas statis yang sudah ada sebagai `i_static_rank`;
  - popularitas kategori = jumlah transaksi 7 hari di kategori itu, bukan pembeli unik.
- **Jendela label (R1-b):** jendela 14 hari berurutan mundur dari awal validation. Untuk tiap jendela, tabel co-visitation dan popularitas statis dibangun dari train bersih sebelum jendela. Train bersih dibersihkan dengan hitungan seluruh jendela train (D3), jadi pemilihan visitor yang dibuang ikut memakai event sesudah jendela label. Pengaruhnya diperkirakan kecil, karena yang dibuang hanya visitor tanpa addtocart dan transaction.
- **Model:** LightGBM 4.6.0 `lambdarank`, label biner, satu grup per pembeli. Hiperparameter awal di `configs/ranker.yaml` (learning rate 0,05, 31 daun, minimal 50 baris per daun). Deterministik, jadi satu seed.
- **Validation:** hanya untuk memilih. Early stopping memakai NDCG@10 grup val yang punya positif (paling lama 1000 ronde, berhenti setelah 50 ronde tanpa naik). Jumlah jendela 2, 4, dan 6 dihitung berdampingan. Jumlah jendela untuk test **tidak** dipilih di sini; itu keputusan pemilik proyek.
- **Test:** sekali, setelah jumlah jendela diputuskan. Ranker dilatih ulang dengan jendela val ikut sebagai jendela label, dengan jumlah ronde = iterasi terbaik di validation (`test_boost_round`).
- **Kriteria (R4):** dibanding E07-first di test, selang 95% bootstrap berpasangan untuk NDCG@10 dan Recall@10 semua pembeli di atas nol, dan Recall@10 pembeli dengan history tidak turun (selang tidak seluruhnya di bawah nol).

Hasil validation (2026-12-17, `python scripts/run_ranker.py val`, 808 detik). Test **belum** dijalankan.

Jendela label train (grup berpositif = pembeli dengan minimal satu item yang dibeli di 200 kandidat):

| Jendela | Periode | Pembeli | Grup berpositif | Baris latih |
|---|---|---|---|---|
| 1 | 2015-08-07 s.d. 2015-08-21 | 1.078 | 435 | 87.000 |
| 2 | 2015-07-24 s.d. 2015-08-07 | 1.354 | 591 | 118.200 |
| 3 | 2015-07-10 s.d. 2015-07-24 | 1.326 | 503 | 100.600 |
| 4 | 2015-06-26 s.d. 2015-07-10 | 1.305 | 516 | 103.200 |
| 5 | 2015-06-12 s.d. 2015-06-26 | 1.355 | 515 | 103.000 |
| 6 | 2015-05-29 s.d. 2015-06-12 | 1.198 | 492 | 98.400 |

Early stopping berhenti sangat awal: iterasi terbaik 33 (2 jendela), 10 (4 jendela), dan 14 (6 jendela). NDCG@10 grup val berpositif: 0,6501, 0,6573, dan 0,6584. E07-first yang dibuat ulang oleh `features/build.py` memberi angka yang sama dengan E07-first di `run_covisit.py` (Recall@10 val 0,2757).

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| E07-first | semua | 1,131 | 0,2757 | 0,2370 | 0,2196 |
| E07-first | baru | 938 | 0,2347 | 0,2010 | 0,1865 |
| E07-first | kembali | 193 | 0,4748 | 0,4119 | 0,3807 |
| E07-first | semua tanpa berat (D3) | 1,090 | 0,2753 | 0,2370 | 0,2204 |
| E07-first | tanpa history | 706 | 0,0499 | 0,0254 | 0,0172 |
| E07-first | dengan history | 425 | 0,6508 | 0,5884 | 0,5560 |
| E08 (2 jendela) | semua | 1,131 | 0,2634 | 0,2340 | 0,2193 |
| E08 (2 jendela) | baru | 938 | 0,2188 | 0,1959 | 0,1846 |
| E08 (2 jendela) | kembali | 193 | 0,4802 | 0,4193 | 0,3879 |
| E08 (2 jendela) | semua tanpa berat (D3) | 1,090 | 0,2632 | 0,2341 | 0,2201 |
| E08 (2 jendela) | tanpa history | 706 | 0,0284 | 0,0187 | 0,0149 |
| E08 (2 jendela) | dengan history | 425 | 0,6538 | 0,5916 | 0,5587 |
| E08 (4 jendela) | semua | 1,131 | 0,2708 | 0,2365 | 0,2202 |
| E08 (4 jendela) | baru | 938 | 0,2274 | 0,1997 | 0,1870 |
| E08 (4 jendela) | kembali | 193 | 0,4812 | 0,4153 | 0,3814 |
| E08 (4 jendela) | semua tanpa berat (D3) | 1,090 | 0,2710 | 0,2364 | 0,2209 |
| E08 (4 jendela) | tanpa history | 706 | 0,0407 | 0,0238 | 0,0179 |
| E08 (4 jendela) | dengan history | 425 | 0,6529 | 0,5897 | 0,5562 |
| E08 (6 jendela) | semua | 1,131 | 0,2700 | 0,2360 | 0,2194 |
| E08 (6 jendela) | baru | 938 | 0,2294 | 0,1998 | 0,1863 |
| E08 (6 jendela) | kembali | 193 | 0,4672 | 0,4120 | 0,3801 |
| E08 (6 jendela) | semua tanpa berat (D3) | 1,090 | 0,2703 | 0,2359 | 0,2201 |
| E08 (6 jendela) | tanpa history | 706 | 0,0450 | 0,0238 | 0,0161 |
| E08 (6 jendela) | dengan history | 425 | 0,6438 | 0,5885 | 0,5570 |

Selisih berpasangan terhadap E07-first (bootstrap, selang 95%):

| Run | Segmen | Metrik | Selisih | Selang 95% | Menang / kalah |
|---|---|---|---|---|---|
| E08 (2 jendela) | semua | recall@10 | -0,0123 | [-0,0204, -0,0046] | 7 / 20 |
| E08 (2 jendela) | semua | ndcg@10 | -0,0029 | [-0,0069, 0,0011] | 32 / 39 |
| E08 (2 jendela) | tanpa history | recall@10 | -0,0215 | [-0,0339, -0,0102] | 2 / 19 |
| E08 (2 jendela) | tanpa history | ndcg@10 | -0,0066 | [-0,0129, -0,0007] | 12 / 25 |
| E08 (2 jendela) | dengan history | recall@10 | 0,0030 | [-0,0041, 0,0102] | 5 / 1 |
| E08 (2 jendela) | dengan history | ndcg@10 | 0,0032 | [-0,0001, 0,0071] | 20 / 14 |
| E08 (4 jendela) | semua | recall@10 | -0,0049 | [-0,0134, 0,0037] | 14 / 18 |
| E08 (4 jendela) | semua | ndcg@10 | -0,0005 | [-0,0043, 0,0034] | 35 / 31 |
| E08 (4 jendela) | tanpa history | recall@10 | -0,0092 | [-0,0220, 0,0035] | 8 / 15 |
| E08 (4 jendela) | tanpa history | ndcg@10 | -0,0015 | [-0,0074, 0,0044] | 21 / 21 |
| E08 (4 jendela) | dengan history | recall@10 | 0,0021 | [-0,0064, 0,0114] | 6 / 3 |
| E08 (4 jendela) | dengan history | ndcg@10 | 0,0012 | [-0,0020, 0,0045] | 14 / 10 |
| E08 (6 jendela) | semua | recall@10 | -0,0057 | [-0,0127, 0,0009] | 12 / 15 |
| E08 (6 jendela) | semua | ndcg@10 | -0,0010 | [-0,0045, 0,0025] | 44 / 36 |
| E08 (6 jendela) | tanpa history | recall@10 | -0,0049 | [-0,0149, 0,0050] | 7 / 9 |
| E08 (6 jendela) | tanpa history | ndcg@10 | -0,0016 | [-0,0071, 0,0036] | 22 / 20 |
| E08 (6 jendela) | dengan history | recall@10 | -0,0070 | [-0,0157, -0,0003] | 5 / 6 |
| E08 (6 jendela) | dengan history | ndcg@10 | 0,0001 | [-0,0035, 0,0034] | 22 / 16 |

Pentingnya fitur (porsi gain, E08 4 jendela; fitur dengan porsi 0 tidak ditulis):

| Fitur | Porsi gain |
|---|---|
| src_pos | 0,6742 |
| ui_echo_pos | 0,1452 |
| u_hours_since_last | 0,0932 |
| ui_hours_since_last | 0,0396 |
| i_static_rank | 0,0116 |
| i_views_7d | 0,0071 |
| i_age_hours | 0,0045 |
| i_viewers_7d | 0,0039 |
| i_carts_7d | 0,0037 |
| cv_max | 0,0031 |
| i_buyers_7d | 0,0028 |
| i_conv_7d | 0,0026 |
| c_user_events | 0,0023 |
| c_buys_7d | 0,0017 |
| c_same_as_latest | 0,0014 |
| u_views | 0,0014 |
| u_carts | 0,0008 |
| cv_score | 0,0006 |
| u_buys | 0,0003 |
| ui_views | 0,0001 |

Bacaan:

- **Tidak ada varian E08 yang lebih baik dari E07-first di validation.**
  - Semua pembeli: Recall@10 turun 0,0049 sampai 0,0123, dan NDCG@10 praktis sama.
  - 2 jendela: penurunan Recall@10 nyata (selang di bawah nol).
  - 4 dan 6 jendela: selangnya mencakup nol.
- **Kerugian terutama dari pembeli tanpa history.** Ranker mengubah urutan isian popularitas bergulir, padahal untuk pembeli tanpa history hampir tidak ada fitur yang membedakan kandidat. Pada 2 jendela, Recall@10 segmen ini turun 0,0215 (selang di bawah nol).
- **Pembeli dengan history naik sedikit** pada 2 dan 4 jendela (Recall@10 +0,0030 dan +0,0021), tapi selangnya mencakup nol. Pada 6 jendela, Recall@10 segmen ini turun (selang di bawah nol).
- **Model hampir hanya memakai posisi E07-first** (`src_pos`, 67% gain), lalu posisi echo dan jarak waktu. Ditambah early stopping yang berhenti di 10 sampai 33 ronde, ini menunjukkan sinyal tambahan dari fitur lain lemah atau tidak stabil antar jendela.
- Jumlah jendela untuk test belum dipilih, dan test belum dijalankan.

Putaran kedua di validation, ditulis sebelum run (keputusan pemilik proyek 2026-12-17: test ditahan; coba (a) dan (b); (c) ranker tanpa `src_pos` ditunda; jumlah jendela dipilih di validation dengan aturan yang sama):

- **Ranker hanya untuk pembeli dengan history (a):** pembeli tanpa history (tanpa event sebelum pred_ts) tetap mendapat urutan E07-first. Karena ranker hanya dipakai untuk pembeli dengan history, ia juga hanya dilatih dari grup dengan history, dan early stopping memakai grup val dengan history yang punya positif.
- **Grid (b) dan jumlah jendela:** learning rate {0,05; 0,02} × minimal baris per daun {50; 200} × jumlah jendela label {2; 4; 6} = 12 kombinasi. Parameter lain tetap (31 daun, paling lama 1000 ronde, early stopping 50 ronde, seed 42).
- **Aturan pilih:** NDCG@10 semua pembeli di validation, dihitung harness, tertinggi; seri dipecah dengan Recall@10. Kombinasi terpilih dan iterasi terbaiknya ditulis ke `configs/ranker.yaml` (`n_windows`, `learning_rate`, `min_data_in_leaf`, `test_boost_round`).
- **Test** dijalankan sekali dengan kombinasi terpilih, setelah pemilik proyek memeriksa hasil validation. Kalau E08 tetap kalah dari E07-first, hasilnya dicatat apa adanya dan E07-first tetap menjadi model utama.
- **Catatan:** 12 kombinasi dipilih di validation yang juga dipakai untuk early stopping, jadi angka val kombinasi terpilih optimis.

Hasil putaran kedua (2026-12-17, `python scripts/run_ranker.py val2`, 736 detik). Test **belum** dijalankan.

Grup berpositif dengan history per jendela: 343, 458, 401, 419, 406, dan 380 (jendela 1 sampai 6).

| Jendela | Learning rate | Min. baris per daun | Iterasi terbaik | NDCG@10 semua | Recall@10 semua | Recall@10 dengan history |
|---|---|---|---|---|---|---|
| E07-first | | | | 0,2370 | 0,2757 | 0,6508 |
| 2 | 0,05 | 50 | 31 | 0,2376 | 0,2758 | 0,6512 |
| 2 | 0,05 | 200 | 68 | 0,2383 | 0,2767 | 0,6536 |
| 2 | 0,02 | 50 | 65 | 0,2378 | 0,2755 | 0,6504 |
| 2 | 0,02 | 200 | 121 | 0,2386 | 0,2773 | 0,6551 |
| 4 | 0,05 | 50 | 105 | 0,2404 | 0,2772 | 0,6547 |
| 4 | 0,05 | 200 | 113 | 0,2410 | 0,2774 | 0,6553 |
| 4 | 0,02 | 50 | 388 | 0,2415 | 0,2769 | 0,6541 |
| 4 | 0,02 | 200 | 215 | 0,2398 | 0,2767 | 0,6535 |
| 6 | 0,05 | 50 | 145 | 0,2413 | 0,2771 | 0,6546 |
| 6 | 0,05 | 200 | 129 | 0,2406 | 0,2762 | 0,6522 |
| 6 | 0,02 | 50 | 45 | 0,2385 | 0,2769 | 0,6540 |
| 6 | 0,02 | 200 | 142 | 0,2389 | 0,2768 | 0,6538 |

Terpilih menurut aturan: 4 jendela, learning rate 0,02, minimal 50 baris per daun, 388 ronde (ditulis ke `configs/ranker.yaml`). Hasil terpilih (E08b) dibanding E07-first:

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| E07-first | semua | 1,131 | 0,2757 | 0,2370 | 0,2196 |
| E07-first | baru | 938 | 0,2347 | 0,2010 | 0,1865 |
| E07-first | kembali | 193 | 0,4748 | 0,4119 | 0,3807 |
| E07-first | semua tanpa berat (D3) | 1,090 | 0,2753 | 0,2370 | 0,2204 |
| E07-first | tanpa history | 706 | 0,0499 | 0,0254 | 0,0172 |
| E07-first | dengan history | 425 | 0,6508 | 0,5884 | 0,5560 |
| E08b (4 jendela, lr 0,02, min 50) | semua | 1,131 | 0,2769 | 0,2415 | 0,2245 |
| E08b (4 jendela, lr 0,02, min 50) | baru | 938 | 0,2354 | 0,2041 | 0,1906 |
| E08b (4 jendela, lr 0,02, min 50) | kembali | 193 | 0,4787 | 0,4232 | 0,3893 |
| E08b (4 jendela, lr 0,02, min 50) | semua tanpa berat (D3) | 1,090 | 0,2753 | 0,2410 | 0,2255 |
| E08b (4 jendela, lr 0,02, min 50) | tanpa history | 706 | 0,0499 | 0,0254 | 0,0172 |
| E08b (4 jendela, lr 0,02, min 50) | dengan history | 425 | 0,6541 | 0,6005 | 0,5689 |

Selisih berpasangan terhadap E07-first (bootstrap, selang 95%):

| Run | Segmen | Metrik | Selisih | Selang 95% | Menang / kalah |
|---|---|---|---|---|---|
| E08b (4 jendela, lr 0,02, min 50) | semua | recall@10 | 0,0013 | [-0,0027, 0,0049] | 11 / 4 |
| E08b (4 jendela, lr 0,02, min 50) | semua | ndcg@10 | 0,0045 | [0,0010, 0,0081] | 45 / 25 |
| E08b (4 jendela, lr 0,02, min 50) | tanpa history | recall@10 | 0,0000 | [0,0000, 0,0000] | 0 / 0 |
| E08b (4 jendela, lr 0,02, min 50) | tanpa history | ndcg@10 | 0,0000 | [0,0000, 0,0000] | 0 / 0 |
| E08b (4 jendela, lr 0,02, min 50) | dengan history | recall@10 | 0,0033 | [-0,0065, 0,0137] | 11 / 4 |
| E08b (4 jendela, lr 0,02, min 50) | dengan history | ndcg@10 | 0,0120 | [0,0027, 0,0216] | 45 / 25 |

Pentingnya fitur (porsi gain, 10 fitur teratas):

| Fitur | Porsi gain |
|---|---|
| ui_echo_pos | 0,7259 |
| ui_hours_since_last | 0,0943 |
| src_pos | 0,0687 |
| u_hours_since_last | 0,0138 |
| i_static_rank | 0,0126 |
| c_user_events | 0,0099 |
| i_views_7d | 0,0078 |
| i_age_hours | 0,0070 |
| u_views | 0,0067 |
| i_carts_7d | 0,0065 |

Bacaan:

- **Dengan ranker hanya untuk pembeli dengan history, semua 12 kombinasi sama atau lebih baik dari E07-first** untuk NDCG@10 semua pembeli (0,2376 sampai 0,2415, vs 0,2370). Kerugian di pembeli tanpa history hilang, karena urutan mereka tetap E07-first.
- **E08b:**
  - NDCG@10 naik +0,0045 untuk semua pembeli (selang [0,0010; 0,0081]) dan +0,0120 untuk pembeli dengan history (selang [0,0027; 0,0216]). Kedua selang di atas nol.
  - Recall@10 naik sedikit (+0,0013 untuk semua pembeli), tapi selangnya mencakup nol.
  - Artinya ranker terutama memindahkan item yang dibeli ke posisi lebih atas di dalam top-10, bukan memasukkan item baru ke top-10.
- **Kenaikan ini kecil dan optimis.** Selisih antar kombinasi kecil (NDCG@10 0,2376 sampai 0,2415), dan kombinasi dipilih di validation yang juga dipakai untuk early stopping. Kriteria R4 juga meminta Recall@10 semua pembeli naik nyata, dan di validation itu belum terpenuhi.
- **Model sekarang terutama memakai posisi item di daftar echo pembeli** (`ui_echo_pos`, 73% gain) dan jarak waktu ke interaksi terakhir dengan item itu. Posisi E07-first (`src_pos`) tinggal 7%.

Test, dijalankan sekali (2026-12-17, `python scripts/run_ranker.py test`, 605 detik). Config tidak diubah sebelum atau sesudah run. Ranker dilatih ulang dari jendela val + 4 jendela train (hanya grup dengan history yang punya positif), 388 ronde. Tabel co-visitation dibangun dari train bersih + val bersih, sama seperti E07 di test.

| Run | Segmen | Pembeli | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|---|---|
| E07-first | semua | 1,057 | 0,2772 | 0,2457 | 0,2276 |
| E07-first | baru | 858 | 0,2444 | 0,2211 | 0,2070 |
| E07-first | kembali | 199 | 0,4186 | 0,3516 | 0,3165 |
| E07-first | semua tanpa berat (D3) | 1,022 | 0,2797 | 0,2480 | 0,2310 |
| E07-first | tanpa history | 623 | 0,0300 | 0,0198 | 0,0138 |
| E07-first | dengan history | 434 | 0,6320 | 0,5699 | 0,5346 |
| E08 | semua | 1,057 | 0,2815 | 0,2524 | 0,2352 |
| E08 | baru | 858 | 0,2465 | 0,2238 | 0,2095 |
| E08 | kembali | 199 | 0,4326 | 0,3754 | 0,3457 |
| E08 | semua tanpa berat (D3) | 1,022 | 0,2843 | 0,2551 | 0,2389 |
| E08 | tanpa history | 623 | 0,0300 | 0,0198 | 0,0138 |
| E08 | dengan history | 434 | 0,6425 | 0,5861 | 0,5529 |

Selisih berpasangan terhadap E07-first (bootstrap, selang 95%):

| Run | Segmen | Metrik | Selisih | Selang 95% | Menang / kalah |
|---|---|---|---|---|---|
| E08 | semua | recall@10 | 0,0043 | [-0,0006, 0,0097] | 10 / 6 |
| E08 | semua | ndcg@10 | 0,0067 | [0,0025, 0,0110] | 45 / 29 |
| E08 | tanpa history | recall@10 | 0,0000 | [0,0000, 0,0000] | 0 / 0 |
| E08 | tanpa history | ndcg@10 | 0,0000 | [0,0000, 0,0000] | 0 / 0 |
| E08 | dengan history | recall@10 | 0,0105 | [-0,0014, 0,0227] | 10 / 6 |
| E08 | dengan history | ndcg@10 | 0,0162 | [0,0065, 0,0270] | 45 / 29 |

Pentingnya fitur (porsi gain, 10 fitur teratas):

| Fitur | Porsi gain |
|---|---|
| ui_echo_pos | 0,7476 |
| ui_hours_since_last | 0,0852 |
| src_pos | 0,0660 |
| i_static_rank | 0,0133 |
| u_hours_since_last | 0,0121 |
| c_user_events | 0,0102 |
| i_views_7d | 0,0064 |
| u_views | 0,0064 |
| i_age_hours | 0,0063 |
| i_carts_7d | 0,0057 |

Bacaan terhadap kriteria R4:

| Syarat R4 | Hasil test | Terpenuhi |
|---|---|---|
| NDCG@10 semua pembeli: selang 95% di atas nol | +0,0067 [0,0025; 0,0110] | ya |
| Recall@10 semua pembeli: selang 95% di atas nol | +0,0043 [−0,0006; 0,0097] | **tidak** (selang mencakup nol) |
| Recall@10 pembeli dengan history tidak turun (selang tidak seluruhnya di bawah nol) | +0,0105 [−0,0014; 0,0227] | ya |

- **E08 tidak lolos R4 sebagaimana ditulis**, karena kenaikan Recall@10 semua pembeli tidak nyata. Kenaikan NDCG@10 nyata, jadi syarat AC4 di `PRD.md` (NDCG@10 di atas sumber tunggal terbaik, selang tidak mencakup nol) terpenuhi.
- Arah hasil test sama dengan validation, dan sedikit lebih besar: NDCG@10 +0,0067 di test vs +0,0045 di val; untuk pembeli dengan history +0,0162 vs +0,0120. Ranker terutama menaikkan posisi item yang dibeli di dalam top-10.
- Pembeli tanpa history (623) sama persis dengan E07-first, sesuai rancangan putaran kedua.
- **Keputusan 2026-12-17 (pemilik proyek):** tidak dipakai sebagai model utama (R4 gagal di Recall@10); disimpan sebagai reranker opsional untuk pembeli dengan history. E07-first tetap model utama. Alasannya: R4 ditetapkan sebelum test, jadi patokan tidak diganti ke AC4 sesudah melihat hasil; dan karena Recall@10 tidak naik nyata, ranker baru terbukti menata ulang urutan, belum menemukan item yang lebih tepat. Batasnya ada di tahap kandidat, terutama untuk pembeli tanpa history.

### E03-purchase

Sama dengan E03, tapi `cutoff="purchase"`. Angka acuan dari uji yang sama: Recall@10 semua 0,9391. Hasil run: test 0,9503, val 0,9417. Batas atas dengan cutoff ini: test 0,9475 per pembeli, 0,7526 per item. Tidak masuk tabel hasil dan tidak dipakai untuk memilih model.

### Pembeli tanpa history (poin 5, hanya validation, 2026-12-18)

Pengukuran, bukan eksperimen bernomor: tidak ada model yang dipilih atau diubah, dan test tidak dipakai. `python scripts/run_nohistory_val.py` (112 detik). Pembeli tanpa history = tidak punya event sebelum awal sesi pembelian (D1). Di validation: 706 dari 1.131 pembeli (62,4%); di test 623 dari 1.057 (58,9%, angka lama).

| Waktu prediksi | Model | Recall@10 | NDCG@10 | Candidate recall@200 |
|---|---|---|---|---|
| awal sesi pembelian (D1) | E07-first | 0,0499 | 0,0254 | 0,1212 |
| awal sesi pembelian (D1) | co-visitation tanpa echo | 0,0499 | 0,0254 | 0,1212 |
| sesudah 1 event sesi pembelian (pembanding opsi B) | E07-first | 0,8159 | 0,8082 | 0,8462 |
| sesudah 1 event sesi pembelian (pembanding opsi B) | co-visitation tanpa echo | 0,0520 | 0,0365 | 0,1540 |
| sesudah 3 event sesi pembelian (pembanding opsi B) | E07-first | 0,8958 | 0,8870 | 0,9273 |
| sesudah 3 event sesi pembelian (pembanding opsi B) | co-visitation tanpa echo | 0,0600 | 0,0335 | 0,2035 |

| Isi sesi pembelian sebelum pembelian pertama (706 pembeli) | Nilai |
|---|---|
| Punya minimal 1 event | 694 (98,3%) |
| Median jumlah event | 2 |
| Item event pertama = item yang dibeli | 583 dari 694 (84,0%) |
| Median menit dari event pertama ke pembelian | 7,8 |

Batas atas satu daftar yang sama untuk semua pembeli tanpa history, dengan memakai label (bukan model): Recall@10 **0,0712**, recall@200 0,3332. Dari 860 item unik yang dibeli, hanya 74 yang dibeli lebih dari satu pembeli, jadi angka top-200 bergantung pada urutan seri (sempat terukur 0,3450 dengan urutan lain); angka top-10 tidak.

Bacaan:

- **Baris pertama sama dengan E07-first validation** di tabel E05 sampai E07 (0,0499 / 0,0254 / 0,1212). Tanpa history, echo dan co-visitation kosong, jadi kedua model sama dengan popularitas bergulir 7 hari.
- **Daftar non-personal yang lebih baik (opsi A) paling banyak menaikkan Recall@10 segmen ini dari 0,0499 ke 0,0712**, dan itu pun dengan melihat jawaban. Ruangnya kecil.
- **Konteks dari sesi pembelian hampir selalu ada,** tapi sebagian besar nilainya trivial: 84% item pertama yang dilihat adalah item yang dibeli, jadi E07-first dengan echo naik ke 0,8159. Sinyal yang bukan pengulangan (co-visitation tanpa echo) hanya 0,0520 untuk Recall@10, dengan candidate recall@200 0,1540.
- Item-kNN atau ALS tidak membantu segmen ini selama D1 tetap, karena keduanya butuh history pembeli.

Opsi yang dibahas: A (daftar popularitas lebih baik, D1 tetap), B (skenario pembanding "konteks item": waktu prediksi sesudah event pertama sesi pembelian, angka utama tetap di D1), C (ubah D1 untuk semua model), D (terima sebagai batas cold-start dan dokumentasikan).

**Keputusan 2026-12-18 (pemilik proyek): opsi D.** D1 tidak berubah. Pembeli tanpa history diterima sebagai batas cold-start dengan angka di atas sebagai catatan. Opsi B ditunda sebagai langkah lanjutan yang mungkin: bila dikerjakan, laporkan versi tanpa echo sebagai angka utamanya, karena versi dengan echo sebagian besar mengulang item yang sedang dilihat. Opsi A dan C tidak dikerjakan.

## Planned ablations (week 6)

Run after the first full ranker works. Each removes one part and measures the drop.

| Ablation | Removes | Shows |
|---|---|---|
| no-popularity | popularity candidates and features | contribution of popularity |
| no-category | category candidates and features | contribution of category signals |
| no-itemknn | item-kNN candidates and scores | contribution of item-to-item signals (A4) |
| no-mf | ALS and BPR candidates | contribution of matrix factorisation |
| no-view-features | features built from views and add-to-carts | value of non-purchase events (A4) |

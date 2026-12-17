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

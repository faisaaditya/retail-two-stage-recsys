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
| E03 | planned, week 2 | Cart-echo dari kunjungan sebelumnya (cutoff awal sesi pembelian): lebih baik dari E01 untuk pembeli kembali; sama dengan E01 untuk pembeli tanpa history sebelum sesi pembelian (58,9% pembeli test), karena isinya murni popularitas; Recall@10 keseluruhan sedikit di atas 0,24. Menjadi angka pertama yang wajib dikalahkan ranker | Item yang pernah addtocart di kunjungan sebelum sesi pembelian dulu, lalu item yang pernah dilihat, masing-masing dari yang paling baru; sisa slot diisi E01 | E01 | | | | |
| E03-purchase | planned, week 2 | Pembanding, bukan untuk dibandingkan dengan model lain: dengan cutoff di waktu pembelian pertama, mengulang keranjang dan view di sesi pembelian sudah hampir menyelesaikan tugas (uji "ulangi history sendiri": Recall@10 0,94). Hanya dicatat sebagai bukti tugas itu terlalu mudah | Aturan yang sama dengan E03, tapi `cutoff="purchase"` | none | | | | |

## Notes per run

Write a few lines per run only when something needs explaining (a surprise, a bug found, why a rerun).

### E00

### E01

### E02

### E03

Dijalankan dengan cutoff utama (`cutoff="session"`, awal sesi yang berisi pembelian pertama; `DESIGN.md`, `session-gap.md`). Laporkan juga porsi item yang dibeli yang sudah ada di keranjang atau view pembeli sebelum awal sesi pembelian: itu batas atas cart-echo.

Angka acuan dari uji "ulangi history sendiri" tanpa isian popularitas (2026-12-17, belum dicatat sebagai run): Recall@10 semua 0,2416, baru 0,2093, kembali 0,3810, tanpa visitor berat 0,2444, tanpa history 0 (623 pembeli), dengan history 0,5885 (434 pembeli).

Bagian hipotesis "sama dengan E01 untuk pembeli tanpa history" diuji lewat segmen harness "tanpa history": angka E03 dan E01 di segmen itu harus identik. Bagian "lebih baik dari E01" paling jelas terlihat di segmen "dengan history".

### E03-purchase

Sama dengan E03, tapi `cutoff="purchase"`. Angka acuan dari uji yang sama: Recall@10 semua 0,9391. Tidak masuk tabel hasil dan tidak dipakai untuk memilih model.

## Planned ablations (week 6)

Run after the first full ranker works. Each removes one part and measures the drop.

| Ablation | Removes | Shows |
|---|---|---|
| no-popularity | popularity candidates and features | contribution of popularity |
| no-category | category candidates and features | contribution of category signals |
| no-itemknn | item-kNN candidates and scores | contribution of item-to-item signals (A4) |
| no-mf | ALS and BPR candidates | contribution of matrix factorisation |
| no-view-features | features built from views and add-to-carts | value of non-purchase events (A4) |

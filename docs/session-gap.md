# Jeda pemisah sesi untuk waktu prediksi

Dicek 2026-12-17 pada `data/raw/events.csv` (semua visitor, semua jendela). Angka yang dipakai harness ada di `configs/eval.yaml` (`session_gap_minutes: 30`). Aturan harness ada di `DESIGN.md`, bagian Evaluation standard.

## Sebaran jeda antar event berurutan satu visitor

1.348.521 jeda (visitor dengan satu event tidak punya jeda).

| Persentil | Jeda |
|---|---|
| p50 | 2,3 menit |
| p75 | 40,8 menit |
| p90 | 4.392 menit (sekitar 3 hari) |
| p95 | 19.838 menit (sekitar 14 hari) |

| Rentang jeda | Jumlah | Per menit rentang |
|---|---|---|
| 0 sampai 1 menit | 455.790 | |
| 1 sampai 5 menit | 366.184 | |
| 5 sampai 10 menit | 85.613 | 17.123 |
| 10 sampai 15 menit | 36.267 | 7.253 |
| 15 sampai 20 menit | 21.522 | 4.304 |
| 20 sampai 30 menit | 25.964 | 2.596 |
| 30 sampai 45 menit | 21.671 | 1.445 |
| 45 sampai 60 menit | 13.290 | 886 |
| 1 sampai 2 jam | 27.840 | 464 |
| 2 sampai 6 jam | 35.943 | |
| 6 sampai 24 jam | 66.505 | |
| lebih dari 1 hari | 188.846 | |

Porsi jeda di atas ambang: 15 menit 29,8%, 30 menit 26,3%, 60 menit 23,7%, 120 menit 21,6%.

Bacaan: sebarannya bimodal. Jeda di dalam satu kunjungan berorde menit, jeda antar kunjungan berorde jam sampai hari. Kepadatan jeda turun terus dari 10 menit sampai 2 jam tanpa lembah yang jelas, jadi data tidak menunjuk satu angka tertentu. Rentang 15 sampai 120 menit hanya memuat sekitar 8% jeda, dan 30 menit adalah angka yang umum dipakai, jadi angka itu masuk akal.

## Kepekaan pada evaluasi test

Model uji: "ulangi history sendiri" (item dari event pembeli sebelum waktu prediksi, terbaru dulu). Train dan val dibersihkan sesuai D3, test tidak. 1.057 pembeli.

| Jeda sesi | Recall@10 | NDCG@10 | Pembeli tanpa history sebelum sesi | Median awal sesi sampai pembelian |
|---|---|---|---|---|
| 15 menit | 0,3301 | 0,3094 | 540 (51,1%) | 6,2 menit |
| **30 menit** | **0,2416** | **0,2243** | **623 (58,9%)** | **7,8 menit** |
| 60 menit | 0,1955 | 0,1799 | 674 (63,8%) | 9,2 menit |
| 120 menit | 0,1670 | 0,1537 | 706 (66,8%) | 9,9 menit |
| pembanding: waktu pembelian pertama | 0,9391 | 0,9244 | 8 (0,8%) | |

Angka baseline ini cukup peka terhadap ambang, karena pembeli yang kembali dalam satu sampai dua jam untuk membeli justru jatuh di sekitar ambang. Semua model memakai ambang yang sama, jadi perbandingan antarmodel tetap adil. Yang berubah adalah arti tugasnya: makin besar ambang, makin banyak konteks yang disembunyikan dari model. Hanya 1 pembeli test yang sesi pembeliannya mulai sebelum jendela test.

Catatan: 58,9% pembeli test tidak punya event sebelum sesi pembeliannya. Ini lebih kecil dari 81% pembeli "baru" (tanpa event di train + val), karena sebagian pembeli baru sudah berkunjung di jendela test sebelum sesi pembeliannya.

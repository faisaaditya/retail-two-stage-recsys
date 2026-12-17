# Ambang bot: p99,9 event per visitor

Dihitung 2026-12-17 di `notebooks/01_eda.ipynb` dari `data/raw/events.csv`. Dipindah dari `docs/data-check.md` supaya tidak tertimpa `make check`.

**Usulan ambang: visitor dengan lebih dari 47 event (p99,9 event per visitor) ditandai kandidat bot.**

| Ukuran | Nilai |
|---|---|
| p99,9 event per visitor, semua data | 47 |
| p99,9 event per visitor, jendela train saja | 47 |
| Visitor di atas ambang | 1.352 dari 1.407.580 |
| Porsi event milik mereka | 8,0% |
| Dari mereka, yang pernah membeli | 506 (37,4%; rata-rata semua visitor 0,83%) |
| Baris transaksi milik mereka, semua data | 7.585 dari 22.457 (33,8%) |
| Baris transaksi test milik mereka | 558 dari 1.897 (29,4%) |
| Pembeli test di atas ambang | 51 dari 1.057 |
| Komposisi event mereka (view / addtocart / transaction) | 90,0% / 6,6% / 3,4% (sisanya: 97,3% / 2,2% / 0,6%) |

Alasan memilih p99,9:

- Sebaran event per visitor sangat miring (median 1, p99 13, maks 7.757), jadi ambang berbasis rata-rata atau simpangan baku tidak bermakna. Persentil tinggi hanya menyentuh ekor.
- p99 (13 event) terlalu rendah: 12.712 visitor dan 16,9% event ikut tertandai, jauh lebih banyak dari jumlah bot yang masuk akal.
- p99,9 menandai sekitar seperseribu visitor. Nilainya sama (47) dihitung dari train saja maupun dari semua data, jadi ambang ini bisa dipakai untuk membersihkan data latih tanpa melihat data test.

Catatan yang perlu dibaca sebelum D3:

- Kelompok di atas 47 event **bukan hanya bot**. Bot crawler biasanya hampir tidak pernah `addtocart` atau `transaction`, sedangkan kelompok ini membeli jauh lebih sering dari rata-rata. Polanya campuran bot dan pembeli berat (mungkin reseller).
- Kepekaan ambang (lihat notebook, bagian 3): pada ambang > 100 masih 408 visitor, 209 di antaranya pernah membeli, dan 477 baris transaksi test; pada > 1.000 tinggal 30 visitor, 26 pernah membeli, 270 baris transaksi test. Menaikkan ambang tidak memisahkan pembeli dari bot dengan bersih.
- Jumlah event saja kemungkinan tidak cukup sebagai penanda bot. Fitur lain (laju event per menit, porsi `view` tanpa `addtocart`, jumlah item unik per sesi) bisa diuji di langkah cleaning.

## Keputusan D3 (2026-12-17)

Angka di atas menjadi bahan keputusan D3 di `PRD.md`; aturan lengkapnya ada di `DESIGN.md`, bagian Evaluation standard.

- Evaluasi: semua pembeli ikut dievaluasi. Sebagai laporan tambahan, metrik juga dihitung tanpa visitor di atas 47 event.
- Train: hanya visitor di atas 47 event yang tidak pernah `addtocart` atau `transaction` yang dibuang. Jumlah event dan syarat itu dihitung dari jendela train saja. Visitor berat yang pernah memasukkan ke keranjang atau membeli tetap ada.
- Validation: dibersihkan dengan aturan yang sama. Ambang 47 tetap dari train; jumlah event dan syarat `addtocart`/`transaction` dihitung di jendela validation.
- Test: tidak dibersihkan.
- Angka 47 disimpan di `configs/clean.yaml` (`max_events`) dan dipakai oleh `src/recsys/data/clean.py`. `threshold_from_train` di modul yang sama menghitung ulang p99,9 dari train untuk memeriksa angka di config.

## Dampak cleaning pada data asli (2026-12-17)

Dihitung dengan `clean_split` pada split dari `configs/split.yaml` (14 + 14 hari). p99,9 event per visitor di train = 47, sama dengan config.

| Jendela | Visitor dibuang | Event dibuang | Baris transaksi sebelum → sesudah |
|---|---|---|---|
| train | 452 | 45.037 (2,0%) | 18.482 → 18.482 |
| validation | 28 | 3.103 (1,3%) | 2.078 → 2.078 |
| test | 0 (tidak dibersihkan) | 0 | 1.897 → 1.897 |

Tidak ada baris transaksi yang hilang, sesuai aturan: visitor yang pernah `transaction` di jendelanya tidak dibuang.

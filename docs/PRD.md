# PRD: two-stage product recommender

Last updated: 2026-12-17. Values marked **to decide** are not chosen yet; fill them in before the work that depends on them starts.

## Problem

An online store wants to show each visitor the products they are most likely to **buy**, using what they viewed, added to cart and bought before. Most visitors are new (see `research.md`), so the system must work well without a purchase history.

## Goals

- Rank products a visitor buys in the next time window higher than simple baselines do.
- Serve recommendations fast enough for a product page.
- Show the work clearly: one evaluation pipeline, documented experiments, honest limits.

## Non-goals

- Paid cloud, Kubernetes, orchestration, full authentication (an API key is enough).
- Sequential transformer models (covered by the SimDCL v2 project).
- Rating prediction (RMSE); this is implicit feedback.

## Metrics

**Primary offline (decides which model wins):** Recall@10 and NDCG@10 on **purchases** in the test window, temporal split (train, 14 days validation, 14 days test). No random split, so nothing from the future leaks into training.

**Secondary offline:** MAP@10, catalogue coverage, long-tail share, candidate recall@N (share of bought items inside the candidate list), and every metric per segment: returning vs new buyers, popular vs long-tail items.

**System:** p95 latency of `/recommend` under 100 ms on the laptop, measured with the load test script.

**Online (only if a public demo exists):** click-through on demo recommendations. Treat it as illustration, not proof; demo traffic is not real shoppers.

## Constraints

| Constraint | Value |
|---|---|
| Hardware | Laptop, CPU only, about 16 GB RAM, WSL Ubuntu |
| Latency | p95 < 100 ms for `/recommend` (README; kondisi ukur di AC8) |
| Memory of the serving process | **to decide** after the first ranker is trained |
| Cold start | sekitar 81% pembeli test tanpa event di train + val; 58,9% (623 dari 1.057) pembeli test tanpa event apa pun sebelum sesi pembeliannya, termasuk kunjungan awal di jendela test (`session-gap.md`); must get useful results |
| Data | RetailRocket only; item properties hashed except category |
| Dependencies | minimal; each new one recorded in `docs/setup.md` |

## Acceptance criteria

| # | Criterion | Threshold |
|---|---|---|
| AC1 | Every model evaluated by the same harness, same split, same buyers | yes/no |
| AC2 | Random recommender scores near zero (harness sanity check) | yes/no |
| AC3 | Main model beats global popularity on Recall@10 and NDCG@10, test window, all buyers. Main model = E07-first (diputuskan 2026-12-17, `experiments.md`): echo history pembeli, lalu co-visitation, lalu popularitas bergulir. E08 (LightGBM LambdaRank) hanya reranker opsional untuk pembeli dengan history; ia tidak dipakai sebagai model utama karena R4 gagal di Recall@10 | beats; margin **to decide** |
| AC4 | The optional reranker (E08), if used, beats the list it reranks, E07-first (the best candidate source), on NDCG@10 | bootstrap berpasangan per pembeli (`DESIGN.md`, Significance): selang kepercayaan selisih NDCG@10 tidak mencakup nol; tingkat kepercayaan **to decide** (95% yang biasa) |
| AC5 | Results reported separately for new and returning buyers | yes/no |
| AC6 | Candidate recall@N reported (upper bound for any reranker) | N = 200 (diputuskan 2026-12-17, `configs/eval.yaml`). Minimum (diputuskan 2026-12-17): candidate recall@200 di test ≥ 0,35 untuk semua pembeli dan ≥ 0,70 untuk pembeli dengan history. Ini batas regresi yang ditetapkan **sesudah** pengukuran, dari hasil E07-first di test (0,3540 dan 0,7117, `experiments.md`), bukan target yang ditulis sebelum eksperimen. Perubahan sumber kandidat berikutnya tidak boleh turun di bawahnya |
| AC7 | No leakage: all features use only events before the label cutoff, with a pytest that checks it. Event visitor lain boleh dipakai bila terjadi sebelum waktu prediksi, termasuk di jendela val/test (keputusan 2026-12-17, `DESIGN.md`) | test passes |
| AC8 | `/recommend` p95 latency, model utama E07-first (API `src/recsys/api/`). Kondisi ukur (diputuskan 2026-12-17): `scripts/load_test.py`, 8 request bersamaan, 300 request terukur sesudah 20 request pemanasan, separuh visitor tanpa history (id tidak dikenal), satu proses uvicorn, laptop ini (AMD Ryzen 7 260, 7,8 GB RAM terlihat di WSL Ubuntu 24.04; detail di `latency.md`); startup dan pemanasan tidak dihitung. Kondisi ini ditetapkan **sesudah** pengukuran eksploratif (`latency.md`), sama seperti minimum AC6, bukan sebelum eksperimen. Hasil 2026-12-17 sesudah opsi A dan B: p95 59–75 ms (dua run, seed 42 dan 7), jadi **terpenuhi**. E08 (`rerank=true`) opsional dan tidak termasuk AC8; dilaporkan terpisah: p95 44–47 ms dengan 1 request bersamaan, 290–292 ms dengan 4, 548–577 ms dengan 8 (opsi C dan D ditunda) | < 100 ms |
| AC9 | `/recommend` never returns an error or an empty list for an unknown visitor (fallback in `flow.md`) | test passes |
| AC10 | Results reproducible from config and seed | rerun gives same numbers for deterministic models |

## Edge cases

- New visitor with no history and no context. Diterima sebagai batas cold-start (keputusan 2026-12-18, opsi D; `experiments.md`, "Pembeli tanpa history"): mereka mendapat popularitas bergulir 7 hari.
- New visitor with item context (viewing a product page).
- Returning visitor whose history is only views.
- Item in the request that was not in training data.
- Item without a category.
- Very heavy visitors (bot candidates) in training and at request time.
- `k` larger than the number of candidates.

## Open decisions

| ID | Question | Why it matters |
|---|---|---|
| D1 | Does evaluation use the buyer's events inside the test window before the purchase (session context), or only train + validation history? | With history only, about 81% of buyers (pembeli test tanpa event di train + val) get popularity by definition. With session context, item-to-item methods can help them. **Decided 2026-12-17: yes.** Any of the buyer's events strictly before the prediction time (the purchase timestamp) may be used, including test-window session events; nothing at or after it. Same for all models. Rincian 2026-12-17: waktu prediksi = **awal sesi** (jeda > 30 menit memisah sesi) yang berisi pembelian pertama di jendela evaluasi, jadi event di sesi pembelian itu sendiri tidak dipakai; kunjungan sebelumnya, termasuk di jendela test, tetap boleh. Angka dengan waktu prediksi di pembelian pertama dilaporkan sebagai pembanding (`DESIGN.md`, `session-gap.md`). **Keputusan 2026-12-18 (poin 5, pembeli tanpa history):** D1 tidak diubah. Pembeli tanpa event sebelum sesi pembelian diterima sebagai batas cold-start (opsi D). Skenario pembanding dengan waktu prediksi sesudah event pertama sesi pembelian (opsi B) ditunda; bila dikerjakan, angka utama tetap mengikuti D1 (`experiments.md`, "Pembeli tanpa history") |
| D2 | Recall@K denominator: number of bought items, or min(K, bought items)? | Changes the absolute numbers; must be the same for all models. **Diputuskan 2026-12-17:** Recall@10 dihitung per pembeli atas item unik yang ia beli di jendela uji (hit di top-10 dibagi jumlah item unik yang dibeli, bukan min(K, ...)), lalu dirata-rata per pembeli |
| D3 | Remove bots before evaluation too, or only from training? | Affects which buyers count in the test set. **Diputuskan 2026-12-17:** semua pembeli ikut dievaluasi, plus laporan tambahan tanpa visitor di atas 47 event (p99,9 event per visitor, lihat `bot-threshold.md`). Di train, hanya visitor di atas 47 event yang tidak pernah addtocart atau transaction yang dibuang. Rincian 2026-12-17: untuk laporan tambahan, 47 event dihitung di jendela evaluasi itu sendiri |
| D4 | Thresholds marked **to decide** above | Acceptance |

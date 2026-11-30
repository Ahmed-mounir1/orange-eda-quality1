# Orange Quality — Role 4 EDA Fix

**Date:** 2026-11-30 | **Source:** `Role4_EDA_Orange_Quality.ipynb` + `image_features.csv` + `near_duplicate_pairs.csv`
**Method:** greedy pair-aware stratified split, 70/15/15 per class, seed 42.
Random Forest baseline kept identical to the original notebook
(n_estimators=300, class_weight='balanced', seed 42, log1p sharpness transform).

## 1. What was wrong

| Issue | Original | Fixed |
|---|---|---|
| Near-duplicate leakage | 2,103 cross-split pairs; 488/1,958 Test images (24.9%) had a near-twin in Train; 506/1,958 Val (25.8%) | **87 cross-split pairs (2.0%); 24/1,958 Test (1.2%); 25/1,958 Val (1.3%)** |
| Split balance | chi-square p = 1.00, sizes 9,137 / 1,958 / 1,958 | chi-square p = 1.00, sizes **9,137 / 1,958 / 1,958** (exact per-class 70/15/15) |
| Colour rule | Flagged green_orange as abnormal 99.6% of the time | **green_orange excluded** — it is a maturity state, not a defect. Defect flagging unchanged: blackspotted 84.5%, cankered 63.7%, rotten 35.0%, fresh 9.4% (false-flag level) |
| Redundant features | 15 features, several with Spearman \|rho\| >= 0.85 | 7 dropped, **8 kept** (see §3) |

## 2. Why a naive group split was NOT used

Transitive closure over dhash distance <= 2 chains into **two giant components
of 460 and 403 images, spanning 4 classes** (mean_r range 0.45–0.95).
They are chaining artefacts, not true duplicates. Forcing them into one
split wrecked class balance (fresh in Test fell 450 → 318, chi-square p = 0.0).
Instead, images were assigned greedily in near-duplicate-degree order:
an image goes to the split of its already-assigned near-duplicate neighbours
whenever its class quota allows, otherwise to the split with the largest
remaining quota for its class. This keeps 98% of pairs together and
preserves the class mix exactly.

## 3. Baseline, re-measured on the fixed split

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Original (leaky split, 15 features) | 0.9857 | 0.9855 |
| **Fixed split, 15 features** | **0.9837** | **0.9841** |
| Fixed split, 8 reduced features | 0.9770 | 0.9779 |

**Reading:** the leakage inflated accuracy by only ~0.2 points — the
baseline is genuinely strong, not an artefact. The hardest pair is still
blackspotted vs cankered (11 errors in the fixed test set, down from 19).
Green_orange is still perfectly separated (F1 1.00 / 0.999).

**Dropped as redundant (|rho| >= 0.85, kept the more discriminative one):**
mean_v, mean_g, background_ratio, mean_b, dark_ratio, edge_density, brightness.
**Kept (8):** mean_r, mean_h, mean_s, contrast, sharpness, orange_ratio,
green_ratio, brown_ratio.
Cost of the simpler model: −0.7 points accuracy. Use the 15-feature model
for the headline number and the 8-feature model when a simpler, less
correlated model is wanted.

## 4. What is still open (not fixed here)

1. **284 cross-class near-duplicate pairs** — one label in each pair is
   probably wrong. They need manual review; they are in
   `near_duplicate_pairs.csv` (cross_class = True).
2. **131 outlier + 131 blurry images** — listed in the original outputs
   for manual review; rotten_orange has 67 of the 131 outliers.
3. **Grade mapping A / B / Rejected is still provisional** — rejection
   share ranges 8%–77% by scenario; agree it with the AI & CV team.
4. The fixed split changes the splits, so any model trained on the old
   splits must be retrained on `dataset_splits_fixed.csv`.

## 5. Files in this fix

- `dataset_splits_fixed.csv` — 13,053 rows, columns as in
  `image_features.csv` plus `split_fixed` (train/val/test).
- `fix_summary.json` — all numbers above, machine-readable.
- `baseline_classification_report_fixed_full15.csv`
- `baseline_classification_report_fixed_reduced.csv`
- `fix_role4_v2.py` — the full reproducible fix script (seed 42).
- `eda_fix_report.md` — this report.

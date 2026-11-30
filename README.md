# 🍊 Orange Quality — Exploratory Data Analysis (EDA)

Role 4 (EDA) of the Orange Quality team project: exploratory analysis of
**13,053 cleaned orange images in 5 classes**, with a leakage-fixed split
and a re-measured baseline.

| | |
|---|---|
| Classes | `blackspotted`, `cankered`, `fresh`, `green`, `rotten` |
| Images | 13,053 (train 9,137 / val 1,958 / test 1,958) |
| Baseline | Random Forest on colour/texture features |
| **Fixed test accuracy** | **98.37%** (macro-F1 0.9841) |
| Original (leaky split) | 98.57% (macro-F1 0.9855) |

## What this repo contains

- `Role4_EDA_Orange_Quality.ipynb` — the original Role 4 notebook (17 sections,
  23 code cells, all executed, no errors).
- `eda_insights.md` — the auto-generated insights from the original notebook.
- `eda_fix_report.md` — **the fix**: what was wrong, what changed, and what is
  still open. Read this first if you only read one file.
- `src/fix_role4_v2.py` — reproducible fix script (seed 42).
- `data/dataset_splits_fixed.csv` — 13,053 rows with `split_fixed`
  (train/val/test) plus the 15 image features.
- `data/baseline_classification_report_fixed_*.csv` — per-class results on
  the fixed split, full 15-feature and reduced 8-feature models.
- `fix_summary.json` — all key numbers, machine-readable.

## The fix, in short

1. **Leakage:** the original split had 2,103 near-duplicate pairs across
   splits — 24.9% of Test images had a near-twin in Train. The fixed split
   keeps near-duplicates together: **1.2% of Test images (24/1,958)**.
2. **Why not a naive group split:** transitive closure over dhash chains
   into two giant components (460 + 403 images, 4 classes). The fix uses a
   greedy pair-aware stratified split instead, preserving the exact
   70/15/15 class mix (chi-square p = 1.00).
3. **Colour rule:** `green_orange` is a maturity state, not a defect — it
   was 99.6% flagged by the old rule and is now excluded. Defect flagging:
   blackspotted 84.5%, cankered 63.7%, rotten 35.0%, fresh 9.4%.
4. **Redundant features:** 7 dropped (Spearman |rho| >= 0.85), 8 kept.
   The 8-feature model scores 97.7% — a 0.7-point cost for a simpler model.

The leakage inflated accuracy by only ~0.2 points: the baseline is
genuinely strong. Hardest pair remains blackspotted vs cankered.

## Reproduce the fix

```bash
pip install pandas numpy scipy scikit-learn
python src/fix_role4_v2.py
```

Inputs (`image_features.csv`, `near_duplicate_pairs.csv`) are the Role 4
outputs on Google Drive; the script reads them from the working directory.
The dataset images themselves are not in this repo.

## Still open

- 284 cross-class near-duplicate pairs — one label in each pair is probably
  wrong; needs manual review.
- 131 outlier + 131 blurry images for manual review.
- Grade mapping A / B / Rejected is provisional (rejection 8%–77% by
  scenario); to agree with the AI & CV team.

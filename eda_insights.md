# Orange Quality: EDA Insights

## Key findings
- **Dataset size.** 13053 cleaned images in 5 classes, split train 9137, val 1958, test 1958.
- **Class balance.** Largest class is `blackspotted_orange` (3000), smallest is `rotten_orange` (1053). Imbalance ratio 2.85, balance index 0.97 (1 = perfectly balanced).
- **Split quality.** Class mix is consistent across Train / Val / Test (chi-square p = 1.00).
- **Raw data quality.** Role 3 removed 0 images (0.0% of raw images). The highest removal rate was in `blackspotted_orange` (0.0%).
- **Most discriminative features.** `green_ratio` (epsilon² 0.71, large), `sharpness` (epsilon² 0.63, large), `brown_ratio` (epsilon² 0.63, large).
- **Baseline separability.** A simple Random Forest on color/texture features reaches accuracy 0.99 and macro-F1 0.99 on Test. Easiest class: `green_orange` (F1 1.00); hardest: `blackspotted_orange` (F1 0.97). Most confused pair: `blackspotted_orange` vs `cankered_orange` (19 errors).
- **Closest classes in feature space.** `blackspotted` and `cankered` (centroid distance 2.07).
- **Defects.** 7053 images (54.0%) belong to defect classes; `blackspotted_orange` is the largest (42.5% of defects). A two-rule color check flags 84% of blackspotted, 64% of cankered, 35% of rotten versus 9% of fresh.
- **Provisional grading sensitivity.** Rejection share ranges from 8% to 77% depending on the mapping, so the grade rules must be agreed with the AI & CV team.
- **Leakage risk.** 4430 near-duplicate pairs; 488 Test images (24.9%) and 506 Val images have a near-twin in Train. 284 pairs carry different labels.
- **Outliers.** 131 unusual images and 131 very blurry images are listed for manual review.

## Recommendations
1. Use the suggested class weights (see `class_distribution.csv`) or oversample `rotten_orange`, and report macro-F1 and per-class recall, not only accuracy.
2. Rebuild the splits so near-duplicate groups stay together in one split (group-aware split), otherwise Test accuracy will be inflated. Share `near_duplicate_pairs.csv` with Role 3.
3. Manually review near-duplicate pairs with different labels: one of the two labels is probably wrong.
4. Agree the A / B / Rejected rules with the AI & CV team, then replace `GRADE_SCENARIOS` with the final mapping and add a `grade` column to the metadata.
5. Add capture metadata when new data is collected (date, orchard/source, camera, lighting, batch id). Without it the dashboard cannot show trends or compare shipments.
6. Remember that class shares here come from how the dataset was collected, not from real production rates. Real defect rates must come from live sorting data.

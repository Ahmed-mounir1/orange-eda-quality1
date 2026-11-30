"""Fix v2 - greedy pair-aware stratified split.
Why not naive GroupShuffleSplit on transitive components?
Transitive closure over dhash distance<=2 chains into 2 giant components
(460 + 403 images, spanning 4 classes, mean_r 0.45-0.95) - they are NOT
true duplicates, they are chaining artifacts. Forcing them into one split
wrecks class balance (fresh in test fell 450 -> 318, chi2 p=0.0).
So: assign images greedily, in neighbour-degree order, keeping
near-duplicate neighbours in the same split whenever the class quota
allows, while hitting 70/15/15 per class exactly.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

SEED = 42
FEATURES = ["mean_r","mean_g","mean_b","mean_h","mean_s","mean_v","brightness","contrast",
            "sharpness","edge_density","dark_ratio","orange_ratio","green_ratio","brown_ratio","background_ratio"]
CLASSES = ["blackspotted_orange","cankered_orange","fresh_orange","green_orange","rotten_orange"]
BASE = "/home/hatch/workspace/orange_fix"
rng = np.random.default_rng(SEED)

feat = pd.read_csv(f"{BASE}/image_features.csv")
pairs = pd.read_csv(f"{BASE}/near_duplicate_pairs.csv")

# adjacency
neigh = [[] for _ in range(len(feat))]
for a, b in zip(pairs["i"].values, pairs["j"].values):
    neigh[int(a)].append(int(b)); neigh[int(b)].append(int(a))
deg = np.array([len(n) for n in neigh])
print(f"images with >=1 near-duplicate neighbour: {(deg>0).sum()}  max degree: {deg.max()}")

# per-class targets 70/15/15 (largest-remainder rounding)
targets = {}
for c in CLASSES:
    n = int((feat["class"] == c).sum())
    raw = np.array([0.70, 0.15, 0.15]) * n
    base = np.floor(raw).astype(int)
    rem = n - base.sum()
    order = np.argsort(-(raw - base))[:rem]
    base[order] += 1
    targets[c] = {"train": int(base[0]), "val": int(base[1]), "test": int(base[2])}
print("targets:", targets)

assign = np.full(len(feat), -1, dtype=int)  # 0 train 1 val 2 test
names = ["train", "val", "test"]
remaining = {c: dict(targets[c]) for c in CLASSES}
# order: highest degree first, random tie-break
order = np.lexsort((rng.random(len(feat)), -deg))
for idx in order:
    c = feat["class"].iloc[idx]
    # score each split: neighbours already there (x10) + remaining quota share
    scores = []
    for s in range(3):
        if remaining[c][names[s]] <= 0:
            scores.append(-1e9); continue
        nb = sum(1 for j in neigh[idx] if assign[j] == s)
        quota = remaining[c][names[s]] / targets[c][names[s]]
        scores.append(nb * 10 + quota)
    s = int(np.argmax(scores))
    assign[idx] = s
    remaining[c][names[s]] -= 1

feat["split_fixed"] = [names[s] for s in assign]
print(pd.crosstab(feat["split_fixed"], feat["class"]))
ct = pd.crosstab(feat["split_fixed"], feat["class"])
chi2, p, _, _ = stats.chi2_contingency(ct)
print(f"split chi2 p={p:.4f}  sizes={feat['split_fixed'].value_counts().to_dict()}")

# leakage on fixed split
split_of = feat["split_fixed"].values
cross = 0; test_twin = set(); val_twin = set()
for a, b in zip(pairs["i"].values, pairs["j"].values):
    sa, sb = split_of[int(a)], split_of[int(b)]
    if sa != sb:
        cross += 1
        if {sa, sb} == {"train", "test"}:
            test_twin.add(int(a) if sa == "test" else int(b))
        if {sa, sb} == {"train", "val"}:
            val_twin.add(int(a) if sa == "val" else int(b))
print(f"FIXED: cross-split pairs={cross} / {len(pairs)} ({cross/len(pairs)*100:.1f}%)  "
      f"test images with train twin={len(test_twin)} / 1958 ({len(test_twin)/1958*100:.1f}%, was 24.9%)  "
      f"val images with train twin={len(val_twin)} / 1958 ({len(val_twin)/1958*100:.1f}%, was 25.8%)")
feat.to_csv(f"{BASE}/dataset_splits_fixed.csv", index=False)

def model_matrix(frame, feats):
    X = frame[feats].copy()
    if "sharpness" in feats:
        X["sharpness"] = np.log1p(X["sharpness"] * 1000)
    return X

def run_baseline(feats, label):
    tr = feat[feat["split_fixed"] == "train"]; te = feat[feat["split_fixed"] == "test"]
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
    rf.fit(model_matrix(tr, feats), tr["class"])
    pred = rf.predict(model_matrix(te, feats))
    acc = accuracy_score(te["class"], pred); f1 = f1_score(te["class"], pred, average="macro", labels=CLASSES)
    rep = pd.DataFrame(classification_report(te["class"], pred, labels=CLASSES, output_dict=True, zero_division=0)).T
    cm = confusion_matrix(te["class"], pred, labels=CLASSES)
    print(f"\n[{label}] n_features={len(feats)} TEST accuracy={acc:.4f} macro-F1={f1:.4f}")
    print(rep.round(3).to_string())
    print("confusion:\n", cm)
    # most confused pair
    off = cm.copy(); np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    print(f"most confused: {CLASSES[i]} vs {CLASSES[j]} = {off[i,j]} errors")
    rep.to_csv(f"{BASE}/baseline_classification_report_fixed_{label}.csv")
    return acc, f1

acc_full, f1_full = run_baseline(FEATURES, "full15")

# redundant features (same rule as v1)
corr = feat[FEATURES].corr(method="spearman")
rows = []
N, K = len(feat), len(CLASSES)
for f in FEATURES:
    gr = [feat.loc[feat["class"] == c, f].dropna().values for c in CLASSES]
    H, _ = stats.kruskal(*gr)
    rows.append({"feature": f, "epsilon_sq": max((H - K + 1) / (N - K), 0)})
kw = pd.DataFrame(rows).set_index("feature")["epsilon_sq"]
pc = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().rename("rho").reset_index()
pc.columns = ["feature_1", "feature_2", "rho"]
strong = pc[pc["rho"].abs() >= 0.85].sort_values("rho", key=abs, ascending=False)
dropped = []
for _, r in strong.iterrows():
    f1_, f2_ = r["feature_1"], r["feature_2"]
    if f1_ in dropped or f2_ in dropped: continue
    dropped.append(f1_ if kw[f1_] < kw[f2_] else f2_)
reduced = [f for f in FEATURES if f not in dropped]
print(f"\ndropped={dropped}\nreduced={reduced}")
acc_red, f1_red = run_baseline(reduced, "reduced")

# fixed colour rule
ref = feat[feat["class"] == "fresh_orange"]
thr = {f: float(ref[f].quantile(0.95)) for f in ["dark_ratio", "brown_ratio"]}
rule = lambda x: (x["dark_ratio"] > thr["dark_ratio"]) | (x["brown_ratio"] > thr["brown_ratio"])
detect = {c: float(rule(feat[feat["class"] == c]).mean() * 100)
          for c in ["blackspotted_orange", "cankered_orange", "rotten_orange", "fresh_orange"]}
print(f"\ncolour thresholds: {thr}\nfixed flagged %: {detect}")

summary = {
    "total_images": int(len(feat)),
    "method": "greedy pair-aware stratified split (70/15/15 per class), seed 42. Naive transitive grouping rejected: 2 giant chained components of 460 and 403 images spanning 4 classes.",
    "fixed_split_sizes": {s: int((feat["split_fixed"] == s).sum()) for s in names},
    "split_chi2_p": round(float(p), 4),
    "cross_split_near_duplicate_pairs": int(cross),
    "cross_split_pairs_percent": round(float(cross / len(pairs) * 100), 1),
    "test_images_with_train_twin": int(len(test_twin)),
    "test_images_with_train_twin_percent": round(float(len(test_twin) / 1958 * 100), 1),
    "val_images_with_train_twin": int(len(val_twin)),
    "val_images_with_train_twin_percent": round(float(len(val_twin) / 1958 * 100), 1),
    "original_baseline_accuracy": 0.9857, "original_baseline_macro_f1": 0.9855,
    "original_test_twin_percent": 24.9, "original_val_twin_percent": 25.8,
    "fixed_baseline_full15_accuracy": round(float(acc_full), 4),
    "fixed_baseline_full15_macro_f1": round(float(f1_full), 4),
    "fixed_baseline_reduced_accuracy": round(float(acc_red), 4),
    "fixed_baseline_reduced_macro_f1": round(float(f1_red), 4),
    "dropped_redundant_features": dropped, "reduced_features": reduced,
    "colour_rule_thresholds": thr,
    "colour_rule_flagged_percent_fixed": {k: round(v, 1) for k, v in detect.items()},
}
json.dump(summary, open(f"{BASE}/fix_summary.json", "w"), indent=2)
print("\nSUMMARY:", json.dumps(summary, indent=2))

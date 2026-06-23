#!/usr/bin/env python3
"""
ratings_model.py

Adds Liquipedia Glicko-2 rating disparity (radiant_rating - dire_rating) as a
second feature alongside stratz_synergy_score.

Reports:
  1. Contribution of rating_diff alone to win rate (calibration + coefficient)
  2. Combined model (synergy + rating_diff) vs single-feature baselines — full dataset
  3. Same analysis restricted to BLAST Slam 7 only
"""

import csv, pickle
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import log_loss, brier_score_loss

CSV_PATH   = Path("match_data_tier1_pro_with_ratings.csv")
MODEL_PATH = Path("ratings_model_tier1_pro.pkl")

# ── Load ──────────────────────────────────────────────────────────────────────

rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
valid = [r for r in rows
         if r["stratz_synergy_score"] and r["radiant_rating"] and r["dire_rating"]
         and r["radiant_win"] != ""]

synergy   = np.array([float(r["stratz_synergy_score"]) for r in valid])
rating_diff = np.array([float(r["radiant_rating"]) - float(r["dire_rating"]) for r in valid])
y           = np.array([int(r["radiant_win"]) for r in valid])
regions     = np.array([r["region"] for r in valid])

print(f"Full dataset: {len(y)} games  |  radiant win rate: {y.mean():.1%}")
print(f"Rating diff range: {rating_diff.min():.0f} to {rating_diff.max():.0f}  "
      f"(mean {rating_diff.mean():.1f}, std {rating_diff.std():.1f})")

# ── Helper ────────────────────────────────────────────────────────────────────

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cv_metrics(X, y):
    m = LogisticRegression(max_iter=1000)
    acc   = cross_val_score(m, X, y, cv=cv, scoring="accuracy").mean()
    ll    = -cross_val_score(m, X, y, cv=cv, scoring="neg_log_loss").mean()
    brier = -cross_val_score(m, X, y, cv=cv, scoring="neg_brier_score").mean()
    return acc, ll, brier

def calibration_table(feature, y, label, n_bins=5):
    edges = np.percentile(feature, np.linspace(0, 100, n_bins + 1))
    print(f"\n  Calibration by {label} quintile:")
    print(f"  {'Range':>22}   {'N':>4}   {'Radiant win rate':>17}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (feature >= lo) & (feature <= hi)
        n    = mask.sum()
        rate = y[mask].mean() if n else float("nan")
        print(f"  [{lo:8.1f}, {hi:8.1f}]   {n:>4}   {rate:>17.1%}")

def fit_report(X, y, feature_names, label=""):
    m = LogisticRegression(max_iter=1000)
    m.fit(X, y)
    terms = "  +  ".join(f"{c:+.5f}*{n}" for c, n in zip(m.coef_[0], feature_names))
    print(f"  P(radiant_win) = sigmoid({terms}  {m.intercept_[0]:+.5f})")
    return m

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Rating diff alone: how much does each point of Glicko difference
#             shift the win rate?
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("SECTION 1 — Rating disparity contribution (full tier-1 dataset)")
print("="*70)

calibration_table(rating_diff, y, "rating_diff (radiant - dire)")

X_rd = rating_diff.reshape(-1, 1)
m_rd = LogisticRegression(max_iter=1000)
m_rd.fit(X_rd, y)
coef_rd = m_rd.coef_[0][0]
print(f"\n  Fitted:  P(radiant_win) = sigmoid({coef_rd:+.6f} * rating_diff  {m_rd.intercept_[0]:+.5f})")
print(f"  Interpretation: +100 pts Glicko advantage => win prob shifts by "
      f"{(1/(1+np.exp(-(coef_rd*100))) - 0.5)*100:+.1f}pp at even odds")

acc_rd, ll_rd, br_rd = cv_metrics(X_rd, y)
print(f"  5-fold CV  accuracy={acc_rd:.3f}  log-loss={ll_rd:.3f}  brier={br_rd:.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Combined model: synergy + rating_diff
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("SECTION 2 — Combined model vs baselines (full tier-1 dataset)")
print("="*70)

X_sy = synergy.reshape(-1, 1)
X_both = np.column_stack([synergy, rating_diff])

baseline_ll    = log_loss(y, np.full(len(y), y.mean()))
baseline_brier = brier_score_loss(y, np.full(len(y), y.mean()))

acc_sy, ll_sy, br_sy     = cv_metrics(X_sy, y)
acc_bo, ll_bo, br_bo     = cv_metrics(X_both, y)

print(f"\n  {'Model':<30}  {'Accuracy':>9}  {'Log-loss':>10}  {'Brier':>8}")
print(f"  {'-'*30}  {'-'*9}  {'-'*10}  {'-'*8}")
print(f"  {'Baseline (always radiant)':<30}  {y.mean():>9.3f}  {baseline_ll:>10.3f}  {baseline_brier:>8.3f}")
print(f"  {'Synergy score only':<30}  {acc_sy:>9.3f}  {ll_sy:>10.3f}  {br_sy:>8.3f}")
print(f"  {'Rating diff only':<30}  {acc_rd:>9.3f}  {ll_rd:>10.3f}  {br_rd:>8.3f}")
print(f"  {'Synergy + rating diff':<30}  {acc_bo:>9.3f}  {ll_bo:>10.3f}  {br_bo:>8.3f}")

print("\n  Combined model coefficients:")
m_both = fit_report(X_both, y, ["synergy", "rating_diff"])

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — BLAST Slam 7 only
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*70)
print("SECTION 3 — BLAST Slam 7 only")
print("="*70)

mask_b7 = regions == "BLAST Slam 7"
sy_b7   = synergy[mask_b7]
rd_b7   = rating_diff[mask_b7]
y_b7    = y[mask_b7]

print(f"\n  Games: {mask_b7.sum()}  |  radiant win rate: {y_b7.mean():.1%}")
print(f"  Rating diff range: {rd_b7.min():.0f} to {rd_b7.max():.0f}  "
      f"(mean {rd_b7.mean():.1f}, std {rd_b7.std():.1f})")

calibration_table(rd_b7, y_b7, "rating_diff — BLAST Slam 7")

X_rd_b7   = rd_b7.reshape(-1, 1)
X_sy_b7   = sy_b7.reshape(-1, 1)
X_both_b7 = np.column_stack([sy_b7, rd_b7])

# Use 5-fold CV if enough data, else report in-sample
n_b7 = mask_b7.sum()
cv_b7 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cv_or_insample(X, y, label):
    if len(y) >= 50:
        acc   = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=cv_b7, scoring="accuracy").mean()
        ll    = -cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=cv_b7, scoring="neg_log_loss").mean()
        brier = -cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=cv_b7, scoring="neg_brier_score").mean()
        tag = "5-fold CV"
    else:
        m = LogisticRegression(max_iter=1000).fit(X, y)
        probs = m.predict_proba(X)[:, 1]
        acc   = (m.predict(X) == y).mean()
        ll    = log_loss(y, probs)
        brier = brier_score_loss(y, probs)
        tag = "in-sample"
    return acc, ll, brier, tag

acc_sy_b7, ll_sy_b7, br_sy_b7, tag = cv_or_insample(X_sy_b7,   y_b7, "synergy")
acc_rd_b7, ll_rd_b7, br_rd_b7, _   = cv_or_insample(X_rd_b7,   y_b7, "rating_diff")
acc_bo_b7, ll_bo_b7, br_bo_b7, _   = cv_or_insample(X_both_b7, y_b7, "both")

bl_ll_b7    = log_loss(y_b7, np.full(len(y_b7), y_b7.mean()))
bl_brier_b7 = brier_score_loss(y_b7, np.full(len(y_b7), y_b7.mean()))

print(f"\n  [{tag}]")
print(f"  {'Model':<30}  {'Accuracy':>9}  {'Log-loss':>10}  {'Brier':>8}")
print(f"  {'-'*30}  {'-'*9}  {'-'*10}  {'-'*8}")
print(f"  {'Baseline':<30}  {y_b7.mean():>9.3f}  {bl_ll_b7:>10.3f}  {bl_brier_b7:>8.3f}")
print(f"  {'Synergy only':<30}  {acc_sy_b7:>9.3f}  {ll_sy_b7:>10.3f}  {br_sy_b7:>8.3f}")
print(f"  {'Rating diff only':<30}  {acc_rd_b7:>9.3f}  {ll_rd_b7:>10.3f}  {br_rd_b7:>8.3f}")
print(f"  {'Synergy + rating diff':<30}  {acc_bo_b7:>9.3f}  {ll_bo_b7:>10.3f}  {br_bo_b7:>8.3f}")

print("\n  BLAST Slam 7 combined model coefficients:")
fit_report(X_both_b7, y_b7, ["synergy", "rating_diff"])

# ── Save combined full-dataset model ─────────────────────────────────────────

with MODEL_PATH.open("wb") as f:
    pickle.dump(m_both, f)
print(f"\nModel saved to {MODEL_PATH}")

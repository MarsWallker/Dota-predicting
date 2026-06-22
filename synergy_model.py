#!/usr/bin/env python3
"""
synergy_model.py

Logistic regression: stratz_synergy_score → P(radiant_win)

Fits a sigmoid curve to the data, reports cross-validated metrics,
and saves the fitted model alongside the CSV.

Usage:
    python synergy_model.py                                   # tier 2 default
    python synergy_model.py --file match_data_tier1_pro.csv  # tier 1
"""

import csv, pickle, sys
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import log_loss, brier_score_loss

_file_arg  = next((sys.argv[i+1] for i, a in enumerate(sys.argv) if a == "--file" and i+1 < len(sys.argv)), None)
CSV_PATH   = Path(_file_arg) if _file_arg else Path("match_data_tier2_pro.csv")
MODEL_PATH = CSV_PATH.with_name(CSV_PATH.stem.replace("match_data", "synergy_model") + ".pkl")

# ── Load data ─────────────────────────────────────────────────────────────────

rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
valid = [
    (float(r["stratz_synergy_score"]), int(r["radiant_win"]))
    for r in rows
    if r["stratz_synergy_score"] != "" and r["radiant_win"] != ""
]

X = np.array([[score] for score, _ in valid])
y = np.array([win   for _, win   in valid])

print(f"Dataset:          {len(y)} games")
print(f"Radiant win rate: {y.mean():.1%}")
print(f"Score range:      {X.min():.2f}  to  {X.max():.2f}  (mean {X.mean():.2f}, std {X.std():.2f})")

# ── Fit ───────────────────────────────────────────────────────────────────────

model = LogisticRegression()
model.fit(X, y)

coef      = model.coef_[0][0]
intercept = model.intercept_[0]
print(f"\nFitted model:")
print(f"  P(radiant_win) = sigmoid({coef:+.5f} * score  {intercept:+.5f})")
print(f"  Score at 50%:   {-intercept / coef:.2f}")

# ── Cross-validated metrics ───────────────────────────────────────────────────

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
acc  = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
ll   = -cross_val_score(model, X, y, cv=cv, scoring="neg_log_loss").mean()
brier = -cross_val_score(model, X, y, cv=cv, scoring="neg_brier_score").mean()

print(f"\n5-fold cross-validated metrics:")
print(f"  Accuracy:     {acc:.3f}")
print(f"  Log-loss:     {ll:.3f}  (baseline = {log_loss(y, np.full_like(y, y.mean(), dtype=float)):.3f})")
print(f"  Brier score:  {brier:.3f}  (baseline = {brier_score_loss(y, np.full_like(y, y.mean(), dtype=float)):.3f})")

# ── Calibration table ─────────────────────────────────────────────────────────

probs = model.predict_proba(X)[:, 1]
scores_flat = X[:, 0]
edges = np.percentile(scores_flat, [0, 20, 40, 60, 80, 100])

print(f"\nCalibration (quintile buckets):")
print(f"  {'Score range':>20}   {'N':>4}   {'Actual':>8}   {'Predicted':>10}")
for lo, hi in zip(edges[:-1], edges[1:]):
    mask = (scores_flat >= lo) & (scores_flat <= hi)
    n       = mask.sum()
    actual  = y[mask].mean()
    pred    = probs[mask].mean()
    print(f"  [{lo:7.2f}, {hi:7.2f}]   {n:>4}   {actual:>8.1%}   {pred:>10.1%}")

# ── Save ──────────────────────────────────────────────────────────────────────

with MODEL_PATH.open("wb") as f:
    pickle.dump(model, f)
print(f"\nModel saved to {MODEL_PATH}")

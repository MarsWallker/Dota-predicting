"""
blast7_analysis.py
Deep analysis of model prediction capability on BLAST Slam 7,
where the Liquipedia Glicko-2 ratings are temporally valid.
"""
import csv
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, LeaveOneOut
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from sklearn.calibration import calibration_curve

CSV_PATH = Path("match_data_tier1_pro_with_ratings.csv")

rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
b7   = [r for r in rows
        if r["region"] == "BLAST Slam 7"
        and r["stratz_synergy_score"] and r["radiant_rating"] and r["dire_rating"]
        and r["radiant_win"] != ""]

synergy     = np.array([float(r["stratz_synergy_score"]) for r in b7])
rating_diff = np.array([float(r["radiant_rating"]) - float(r["dire_rating"]) for r in b7])
y           = np.array([int(r["radiant_win"]) for r in b7])

n = len(y)
baseline = y.mean()
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

X_sy   = synergy.reshape(-1, 1)
X_rd   = rating_diff.reshape(-1, 1)
X_both = np.column_stack([synergy, rating_diff])

print(f"BLAST Slam 7 — {n} games  |  radiant win rate: {baseline:.1%}")
print(f"Synergy:     range [{synergy.min():.1f}, {synergy.max():.1f}]  mean {synergy.mean():.1f}  std {synergy.std():.1f}")
print(f"Rating diff: range [{rating_diff.min():.0f}, {rating_diff.max():.0f}]  mean {rating_diff.mean():.1f}  std {rating_diff.std():.1f}")

# ── Full CV metrics table ──────────────────────────────────────────────────────

def cv_all(X, y, cv):
    m = LogisticRegression(max_iter=1000)
    acc   = cross_val_score(m, X, y, cv=cv, scoring="accuracy").mean()
    ll    = -cross_val_score(m, X, y, cv=cv, scoring="neg_log_loss").mean()
    brier = -cross_val_score(m, X, y, cv=cv, scoring="neg_brier_score").mean()
    auc   = cross_val_score(m, X, y, cv=cv, scoring="roc_auc").mean()
    return acc, ll, brier, auc

bl_ll    = log_loss(y, np.full(n, baseline))
bl_brier = brier_score_loss(y, np.full(n, baseline))

print("\n--- 5-fold CV metrics ---")
print(f"  {'Model':<26}  {'Acc':>6}  {'Log-loss':>9}  {'Brier':>7}  {'AUC':>7}")
print(f"  {'-'*26}  {'-'*6}  {'-'*9}  {'-'*7}  {'-'*7}")
print(f"  {'Baseline':<26}  {baseline:>6.3f}  {bl_ll:>9.3f}  {bl_brier:>7.3f}  {'n/a':>7}")
for label, X in [("Synergy only", X_sy), ("Rating diff only", X_rd), ("Synergy + rating diff", X_both)]:
    acc, ll, brier, auc = cv_all(X, y, cv5)
    print(f"  {label:<26}  {acc:>6.3f}  {ll:>9.3f}  {brier:>7.3f}  {auc:>7.3f}")

# ── Fit combined model in-sample for diagnostics ──────────────────────────────

m = LogisticRegression(max_iter=1000).fit(X_both, y)
probs = m.predict_proba(X_both)[:, 1]
preds = m.predict(X_both)

c_sy, c_rd = m.coef_[0]
print(f"\n--- Combined model (in-sample fit) ---")
print(f"  sigmoid({c_sy:+.5f}*synergy  +  {c_rd:+.5f}*rating_diff  {m.intercept_[0]:+.5f})")
print(f"  Synergy:     +10 pts => {(1/(1+np.exp(-(c_sy*10+m.intercept_[0]))) - 1/(1+np.exp(-m.intercept_[0])))*100:+.2f}pp")
print(f"  Rating diff: +100 pts => {(1/(1+np.exp(-(c_rd*100+m.intercept_[0]))) - 1/(1+np.exp(-m.intercept_[0])))*100:+.2f}pp")

# ── Calibration: predicted probability bands vs actual win rate ────────────────

print("\n--- Calibration: predicted probability vs actual win rate ---")
print(f"  {'Predicted band':<22}  {'N':>4}  {'Actual win rate':>16}  {'Avg predicted':>14}")
edges = [0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 1.01]
labels = ["<30%", "30-40%", "40-50%", "50-60%", "60-70%", ">70%"]
for lo, hi, lbl in zip(edges[:-1], edges[1:], labels):
    mask = (probs >= lo) & (probs < hi)
    if mask.sum() == 0:
        continue
    print(f"  {lbl:<22}  {mask.sum():>4}  {y[mask].mean():>16.1%}  {probs[mask].mean():>14.1%}")

# ── Rating diff bands: accuracy and win rates ──────────────────────────────────

print("\n--- Rating diff quintile breakdown ---")
print(f"  {'Rating diff band':<26}  {'N':>4}  {'Radiant WR':>11}  {'Model acc':>10}  {'Avg prob':>9}")
edges_rd = np.percentile(rating_diff, [0, 20, 40, 60, 80, 100])
for lo, hi in zip(edges_rd[:-1], edges_rd[1:]):
    mask = (rating_diff >= lo) & (rating_diff <= hi)
    n_b = mask.sum()
    if n_b == 0: continue
    wr   = y[mask].mean()
    acc  = (preds[mask] == y[mask]).mean()
    avgp = probs[mask].mean()
    print(f"  [{lo:6.0f} to {hi:6.0f}]{' ':<10}  {n_b:>4}  {wr:>11.1%}  {acc:>10.1%}  {avgp:>9.1%}")

# ── Win rate by combined score (synergy + scaled rating_diff) ─────────────────

print("\n--- Predicted probability distribution ---")
buckets = [(0.0,0.35,"Strong dire"), (0.35,0.45,"Lean dire"), (0.45,0.55,"Toss-up"),
           (0.55,0.65,"Lean radiant"), (0.65,1.01,"Strong radiant")]
print(f"  {'Prediction':<18}  {'N':>4}  {'Actual radiant WR':>18}  {'Model correct':>14}")
for lo, hi, lbl in buckets:
    mask = (probs >= lo) & (probs < hi)
    if mask.sum() == 0: continue
    wr  = y[mask].mean()
    # "correct" = model's directional call matched outcome
    call_radiant = probs[mask] >= 0.5
    correct = ((call_radiant & (y[mask]==1)) | (~call_radiant & (y[mask]==0))).mean()
    print(f"  {lbl:<18}  {mask.sum():>4}  {wr:>18.1%}  {correct:>14.1%}")

# ── Marginal contribution of synergy on top of rating_diff ────────────────────

print("\n--- Marginal contribution of synergy (BLAST Slam 7) ---")
acc_rd_only, ll_rd_only, brier_rd_only, auc_rd_only = cv_all(X_rd, y, cv5)
acc_both,    ll_both,    brier_both,    auc_both    = cv_all(X_both, y, cv5)
print(f"  Rating diff alone:        acc={acc_rd_only:.3f}  AUC={auc_rd_only:.3f}  log-loss={ll_rd_only:.3f}")
print(f"  + synergy:                acc={acc_both:.3f}  AUC={auc_both:.3f}  log-loss={ll_both:.3f}")
print(f"  Synergy marginal gain:    acc={acc_both-acc_rd_only:+.3f}  AUC={auc_both-auc_rd_only:+.3f}  log-loss={ll_both-ll_rd_only:+.3f}")

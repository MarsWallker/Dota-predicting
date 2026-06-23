import csv, json, gzip, re, urllib.request, datetime, time
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression

TOKEN = Path(".env").read_text().split("=", 1)[1].strip()

def stratz(query, variables=None):
    time.sleep(3.5)
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    req  = urllib.request.Request("https://api.stratz.com/graphql", data=body, headers={
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type": "application/json",
        "User-Agent": "dota-predict-research/1.0",
    })
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())

rows = list(csv.DictReader(open("match_data_tier1_pro_with_ratings.csv", encoding="utf-8")))
b7 = [r for r in rows if r["region"] == "BLAST Slam 7"
      and r["stratz_synergy_score"] and r["radiant_rating"] and r["dire_rating"]]

resp  = stratz("query($id:Long!){match(id:$id){startDateTime}}", {"id": 8825996999})
start = datetime.datetime.utcfromtimestamp(
    resp["data"]["match"]["startDateTime"]).date()

url = ("https://liquipedia.net/dota2/api.php"
       "?action=parse&oldid=2377167&prop=text&format=json")
req = urllib.request.Request(url, headers={
    "User-Agent": "DotaResearchBot/1.0 (roman.drobyazko@gmail.com)",
    "Accept-Encoding": "gzip",
})
with urllib.request.urlopen(req, timeout=20) as r:
    html = json.loads(gzip.decompress(r.read()))["parse"]["text"]["*"]

ALIASES = {"aurora": "aurora gaming", "nigma": "nigma galaxy",
           "heroic": "lgd gaming", "south america rejects": "playtime"}

team_ids = {}
for pat in [r'&#95;&#95;row--body">', r'&#95;&#95;row--even">']:
    for block in re.split(pat, html)[1:]:
        id_m   = re.search(r'data-ranking-table-id="(\d+)"', block)
        team_m = re.search(r'data-ranking-table-cell="team".*?title="([^"]+)"', block, re.DOTALL)
        if id_m and team_m:
            team_ids[int(id_m.group(1))] = team_m.group(1).strip()

history = {}
week_dates = None
for block in re.split(r'data-ranking-table="graph-row"', html)[1:]:
    id_m = re.search(r'data-ranking-table-id="(\d+)"', block)
    if not id_m:
        continue
    rid  = int(id_m.group(1))
    team = team_ids.get(rid)
    if not team:
        continue
    for tmpl in re.findall(r'<template[^>]*charts-chart[^>]*>(.*?)</template>',
                           block, re.DOTALL):
        try:
            chart = json.loads(tmpl.strip())
        except Exception:
            continue
        if chart.get("series", [{}])[0].get("name") == "Points":
            dates = [datetime.datetime.strptime(f"{d} 2026", "%b %d %Y").date()
                     for d in chart["xAxis"]["data"]]
            history[team] = {
                "dates": dates,
                "points": [float(p) for p in chart["series"][0]["data"]],
            }
            if week_dates is None:
                week_dates = dates

history["Team Yandex"] = {"dates": list(week_dates), "points": [1786.0] * 5}

def resolve(name):
    k = name.strip().lower()
    k = ALIASES.get(k, k)
    return k.title().replace("Lgd", "LGD").replace("Og", "OG") \
           .replace("Mouz", "MOUZ").replace("Rekonix", "REKONIX") \
           .replace("Parivision", "PARIVISION").replace("1W", "1w")

hist_lower = {k.lower(): v for k, v in history.items()}

def pre_pts(name, before):
    h = hist_lower.get(resolve(name).lower())
    if not h:
        return None
    best = None
    for d, p in zip(h["dates"], h["points"]):
        if d < before:
            best = p
    if best is None:
        for d, p in zip(h["dates"], h["points"]):
            best = p
            break
    return best

pre_rd, valid_y = [], []
for row in b7:
    rp = pre_pts(row["team_radiant"], start)
    dp = pre_pts(row["team_dire"],    start)
    if rp is not None and dp is not None:
        pre_rd.append(rp - dp)
        valid_y.append(int(row["radiant_win"]))

pre_rd  = np.array(pre_rd)
valid_y = np.array(valid_y)

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

# Build full dataset with synergy
pre_rd_full, valid_y_full, synergy_full = [], [], []
for row in b7:
    rp = pre_pts(row["team_radiant"], start)
    dp = pre_pts(row["team_dire"],    start)
    if rp is not None and dp is not None and row["stratz_synergy_score"]:
        pre_rd_full.append(rp - dp)
        valid_y_full.append(int(row["radiant_win"]))
        synergy_full.append(float(row["stratz_synergy_score"]))

pre_rd_full  = np.array(pre_rd_full)
valid_y_full = np.array(valid_y_full)
synergy_full = np.array(synergy_full)
n_full       = len(valid_y_full)

# ── Threshold: |synergy| > 20 ────────────────────────────────────────────────
THRESH = 20
strong = np.abs(synergy_full) > THRESH
weak   = ~strong

rd_s = pre_rd_full[strong];  sy_s = synergy_full[strong];  y_s = valid_y_full[strong]
rd_w = pre_rd_full[weak];                                   y_w = valid_y_full[weak]

print(f"Full dataset: {n_full} games  |  radiant WR: {valid_y_full.mean():.1%}")
print(f"|synergy| >  {THRESH}: {strong.sum()} games  |  WR: {y_s.mean():.1%}"
      f"  synergy range [{sy_s.min():.1f}, {sy_s.max():.1f}]")
print(f"|synergy| <= {THRESH}: {weak.sum()} games   |  WR: {y_w.mean():.1%}")
print()

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cv_m(X, y):
    m   = LogisticRegression(max_iter=1000)
    acc = cross_val_score(m, X, y, cv=cv5, scoring="accuracy").mean()
    auc = cross_val_score(m, X, y, cv=cv5, scoring="roc_auc").mean()
    ll  = -cross_val_score(m, X, y, cv=cv5, scoring="neg_log_loss").mean()
    return acc, auc, ll

# ── Baseline: rating_diff only across all 91 games ───────────────────────────
acc_rd_all, auc_rd_all, ll_rd_all = cv_m(pre_rd_full.reshape(-1, 1), valid_y_full)
bl_ll = log_loss(valid_y_full, np.full(n_full, valid_y_full.mean()))

print(f"  {'Model (full dataset)':<36}  {'Acc':>6}  {'AUC':>6}  {'Log-loss':>9}")
print(f"  {'-'*36}  {'-'*6}  {'-'*6}  {'-'*9}")
print(f"  {'Baseline (always radiant)':<36}  {valid_y_full.mean():>6.3f}  {'n/a':>6}  {bl_ll:>9.3f}")
print(f"  {'Rating diff only':<36}  {acc_rd_all:>6.3f}  {auc_rd_all:>6.3f}  {ll_rd_all:>9.3f}")

# ── Selective strategy: leave-one-out CV to get per-game probabilities ────────
# For each game, use rating_diff+synergy if |synergy|>20, else rating_diff only.
# Evaluated via 5-fold CV: train both sub-models on the training fold,
# predict test games with the appropriate sub-model.
from sklearn.model_selection import StratifiedKFold

probs_selective = np.zeros(n_full)
preds_selective = np.zeros(n_full, dtype=int)

for train_idx, test_idx in cv5.split(pre_rd_full, valid_y_full):
    # Sub-model A: rating_diff + synergy, trained on strong-synergy training games
    tr_strong = train_idx[np.abs(synergy_full[train_idx]) > THRESH]
    # Sub-model B: rating_diff only, trained on all training games (more data)
    X_tr_all = pre_rd_full[train_idx].reshape(-1, 1)

    m_all  = LogisticRegression(max_iter=1000).fit(X_tr_all, valid_y_full[train_idx])

    if len(tr_strong) >= 10:
        X_tr_s = np.column_stack([pre_rd_full[tr_strong], synergy_full[tr_strong]])
        m_strong = LogisticRegression(max_iter=1000).fit(X_tr_s, valid_y_full[tr_strong])
    else:
        m_strong = m_all  # fall back if too few training examples

    for i in test_idx:
        if np.abs(synergy_full[i]) > THRESH and m_strong is not m_all:
            p = m_strong.predict_proba(
                np.array([[pre_rd_full[i], synergy_full[i]]]))[0, 1]
        else:
            p = m_all.predict_proba(
                np.array([[pre_rd_full[i]]]))[0, 1]
        probs_selective[i] = p
        preds_selective[i] = int(p >= 0.5)

acc_sel = (preds_selective == valid_y_full).mean()
auc_sel = roc_auc_score(valid_y_full, probs_selective)
ll_sel  = log_loss(valid_y_full, probs_selective)

print(f"  {'Selective (rd+syn where |syn|>20)':<36}  {acc_sel:>6.3f}  {auc_sel:>6.3f}  {ll_sel:>9.3f}")

# ── Strong-synergy subset alone ───────────────────────────────────────────────
print(f"\n  --- Strong synergy subset ({strong.sum()} games, |syn| > {THRESH}) ---")
acc_s_rd, auc_s_rd, ll_s_rd = cv_m(rd_s.reshape(-1, 1), y_s)
acc_s_sy, auc_s_sy, ll_s_sy = cv_m(sy_s.reshape(-1, 1), y_s)
acc_s_bo, auc_s_bo, ll_s_bo = cv_m(np.column_stack([rd_s, sy_s]), y_s)
bl_s = log_loss(y_s, np.full(len(y_s), y_s.mean()))

print(f"  {'Model':<36}  {'Acc':>6}  {'AUC':>6}  {'Log-loss':>9}")
print(f"  {'-'*36}  {'-'*6}  {'-'*6}  {'-'*9}")
print(f"  {'Baseline':<36}  {y_s.mean():>6.3f}  {'n/a':>6}  {bl_s:>9.3f}")
print(f"  {'Rating diff only':<36}  {acc_s_rd:>6.3f}  {auc_s_rd:>6.3f}  {ll_s_rd:>9.3f}")
print(f"  {'Synergy only':<36}  {acc_s_sy:>6.3f}  {auc_s_sy:>6.3f}  {ll_s_sy:>9.3f}")
print(f"  {'Rating diff + synergy':<36}  {acc_s_bo:>6.3f}  {auc_s_bo:>6.3f}  {ll_s_bo:>9.3f}")

print(f"\n  Marginal synergy lift (in strong-synergy games):")
print(f"    Acc: {acc_s_bo-acc_s_rd:+.3f}   AUC: {auc_s_bo-auc_s_rd:+.3f}   Log-loss: {ll_s_bo-ll_s_rd:+.3f}")

m_s_both = LogisticRegression(max_iter=1000).fit(np.column_stack([rd_s, sy_s]), y_s)
c_rd_s, c_sy_s = m_s_both.coef_[0]
print(f"\n  Coefficients (strong-synergy games):")
print(f"    rating_diff={c_rd_s:+.5f}  synergy={c_sy_s:+.5f}  intercept={m_s_both.intercept_[0]:+.5f}")

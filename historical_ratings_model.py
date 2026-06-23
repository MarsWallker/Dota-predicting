"""
historical_ratings_model.py

Uses per-team Glicko-2 points history from Liquipedia to assign each match
the rating the teams had BEFORE their tournament started, then builds
per-tournament prediction models.

Steps:
  1. Query Stratz for the start date of the earliest match per tournament
  2. Parse weekly points history per team from Liquipedia chart JSON
  3. For each match assign the pre-tournament snapshot rating
  4. Build and compare models per tournament
"""
import csv, datetime, gzip, json, re, time, urllib.request
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import log_loss, brier_score_loss

TOKEN    = Path(".env").read_text().split("=", 1)[1].strip()
ENDPOINT = "https://api.stratz.com/graphql"

# ── helpers ───────────────────────────────────────────────────────────────────

def stratz(query, variables=None):
    time.sleep(3.5)
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    req  = urllib.request.Request(ENDPOINT, data=body, headers={
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type":  "application/json",
        "User-Agent":    "dota-predict-research/1.0",
    })
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())

def liquipedia_html():
    url = ("https://liquipedia.net/dota2/api.php"
           "?action=parse&oldid=2377167&prop=text&format=json")
    req = urllib.request.Request(url, headers={
        "User-Agent":    "DotaResearchBot/1.0 (roman.drobyazko@gmail.com)",
        "Accept-Encoding": "gzip",
    })
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(gzip.decompress(r.read()))["parse"]["text"]["*"]

# ── 1. Load matches, find earliest match ID per tournament ────────────────────

print("Step 1: loading matches and finding earliest match per tournament...")
rows = list(csv.DictReader(
    Path("match_data_tier1_pro_with_ratings.csv").open(encoding="utf-8")))

# Collect earliest match ID per tournament region
earliest: dict[str, str] = {}
for r in rows:
    reg = r["region"]
    mid = r["dota_match_id"]
    if reg not in earliest or int(mid) < int(earliest[reg]):
        earliest[reg] = mid

print(f"  Tournaments: {list(earliest.keys())}")
print(f"  Earliest match IDs: {earliest}")

# ── 2. Get start dates from Stratz ───────────────────────────────────────────

print("\nStep 2: querying Stratz for tournament start dates...")
QUERY = "query($id:Long!){match(id:$id){startDateTime}}"
tourney_start: dict[str, datetime.date] = {}
for region, mid in earliest.items():
    resp = stratz(QUERY, {"id": int(mid)})
    ts   = resp["data"]["match"]["startDateTime"]
    dt   = datetime.datetime.utcfromtimestamp(ts).date()
    tourney_start[region] = dt
    print(f"  {region}: first match {mid} -> {dt}")

# ── 3. Parse Liquipedia weekly points history ─────────────────────────────────

print("\nStep 3: parsing Liquipedia historical points...")
html = liquipedia_html()

# Extract team names from data rows (odd + even row patterns)
team_ids: dict[int, str] = {}  # ranking_id -> team name
for pat in [r'&#95;&#95;row--body">', r'&#95;&#95;row--even">']:
    for block in re.split(pat, html)[1:]:
        id_m   = re.search(r'data-ranking-table-id="(\d+)"', block)
        team_m = re.search(r'data-ranking-table-cell="team".*?title="([^"]+)"', block, re.DOTALL)
        if id_m and team_m:
            team_ids[int(id_m.group(1))] = team_m.group(1).strip()

# Extract chart JSON from graph rows, keyed by ranking_table_id
# Each graph row contains two <template> tags: rank chart and points chart
graph_blocks = re.split(r'data-ranking-table="graph-row"', html)[1:]
# map: ranking_table_id -> {dates: [...], points: [...]}
history: dict[str, dict] = {}  # team_name -> {dates, points}

week_dates = None  # will be filled from first chart

for block in graph_blocks:
    id_m = re.search(r'data-ranking-table-id="(\d+)"', block)
    if not id_m:
        continue
    rid = int(id_m.group(1))
    team = team_ids.get(rid)
    if not team:
        continue

    # Find all <template> JSON blobs in this block
    templates = re.findall(r'<template[^>]*charts-chart[^>]*>(.*?)</template>',
                           block, re.DOTALL)
    for tmpl in templates:
        try:
            chart = json.loads(tmpl.strip())
        except Exception:
            continue
        series_name = chart.get("series", [{}])[0].get("name", "")
        if series_name == "Points":
            dates_raw = chart["xAxis"]["data"]
            pts_raw   = chart["series"][0]["data"]
            # parse dates as 2026 dates
            dates = []
            for d in dates_raw:
                try:
                    dates.append(datetime.datetime.strptime(f"{d} 2026", "%b %d %Y").date())
                except Exception:
                    dates.append(None)
            pts = [float(p) for p in pts_raw]
            history[team] = {"dates": dates, "points": pts}
            if week_dates is None:
                week_dates = dates

print(f"  Parsed history for {len(history)} teams")
print(f"  Weekly snapshots: {[str(d) for d in (week_dates or [])]}")

# Team Yandex chart row is absent from the Liquipedia page (they apparently
# reached rank 1 only in the Jun-21 update, after chart generation). Inject
# their Jun-21 points as a constant proxy for all historical dates.
if "Team Yandex" not in history and week_dates:
    history["Team Yandex"] = {"dates": list(week_dates), "points": [1786.0] * len(week_dates)}
    print("  NOTE: Team Yandex chart missing — using constant 1786 pts for all dates")

# ── Aliases (same as scrape_rankings.py) ─────────────────────────────────────

ALIASES = {
    "aurora":                "aurora gaming",
    "nigma":                 "nigma galaxy",
    "heroic":                "lgd gaming",
    "south america rejects": "playtime",
}

def resolve(name: str) -> str:
    k = name.strip().lower()
    return ALIASES.get(k, k).title().replace("Lgd", "LGD").replace("Og", "OG") \
           .replace("Mouz", "MOUZ").replace("Rekonix", "REKONIX") \
           .replace("Parivision", "PARIVISION").replace("1W", "1w")

# Build a case-insensitive lookup
hist_lower = {k.lower(): v for k, v in history.items()}

def pre_tourney_points(team_name: str, before_date: datetime.date):
    """
    Returns (points, snapshot_date) using the latest snapshot before before_date.
    If none exists, falls back to the earliest available snapshot.
    Returns (None, None) if the team has no history at all.
    """
    key = resolve(team_name).lower()
    h = hist_lower.get(key)
    if not h:
        return None, None
    best_pts  = None
    best_date = None
    for d, p in zip(h["dates"], h["points"]):
        if d is not None and d < before_date:
            best_pts  = p
            best_date = d
    if best_pts is None and h["points"]:
        # No pre-tournament snapshot — fall back to earliest available
        for d, p in zip(h["dates"], h["points"]):
            if d is not None:
                best_pts  = p
                best_date = d
                break
    return best_pts, best_date

# ── 4. Enrich matches with pre-tournament ratings ─────────────────────────────

print("\nStep 4: assigning pre-tournament ratings to each match...")

# Identify which teams have no history at all
all_teams = set()
for r in rows:
    all_teams.add(r["team_radiant"].strip().lower())
    all_teams.add(r["team_dire"].strip().lower())
missing_teams = set()

enriched = []
skip_counts = {r: 0 for r in earliest}
snap_info: dict[str, set] = {r: set() for r in earliest}
for row in rows:
    reg   = row["region"]
    start = tourney_start.get(reg)
    if not start:
        continue
    r_pts, r_snap = pre_tourney_points(row["team_radiant"], start)
    d_pts, d_snap = pre_tourney_points(row["team_dire"],    start)
    if r_pts is None:
        missing_teams.add(row["team_radiant"].strip().lower())
    if d_pts is None:
        missing_teams.add(row["team_dire"].strip().lower())
    if r_pts is None or d_pts is None:
        skip_counts[reg] += 1
        continue
    snap_info[reg].add(r_snap)
    snap_info[reg].add(d_snap)
    enriched.append({
        **row,
        "pre_radiant_pts": r_pts,
        "pre_dire_pts":    d_pts,
        "pre_rating_diff": r_pts - d_pts,
    })

for reg, cnt in skip_counts.items():
    snaps = sorted(snap_info[reg])
    print(f"  {reg}: {cnt} rows skipped (team not in history)"
          f"  |  snapshots used: {[str(s) for s in snaps]}")
if missing_teams:
    print(f"  Teams with no history data: {sorted(missing_teams)}")

# ── 5. Per-tournament models ──────────────────────────────────────────────────

print("\n" + "="*70)
print("PER-TOURNAMENT MODELS (pre-tournament Glicko-2 ratings)")
print("="*70)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def run_model(label, X, y):
    if len(y) < 20:
        return None, None, None, None
    m = LogisticRegression(max_iter=1000)
    acc   = cross_val_score(m, X, y, cv=cv, scoring="accuracy").mean()
    ll    = -cross_val_score(m, X, y, cv=cv, scoring="neg_log_loss").mean()
    brier = -cross_val_score(m, X, y, cv=cv, scoring="neg_brier_score").mean()
    auc   = cross_val_score(m, X, y, cv=cv, scoring="roc_auc").mean()
    m.fit(X, y)
    return acc, ll, brier, auc

for region in list(earliest.keys()):
    subset = [r for r in enriched if r["region"] == region]
    if not subset:
        print(f"\n{region}: no data after enrichment")
        continue

    sy  = np.array([float(r["stratz_synergy_score"]) for r in subset])
    rd  = np.array([r["pre_rating_diff"] for r in subset])
    y   = np.array([int(r["radiant_win"]) for r in subset])
    n   = len(y)
    bl  = y.mean()
    start_date = tourney_start[region]

    # Find which snapshot was used
    snap_used = None
    for d in (week_dates or []):
        if d is not None and d < start_date:
            snap_used = d

    print(f"\n{'-'*70}")
    print(f"{region}  |  {n} games  |  radiant WR: {bl:.1%}"
          f"  |  started: {start_date}  |  earliest snap: {snap_used}")
    print(f"  Rating diff range: [{rd.min():.0f}, {rd.max():.0f}]"
          f"  mean {rd.mean():.1f}  std {rd.std():.1f}")

    X_sy   = sy.reshape(-1, 1)
    X_rd   = rd.reshape(-1, 1)
    X_both = np.column_stack([sy, rd])

    bl_ll    = log_loss(y, np.full(n, bl))
    bl_brier = brier_score_loss(y, np.full(n, bl))

    print(f"\n  {'Model':<26}  {'Acc':>6}  {'Log-loss':>9}  {'Brier':>7}  {'AUC':>7}")
    print(f"  {'-'*26}  {'-'*6}  {'-'*9}  {'-'*7}  {'-'*7}")
    print(f"  {'Baseline':<26}  {bl:>6.3f}  {bl_ll:>9.3f}  {bl_brier:>7.3f}  {'n/a':>7}")
    for label, X in [("Synergy only", X_sy),
                     ("Pre-tourney rating diff", X_rd),
                     ("Synergy + rating diff",   X_both)]:
        acc, ll, brier, auc = run_model(label, X, y)
        if acc is None:
            print(f"  {label:<26}  (insufficient data)")
            continue
        print(f"  {label:<26}  {acc:>6.3f}  {ll:>9.3f}  {brier:>7.3f}  {auc:>7.3f}")

    # Calibration by pre-tournament rating diff quintile
    print(f"\n  Calibration by pre-tournament rating diff:")
    print(f"  {'Range':>22}  {'N':>4}  {'Radiant WR':>11}")
    edges = np.percentile(rd, [0, 20, 40, 60, 80, 100])
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (rd >= lo) & (rd <= hi)
        if mask.sum():
            print(f"  [{lo:7.0f}, {hi:7.0f}]  {mask.sum():>4}  {y[mask].mean():>11.1%}")

    # Fit combined for coefficients
    m_both = LogisticRegression(max_iter=1000).fit(X_both, y)
    c_sy, c_rd = m_both.coef_[0]
    mean_sy  = sy.mean()
    base_log = c_sy * mean_sy + m_both.intercept_[0]
    p0  = 1 / (1 + np.exp(-base_log))
    p1  = 1 / (1 + np.exp(-(base_log + c_rd * 100)))
    print(f"\n  Coefficients: synergy={c_sy:+.5f}  rating_diff={c_rd:+.5f}"
          f"  intercept={m_both.intercept_[0]:+.5f}")
    print(f"  +100 pts Glicko (at mean synergy) => {(p1-p0)*100:+.1f}pp win prob")

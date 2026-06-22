#!/usr/bin/env python3
"""
stratz_matchup.py

Compute a TeamTrueSynergy-style draft advantage score from heroStats.matchUp
pairwise synergy data.  Works for every hero including new ones (Kez, Largo)
that plus { draft } rejects.

New column added:
  stratz_synergy_score  -- radiant advantage (positive = radiant favoured)
                           sum of within-team synergy + vs-enemy synergy
                           for radiant minus the same for dire

Column reorder:
  picks | stratz_radiant_win_prob | stratz_synergy_score | radiant_win | stratz_unsupported

Only 2 API calls total regardless of game count.
"""

import csv, json, sys, time, urllib.request
from pathlib import Path
from stratz_picks import fetch_match_picks

TOKEN    = Path(".env").read_text().split("=", 1)[1].strip()
ENDPOINT = "https://api.stratz.com/graphql"
DELAY    = 3.5

# Accept --file path/to/csv  (default: match_data_tier2_pro.csv)
_file_arg = next((sys.argv[i+1] for i, a in enumerate(sys.argv) if a == "--file" and i+1 < len(sys.argv)), None)
CSV_PATH  = Path(_file_arg) if _file_arg else Path("match_data_tier2_pro.csv")


def gql(query: str, variables: dict | None = None) -> dict | None:
    time.sleep(DELAY)
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    req  = urllib.request.Request(
        ENDPOINT, data=body,
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Content-Type":  "application/json",
            "User-Agent":    "dota-predict-research/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        msg = e.read().decode()
        if e.code == 429:
            print("  [429] waiting 60s...")
            time.sleep(60)
            return gql(query, variables)
        print(f"  [HTTP {e.code}] {msg[:200]}")
        return None


# ── 1. Hero name → ID mapping ─────────────────────────────────────────────────

print("Step 1: fetching hero name map from constants...")
resp = gql("{ constants { heroes { id displayName shortName } } }")
heroes_raw = resp["data"]["constants"]["heroes"]

name_to_id: dict[str, int] = {}
for h in heroes_raw:
    name_to_id[h["displayName"].lower()] = h["id"]
    name_to_id[h["shortName"].lower()]   = h["id"]

print(f"  {len(heroes_raw)} heroes mapped")


# ── 1.5. Backfill missing picks via Stratz ────────────────────────────────────

print("Step 1.5: checking for rows with missing picks...")
rows_raw = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
missing_pick_rows = [
    r for r in rows_raw
    if not any(r.get(f"radiant_pick_{i}", "").strip() for i in range(1, 6))
]

if missing_pick_rows:
    print(f"  {len(missing_pick_rows)} rows missing picks — fetching from Stratz...")
    by_id_for_backfill: dict[int, str] = {h["id"]: h["displayName"] for h in heroes_raw}
    filled = 0
    for row in missing_pick_rows:
        mid = row["dota_match_id"]
        result = fetch_match_picks(mid, TOKEN)
        if result:
            for i, name in enumerate(result["radiant"], 1):
                row[f"radiant_pick_{i}"] = name
            for i, name in enumerate(result["dire"], 1):
                row[f"dire_pick_{i}"] = name
            filled += 1
            print(f"  [OK] match {mid}")
        else:
            print(f"  [FAIL] match {mid} — still no picks")
    print(f"  Backfilled {filled}/{len(missing_pick_rows)} rows")

    # Write the backfilled picks back to CSV immediately
    existing_cols = list(rows_raw[0].keys()) if rows_raw else []
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=existing_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_raw)
    print(f"  Picks saved to {CSV_PATH}")
else:
    print("  No missing picks.")


# ── 2. Pairwise synergy data for all heroes ───────────────────────────────────

print("Step 2: fetching heroStats.matchUp (all heroes, take=160)...")
resp2 = gql("""
{
  heroStats {
    matchUp(take: 160, matchLimit: 0) {
      heroId
      vs   { heroId2 synergy matchCount }
      with { heroId2 synergy matchCount }
    }
  }
}
""")
matchup_rows = resp2["data"]["heroStats"]["matchUp"]
print(f"  Received data for {len(matchup_rows)} heroes")

# Build lookup tables keyed by (heroA_id, heroB_id)
synergy_vs:   dict[tuple[int, int], float] = {}
synergy_with: dict[tuple[int, int], float] = {}

for entry in matchup_rows:
    a = entry["heroId"]
    for pair in entry.get("vs", []):
        synergy_vs[(a, pair["heroId2"])] = pair["synergy"]
    for pair in entry.get("with", []):
        synergy_with[(a, pair["heroId2"])] = pair["synergy"]

print(f"  vs pairs: {len(synergy_vs):,}  |  with pairs: {len(synergy_with):,}")


# ── 3. Per-game synergy score ─────────────────────────────────────────────────

PICK_COLS_R = [f"radiant_pick_{i}" for i in range(1, 6)]
PICK_COLS_D = [f"dire_pick_{i}" for i in range(1, 6)]


def lookup_id(name: str) -> int | None:
    return name_to_id.get(name.strip().lower())


def compute_synergy(r_names: list[str], d_names: list[str]) -> float | None:
    r_ids = [lookup_id(n) for n in r_names if n.strip()]
    d_ids = [lookup_id(n) for n in d_names if n.strip()]

    missing = [n for n in r_names + d_names if n.strip() and lookup_id(n) is None]
    if missing:
        print(f"  Unrecognised hero names: {missing}")
        return None

    if len(r_ids) < 5 or len(d_ids) < 5:
        return None

    score = 0.0

    # Within-team synergy (each unique pair counted once)
    for i in range(len(r_ids)):
        for j in range(i + 1, len(r_ids)):
            score += synergy_with.get((r_ids[i], r_ids[j]), 0.0)
            score -= synergy_with.get((d_ids[i], d_ids[j]), 0.0)

    # Cross-team: radiant heroes vs dire heroes
    for r in r_ids:
        for d in d_ids:
            score += synergy_vs.get((r, d), 0.0)
            score -= synergy_vs.get((d, r), 0.0)

    return round(score, 4)


# ── 4. Apply to all rows ──────────────────────────────────────────────────────

print("\nStep 3: computing synergy scores for all games...")
rows = rows_raw  # already loaded (and backfilled) above
total = len(rows)
null_count = 0

for row in rows:
    r_names = [row.get(c, "") for c in PICK_COLS_R]
    d_names = [row.get(c, "") for c in PICK_COLS_D]
    score = compute_synergy(r_names, d_names)
    row["stratz_synergy_score"] = "" if score is None else score
    if score is None:
        null_count += 1

scored = total - null_count
print(f"  {scored}/{total} games scored  ({null_count} missing)")


# ── 5. Write CSV with new column order ────────────────────────────────────────

ID_COLS    = ["dltv_series_id", "dota_match_id", "region", "team_radiant", "team_dire"]
PICK_COLS  = PICK_COLS_R + PICK_COLS_D
PRED_COLS  = ["stratz_synergy_score", "radiant_win"]
FIELDNAMES = ID_COLS + PICK_COLS + PRED_COLS

with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

print(f"\nDone. Updated {CSV_PATH}")
print(f"Columns: {', '.join(FIELDNAMES)}")

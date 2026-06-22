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

import csv, json, time, urllib.request
from pathlib import Path

TOKEN    = Path(".env").read_text().split("=", 1)[1].strip()
ENDPOINT = "https://api.stratz.com/graphql"
CSV_PATH = Path("match_data.csv")
DELAY    = 3.5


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
rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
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

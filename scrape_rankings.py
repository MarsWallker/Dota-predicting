"""
scrape_rankings.py
Fetch Liquipedia Glicko-2 team ratings and build:
  1. team_ratings.csv  — correspondence table (rank, team, points, region)
  2. match_data_tier1_pro_with_ratings.csv — tier1 CSV with radiant/dire ratings joined
"""
import csv, gzip, json, re, urllib.request
from pathlib import Path

URL = "https://liquipedia.net/dota2/api.php?action=parse&oldid=2377167&prop=text&format=json"

# ── 1. Fetch HTML from Liquipedia MediaWiki API ────────────────────────────────
print("Fetching Liquipedia rankings...")
req = urllib.request.Request(URL, headers={
    "User-Agent": "DotaResearchBot/1.0 (roman.drobyazko@gmail.com)",
    "Accept-Encoding": "gzip",
})
with urllib.request.urlopen(req, timeout=20) as r:
    data = json.loads(gzip.decompress(r.read()))
html = data["parse"]["text"]["*"]
print(f"  HTML received ({len(html):,} bytes)")

# ── 2. Parse the ranking table rows ───────────────────────────────────────────
# HTML entities: underscores encoded as &#95; — split on the encoded class name.
# Each body row contains: rank cell, change cell, team cell, rating cell, region cell.

# Odd-ranked rows end class attr with row--body">  Even-ranked rows end with row--even">
# Graph/progression rows (row--body ranking-table__graph-row) have no rank/team/pts — ignored.
raw_blocks = re.split(r'&#95;&#95;row--body">', html)[1:]
raw_blocks += re.split(r'&#95;&#95;row--even">', html)[1:]

entries = []
for block in raw_blocks:
    rank_m = re.search(r'data-ranking-table-cell="rank"[^>]*>(\d+)<', block)
    team_m = re.search(r'data-ranking-table-cell="team".*?title="([^"]+)"', block, re.DOTALL)
    pts_m  = re.search(r'data-ranking-table-cell="rating"[^>]*>(\d+)<', block)
    reg_m  = re.search(r'data-ranking-table-cell="region"[^>]*>.*?</span>([^<]+)<', block, re.DOTALL)

    if rank_m and team_m and pts_m:
        entries.append({
            "rank":   int(rank_m.group(1)),
            "team":   team_m.group(1).strip(),
            "points": int(pts_m.group(1)),
            "region": reg_m.group(1).strip() if reg_m else "",
        })

entries.sort(key=lambda e: e["rank"])

print(f"  Parsed {len(entries)} teams")
for e in entries:
    print(f"    {e['rank']:2d}. {e['team']:<30} {e['points']}  ({e['region']})")

# ── 3. Write correspondence table ─────────────────────────────────────────────
ratings_path = Path("team_ratings.csv")
with ratings_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["rank", "team", "points", "region"])
    w.writeheader()
    w.writerows(entries)
print(f"\nWritten {ratings_path}")

# ── 4. Join onto tier-1 CSV ───────────────────────────────────────────────────
tier1_path = Path("match_data_tier1_pro.csv")
out_path   = Path("match_data_tier1_pro_with_ratings.csv")

# Name aliases: DLTV name (lower) → Liquipedia name (lower)
# Heroic's roster was signed by LGD Gaming; South America Rejects = PlayTime
ALIASES = {
    "aurora":                 "aurora gaming",
    "nigma":                  "nigma galaxy",
    "heroic":                 "lgd gaming",
    "south america rejects":  "playtime",
}

pts_by_name = {e["team"].lower(): e["points"] for e in entries}

def lookup(name: str) -> str:
    key = name.strip().lower()
    key = ALIASES.get(key, key)
    return str(pts_by_name.get(key, ""))

rows = list(csv.DictReader(tier1_path.open(encoding="utf-8")))
fieldnames = list(rows[0].keys()) + ["radiant_rating", "dire_rating"]

for row in rows:
    row["radiant_rating"] = lookup(row["team_radiant"])
    row["dire_rating"]    = lookup(row["team_dire"])

total = len(rows)
kept  = [r for r in rows if r["radiant_rating"] and r["dire_rating"]]
dropped_teams = sorted({
    r["team_radiant"] if not r["radiant_rating"] else r["team_dire"]
    for r in rows if not r["radiant_rating"] or not r["dire_rating"]
})

with out_path.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()
    w.writerows(kept)

print(f"\nTier-1 enriched CSV: {out_path}")
print(f"  Rows kept:    {len(kept)}/{total}")
print(f"  Rows dropped: {total - len(kept)} (unrated team in matchup)")
if dropped_teams:
    print(f"  Dropped due to: {dropped_teams}")

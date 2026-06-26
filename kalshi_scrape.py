#!/usr/bin/env python3
"""
kalshi_scrape.py

Match Kalshi KXDOTA2GAME prediction market odds to games in match_data_tier2_pro.csv.
For each game, fetches the minute-level odds at the moment the draft finished (via Stratz).

New CSV columns added:
  kalshi_event_ticker      -- Kalshi event ticker for the series
  kalshi_radiant_yes_prob  -- yes price (0.0–1.0) for radiant team at draft-lock time
  kalshi_dire_yes_prob     -- yes price (0.0–1.0) for dire team at draft-lock time
"""

import base64, csv, json, math, time, urllib.request, urllib.parse, urllib.error
from pathlib import Path
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------
_lines = Path(".env").read_text().splitlines()
_env, _key_lines, _in_key = {}, [], False
for _line in _lines:
    if _line.startswith("KALSHI_PRIVATE_KEY="):
        _in_key = True; _key_lines.append(_line.split("=", 1)[1])
    elif _in_key:
        _key_lines.append(_line)
        if "END RSA" in _line: _in_key = False
    elif "=" in _line:
        k, v = _line.split("=", 1); _env[k.strip()] = v.strip()

KALSHI_KEY_ID  = _env["KALSHI_KEY_ID"]
KALSHI_KEY     = serialization.load_pem_private_key("\n".join(_key_lines).encode(), password=None)
STRATZ_TOKEN   = _env["STRATZ_TOKEN"]
KALSHI_BASE    = "https://api.elections.kalshi.com"
STRATZ_URL     = "https://api.stratz.com/graphql"
CSV_PATH       = Path("match_data_tier2_pro.csv")
SERIES_TICKER  = "KXDOTA2GAME"

# ---------------------------------------------------------------------------
# Kalshi helpers
# ---------------------------------------------------------------------------
def _sign(method: str, path: str) -> dict:
    ts  = str(int(time.time() * 1000))
    msg = (ts + method.upper() + path).encode()
    sig = base64.b64encode(
        KALSHI_KEY.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32), hashes.SHA256())
    ).decode()
    return {"KALSHI-ACCESS-KEY": KALSHI_KEY_ID, "KALSHI-ACCESS-SIGNATURE": sig,
            "KALSHI-ACCESS-TIMESTAMP": ts, "Content-Type": "application/json"}

def kalshi_get(path: str, params: dict | None = None) -> dict | None:
    qs  = ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(KALSHI_BASE + path + qs, headers=_sign("GET", path))
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"  [Kalshi HTTP {e.code}] {e.read().decode()[:150]}")
        return None

def fetch_all_dota_markets() -> list[dict]:
    markets, cursor = [], ""
    while True:
        params = {"limit": 200, "series_ticker": SERIES_TICKER}
        if cursor:
            params["cursor"] = cursor
        r = kalshi_get("/trade-api/v2/markets", params)
        if not r:
            break
        batch  = r.get("markets", [])
        markets.extend(batch)
        cursor = r.get("cursor", "")
        if not cursor or not batch:
            break
    return markets

def get_candlestick_at(ticker: str, target_ts: int, window_seconds: int = 1800) -> float | None:
    """Return yes win-probability (0–1) from the candle nearest to target_ts."""
    path   = f"/trade-api/v2/series/{SERIES_TICKER}/markets/{ticker}/candlesticks"
    params = {
        "start_ts":       target_ts - window_seconds,
        "end_ts":         target_ts + window_seconds,
        "period_interval": 1,  # minute-level
    }
    qs  = "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(KALSHI_BASE + path + qs, headers=_sign("GET", path))
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print(f"    [candlestick HTTP {e.code}] {e.read().decode()[:100]}")
        return None

    candles = data.get("candlesticks", [])
    if not candles:
        return None

    # Find candle with end_period_ts closest to target_ts
    best  = min(candles, key=lambda c: abs(c.get("end_period_ts", 0) - target_ts))
    price = best.get("price", {}).get("close_dollars")
    if price is None:
        return None
    return round(float(price), 4)  # already in 0–1 dollar units

# ---------------------------------------------------------------------------
# Stratz: draft-end timestamp
# ---------------------------------------------------------------------------
_DRAFT_QUERY = """
query($id: Long!) {
  match(id: $id) {
    startDateTime
  }
}
"""

def get_draft_end_ts(match_id: str | int) -> int | None:
    """Return startDateTime from Stratz — this is when the in-game clock starts,
    i.e. right after the draft finishes. Used as the draft-lock timestamp."""
    time.sleep(3.5)
    body = json.dumps({"query": _DRAFT_QUERY, "variables": {"id": int(match_id)}}).encode()
    req  = urllib.request.Request(STRATZ_URL, data=body, headers={
        "Authorization": f"Bearer {STRATZ_TOKEN}",
        "Content-Type": "application/json",
        "User-Agent": "dota-predict-research/1.0",
    })
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        start = data["data"]["match"].get("startDateTime")
        return int(start) if start else None
    except Exception as e:
        print(f"    [Stratz error] match {match_id}: {e}")
        return None

# ---------------------------------------------------------------------------
# Team name matching
# ---------------------------------------------------------------------------
_STOPWORDS = {"team", "gaming", "esports", "gg", "the", "fc", "club"}

def _norm(s: str) -> set[str]:
    """Return set of distinctive lowercase tokens from a team name.
    Filters out generic words (team, gaming, etc.) that cause false positives."""
    import re
    tokens = re.split(r"[\s\.\-_/+]+", s.lower())
    result = {t for t in tokens if len(t) >= 2 and t not in _STOPWORDS}
    result.add(s.lower().strip())  # exact name always included for fallback
    return result

def names_match(csv_name: str, kalshi_name: str) -> bool:
    """Match only on non-stopword tokens OR exact name equality."""
    a, b = _norm(csv_name), _norm(kalshi_name)
    exact_a = csv_name.lower().strip()
    exact_b = kalshi_name.lower().strip()
    shared = a & b
    # Disallow matching only on the exact full-name if it contains only stopwords
    shared_meaningful = {t for t in shared if t not in {exact_a, exact_b} or not all(
        w in _STOPWORDS for w in t.split()
    )}
    return bool(shared_meaningful) or exact_a == exact_b

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # 1. Load all Kalshi Dota markets and group by event
    print("Fetching all KXDOTA2GAME markets from Kalshi...")
    all_markets = fetch_all_dota_markets()
    print(f"  {len(all_markets)} markets total")

    # Build event map: event_ticker → {team_a: {name, ticker}, team_b: {name, ticker}}
    events: dict[str, dict] = {}
    for m in all_markets:
        ev = m["event_ticker"]
        if ev not in events:
            events[ev] = {"occurrence": m.get("occurrence_datetime", ""), "teams": []}
        events[ev]["teams"].append({
            "name":   m["yes_sub_title"],
            "ticker": m["ticker"],
        })

    print(f"  {len(events)} unique match events\n")

    # 2. Load CSV
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    print(f"Loaded {len(rows)} CSV rows")

    # Group by series
    series: dict[str, list[dict]] = {}
    for row in rows:
        series.setdefault(row["dltv_series_id"], []).append(row)

    # 3. Match each CSV series to a Kalshi event
    print("\nMatching CSV series to Kalshi events...")
    matched_count = 0
    unmatched = []

    for sid, games in series.items():
        radiant = games[0]["team_radiant"]
        dire    = games[0]["team_dire"]
        region  = games[0]["region"]

        # Find Kalshi event where both teams match
        best_ev = None
        for ev_ticker, ev in events.items():
            team_names = [t["name"] for t in ev["teams"]]
            if len(team_names) < 2:
                continue
            r_hit = any(names_match(radiant, tn) for tn in team_names)
            d_hit = any(names_match(dire,    tn) for tn in team_names)
            if r_hit and d_hit:
                best_ev = (ev_ticker, ev)
                break

        if not best_ev:
            unmatched.append(f"{radiant} vs {dire} ({region})")
            for row in games:
                row.setdefault("kalshi_event_ticker", "")
                row.setdefault("kalshi_radiant_yes_prob", "")
                row.setdefault("kalshi_dire_yes_prob", "")
            continue

        ev_ticker, ev = best_ev
        matched_count += 1

        # Find which team ticker corresponds to radiant/dire
        radiant_ticker = None
        dire_ticker    = None
        for t in ev["teams"]:
            if names_match(radiant, t["name"]):
                radiant_ticker = t["ticker"]
            elif names_match(dire, t["name"]):
                dire_ticker = t["ticker"]

        print(f"  Series {sid}: {radiant} vs {dire} -> {ev_ticker}")

        # 4. For each game, get draft-end timestamp then candlestick odds
        for row in games:
            row["kalshi_event_ticker"] = ev_ticker
            mid = row["dota_match_id"]

            draft_ts = get_draft_end_ts(mid)
            if draft_ts is None:
                print(f"    match {mid}: no draft timestamp")
                row["kalshi_radiant_yes_prob"] = ""
                row["kalshi_dire_yes_prob"]    = ""
                continue

            print(f"    match {mid}: draft ended at {draft_ts}", end="  ")

            r_prob = get_candlestick_at(radiant_ticker, draft_ts) if radiant_ticker else None
            d_prob = get_candlestick_at(dire_ticker,    draft_ts) if dire_ticker    else None

            row["kalshi_radiant_yes_prob"] = r_prob if r_prob is not None else ""
            row["kalshi_dire_yes_prob"]    = d_prob if d_prob is not None else ""
            print(f"radiant={r_prob}  dire={d_prob}")

    print(f"\nMatched {matched_count}/{len(series)} series")
    if unmatched:
        print(f"Unmatched ({len(unmatched)}):")
        for u in unmatched[:20]:
            print(f"  {u}")

    # 5. Write updated CSV
    cols = list(rows[0].keys())
    for col in ("kalshi_event_ticker", "kalshi_radiant_yes_prob", "kalshi_dire_yes_prob"):
        if col not in cols:
            cols.append(col)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. Updated {CSV_PATH}")

if __name__ == "__main__":
    main()

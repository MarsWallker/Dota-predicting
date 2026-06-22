"""
stratz_picks.py
Fetch hero picks for a single match from the Stratz GraphQL API.
Used as a fallback when DLTV doesn't have draft data for a game.
"""
import json, time, urllib.request

ENDPOINT = "https://api.stratz.com/graphql"
DELAY    = 3.5

_QUERY = """
query($id: Long!) {
  match(id: $id) {
    players {
      isRadiant
      hero { displayName shortName }
    }
  }
}
"""


def fetch_match_picks(match_id: str | int, token: str) -> dict | None:
    """
    Returns {"radiant": [name x5], "dire": [name x5]} on success, None on failure.
    Hero names come from Stratz displayName — compatible with stratz_matchup.py's lookup.
    Sleeps DELAY seconds before the request to respect rate limits.
    """
    time.sleep(DELAY)
    body = json.dumps({"query": _QUERY, "variables": {"id": int(match_id)}}).encode()
    req  = urllib.request.Request(ENDPOINT, data=body, headers={
        "Authorization": f"Bearer {token}",
        "Content-Type":  "application/json",
        "User-Agent":    "dota-predict-research/1.0",
    })
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        players = data["data"]["match"]["players"]
        radiant = [p["hero"]["displayName"] for p in players if     p["isRadiant"]]
        dire    = [p["hero"]["displayName"] for p in players if not p["isRadiant"]]
        if len(radiant) == 5 and len(dire) == 5:
            return {"radiant": radiant, "dire": dire}
        print(f"  [Stratz] Unexpected player count for match {match_id}: "
              f"{len(radiant)} radiant, {len(dire)} dire")
        return None
    except urllib.error.HTTPError as e:
        if e.code == 429:
            print(f"  [Stratz] 429 rate limit — waiting 60s...")
            time.sleep(60)
            return fetch_match_picks(match_id, token)
        print(f"  [Stratz] HTTP {e.code} for match {match_id}: {e.read().decode()[:100]}")
        return None
    except Exception as e:
        print(f"  [Stratz] Error for match {match_id}: {e}")
        return None

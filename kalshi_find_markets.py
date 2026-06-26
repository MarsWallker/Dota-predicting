#!/usr/bin/env python3
import base64, time, urllib.request, urllib.parse, json
from pathlib import Path
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

lines = Path(".env").read_text().splitlines()
env, key_lines, in_key = {}, [], False
for line in lines:
    if line.startswith("KALSHI_PRIVATE_KEY="): in_key = True; key_lines.append(line.split("=", 1)[1])
    elif in_key:
        key_lines.append(line)
        if "END RSA" in line: in_key = False
    elif "=" in line:
        k, v = line.split("=", 1); env[k.strip()] = v.strip()

key    = serialization.load_pem_private_key("\n".join(key_lines).encode(), password=None)
key_id = env["KALSHI_KEY_ID"]
BASE   = "https://api.elections.kalshi.com"

def sign(method, path):
    ts  = str(int(time.time() * 1000))
    msg = (ts + method.upper() + path).encode()
    sig = base64.b64encode(key.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32), hashes.SHA256())).decode()
    return {"KALSHI-ACCESS-KEY": key_id, "KALSHI-ACCESS-SIGNATURE": sig,
            "KALSHI-ACCESS-TIMESTAMP": ts, "Content-Type": "application/json"}

def get(path, params=None):
    qs  = ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(BASE + path + qs, headers=sign("GET", path))
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode()[:300])
        return None

# Fetch all markets in the KXDOTA2GAME series
all_markets = []
cursor = ""
page = 0
while True:
    params = {"limit": 200, "series_ticker": "KXDOTA2GAME"}
    if cursor:
        params["cursor"] = cursor
    r = get("/trade-api/v2/markets", params)
    if not r:
        break
    batch = r.get("markets", [])
    all_markets.extend(batch)
    cursor = r.get("cursor", "")
    page += 1
    print(f"Page {page}: {len(batch)} markets (total {len(all_markets)})")
    if not cursor or not batch:
        break

print(f"\nTotal KXDOTA2GAME markets: {len(all_markets)}")
print()

# Show all unique events (one per match series)
seen_events = {}
for m in all_markets:
    ev = m.get("event_ticker", "")
    if ev not in seen_events:
        seen_events[ev] = m

print(f"Unique events ({len(seen_events)}):")
for ev, m in sorted(seen_events.items()):
    subtitle = m.get("subtitle", "")
    status   = m.get("status", "")
    close    = m.get("close_time", "")[:16]
    print(f"  [{status:8s}] {ev:45s} | {subtitle:35s} | closes {close}")

print()
print("Sample full market object:")
if all_markets:
    print(json.dumps(all_markets[0], indent=2))

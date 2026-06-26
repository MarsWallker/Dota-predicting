#!/usr/bin/env python3
import base64, csv, re, time, urllib.request, urllib.parse, json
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
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())

all_markets, cursor = [], ""
while True:
    params = {"limit": 200, "series_ticker": "KXDOTA2GAME"}
    if cursor: params["cursor"] = cursor
    r = get("/trade-api/v2/markets", params)
    batch = r.get("markets", [])
    all_markets.extend(batch)
    cursor = r.get("cursor", "")
    if not cursor or not batch: break

events = {}
for m in all_markets:
    ev = m["event_ticker"]
    if ev not in events:
        events[ev] = {"teams": []}
    events[ev]["teams"].append({"name": m["yes_sub_title"], "ticker": m["ticker"]})

kalshi_all_names = [m["yes_sub_title"] for m in all_markets]

def norm(s):
    tokens = re.split(r"[\s\.\-_/+]+", s.lower())
    result = {t for t in tokens if len(t) >= 2}
    result.add(s.lower().strip())
    return result

def name_match(a, b):
    return bool(norm(a) & norm(b))

rows = list(csv.DictReader(open("match_data_tier2_pro.csv", encoding="utf-8")))
series = {}
for row in rows:
    series.setdefault(row["dltv_series_id"], []).append(row)

matched, unmatched = 0, []
for sid, games in series.items():
    r_name = games[0]["team_radiant"]
    d_name = games[0]["team_dire"]
    region = games[0]["region"]
    found  = None
    for ev_ticker, ev in events.items():
        names = [t["name"] for t in ev["teams"]]
        if len(names) >= 2 and any(name_match(r_name, n) for n in names) and any(name_match(d_name, n) for n in names):
            found = ev_ticker
            break
    if found:
        matched += 1
    else:
        r_in = any(name_match(r_name, n) for n in kalshi_all_names)
        d_in = any(name_match(d_name, n) for n in kalshi_all_names)
        unmatched.append((r_name, d_name, region, r_in, d_in))

print(f"Matched: {matched}/{len(series)}   Unmatched: {len(unmatched)}")
print()
hdr = f"{'Radiant':<30} {'Dire':<30} {'Region':<25} {'R?':5} {'D?':5}"
print(hdr)
print("-" * len(hdr))
for r, d, reg, r_k, d_k in unmatched:
    flag_r = "YES" if r_k else "no"
    flag_d = "YES" if d_k else "no"
    print(f"{r:<30} {d:<30} {reg:<25} {flag_r:5} {flag_d:5}")

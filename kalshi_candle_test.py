#!/usr/bin/env python3
import base64, time, datetime, urllib.request, urllib.parse, urllib.error, json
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

ticker      = "KXDOTA2GAME-26JUN251000VSNVP-VSN"
path        = f"/trade-api/v2/series/KXDOTA2GAME/markets/{ticker}/candlesticks"
match_start = int(datetime.datetime(2026, 6, 25, 10, 0, 0, tzinfo=datetime.timezone.utc).timestamp())

# Try different period_interval values: 1 (minute), 60 (hour), etc.
for interval in ("1", "60", "minute", "1min"):
    params = {"start_ts": match_start, "end_ts": match_start + 7200, "period_interval": interval}
    qs  = "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(BASE + path + qs, headers=sign("GET", path))
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
            candles = data.get("candlesticks", data.get("history", []))
            print(f"period_interval={interval!r}: OK — {len(candles)} candles, keys={list(data.keys())}")
            if candles:
                print(f"  First candle: {json.dumps(candles[0], indent=2)[:300]}")
    except urllib.error.HTTPError as e:
        print(f"period_interval={interval!r}: HTTP {e.code} {e.read().decode()[:120]}")
    print()

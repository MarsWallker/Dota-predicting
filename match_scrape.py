#!/usr/bin/env python3
"""
match_scrape.py
Scrape draft data from dltv.org into tier-labelled CSVs.

One row per individual game:
  dltv_series_id, dota_match_id, region, team_radiant, team_dire,
  radiant_win, radiant_pick_1..5, dire_pick_1..5

Usage:
  Tier 2 (closed qualifiers):
    python match_scrape.py              # 3 test series from TI2026 Europe only
    python match_scrape.py --all        # all TI2026 regions
    python match_scrape.py --ewc        # all EWC2026 regions
    python match_scrape.py --all --ewc  # both → match_data_tier2_pro.csv
    Add --append to skip series already in the output file

  Tier 1 (main events, group stage + playoffs):
    python match_scrape.py --tier1      # → match_data_tier1_pro.csv

Requirements:
    pip install playwright
    playwright install chromium
"""

import asyncio
import csv
import re
import sys
from pathlib import Path
from playwright.async_api import async_playwright, Page

from stratz_picks import fetch_match_picks as _stratz_picks

_STRATZ_TOKEN = (Path(__file__).parent / ".env").read_text().split("=", 1)[1].strip()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TI2026_EVENTS: dict[str, str] = {
    "TI2026 Europe":         "https://dltv.org/events/the-international-2026/the-international-2026-europe-closed-qualifier",
    "TI2026 Southeast Asia": "https://dltv.org/events/the-international-2026/the-international-2026-southeast-asia-closed-qualifier",
    "TI2026 North America":  "https://dltv.org/events/the-international-2026/the-international-2026-north-america-closed-qualifier",
    "TI2026 South America":  "https://dltv.org/events/the-international-2026/the-international-2026-south-america-closed-qualifier",
    "TI2026 China":          "https://dltv.org/events/the-international-2026/the-international-2026-china-closed-qualifier",
}

EWC2026_EVENTS: dict[str, str] = {
    "EWC2026 Eastern Europe": "https://dltv.org/events/esports-world-cup-2026/esports-world-cup-2026-eastern-europe-closed-qualifier",
    "EWC2026 Western Europe": "https://dltv.org/events/esports-world-cup-2026/esports-world-cup-2026-western-europe-closed-qualifier",
    "EWC2026 Southeast Asia": "https://dltv.org/events/esports-world-cup-2026/esports-world-cup-2026-southeast-asia-closed-qualifier",
    "EWC2026 North America":  "https://dltv.org/events/esports-world-cup-2026/esports-world-cup-2026-north-america-closed-qualifier",
    "EWC2026 South America":  "https://dltv.org/events/esports-world-cup-2026/esports-world-cup-2026-south-america-closed-qualifier",
    "EWC2026 MESWA":          "https://dltv.org/events/esports-world-cup-2026/esports-world-cup-2026-meswa-closed-qualifier",
}

# Tier 1: main event pages (group stage + playoffs, no qualifiers)
TIER1_EVENTS: dict[str, str] = {
    "PGL Wallachia S8":  "https://dltv.org/events/pgl-wallachia-season-8",
    "DreamLeague S29":   "https://dltv.org/events/dreamleague-season-29",
    "BLAST Slam 7":      "https://dltv.org/events/blast-slam-7",
}

TIER2_CSV = Path("match_data_tier2_pro.csv")
TIER1_CSV = Path("match_data_tier1_pro.csv")
CSV_PATH  = TIER2_CSV  # default (overridden by --tier1)
CSV_COLUMNS = [
    "dltv_series_id", "dota_match_id", "region",
    "team_radiant", "team_dire", "radiant_win",
    "radiant_pick_1", "radiant_pick_2", "radiant_pick_3", "radiant_pick_4", "radiant_pick_5",
    "dire_pick_1",    "dire_pick_2",    "dire_pick_3",    "dire_pick_4",    "dire_pick_5",
]

TEST_SERIES_LIMIT = 3  # series scraped per region in test mode

# ---------------------------------------------------------------------------
# DOM-extraction JavaScript (runs inside the rendered page)
# ---------------------------------------------------------------------------
# Structure discovered from live page inspection:
#   .map__finished-v2                          — one per game
#     .map__finished-v2__head small            — "Match ID: XXXXXXXXXX"
#     .map__finished-v2__scores .team (x2)     — left=index0, right=index1
#       .team__title-name .name                — team name text
#       .team__title-name .side.radiant|.dire  — side label
#       .team__scores .winner                  — present only on the winning team
#     .map__finished-v2__pick .heroes (x2)     — hero picks, same order as .team
#       .pick[data-tippy-content]              — hero name in data-tippy-content
_EXTRACT_JS = """() => {
    const results = [];
    const maps = document.querySelectorAll('.map__finished-v2');

    for (const mapEl of maps) {
        const smallEl = mapEl.querySelector('.map__finished-v2__head small');
        const idMatch = smallEl ? smallEl.textContent.match(/\\d{10,}/) : null;
        if (!idMatch) continue;

        // Teams listed left-to-right in the scores section
        const teamEls = [...mapEl.querySelectorAll('.map__finished-v2__scores .team')];
        const teamData = teamEls.map(el => ({
            name: (el.querySelector('.team__title-name .name') || {textContent: ''}).textContent.trim(),
            side: el.querySelector('.team__title-name .side.radiant') ? 'radiant' : 'dire',
            won:  el.querySelector('.team__scores .winner') !== null,
        }));

        // Hero pick divs — same order as teamEls
        const heroesDivs = [...mapEl.querySelectorAll('.map__finished-v2__pick .heroes')];

        function picks(div) {
            if (!div) return [];
            return [...div.querySelectorAll('.pick[data-tippy-content]')]
                .slice(0, 5)
                .map(el => el.getAttribute('data-tippy-content'));
        }

        const rIdx = teamData.findIndex(t => t.side === 'radiant');
        const dIdx = teamData.findIndex(t => t.side === 'dire');

        const radiantWon = rIdx >= 0 ? teamData[rIdx].won : null;

        results.push({
            dotaMatchId:  idMatch[0],
            radiantTeam:  rIdx >= 0 ? teamData[rIdx].name : '',
            direTeam:     dIdx >= 0 ? teamData[dIdx].name : '',
            radiantWin:   radiantWon === true ? 1 : (radiantWon === false ? 0 : null),
            radiantPicks: picks(heroesDivs[rIdx]),
            direPicks:    picks(heroesDivs[dIdx]),
        });
    }
    return results;
}"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def get_match_urls(page: Page, event_url: str) -> list[tuple[str, str]]:
    """Return (series_id, full_url) for every match linked on an event page."""
    await page.goto(event_url, wait_until="networkidle", timeout=30_000)
    await page.wait_for_timeout(2_000)
    hrefs: list[str] = await page.eval_on_selector_all(
        'a[href*="/matches/"]',
        'els => [...new Set(els.map(el => el.href))]',
    )
    seen: set[str] = set()
    result: list[tuple[str, str]] = []
    for href in hrefs:
        m = re.search(r"/matches/(\d+)/", href)
        if m and (sid := m.group(1)) not in seen:
            seen.add(sid)
            result.append((sid, href))
    return result


async def scrape_match_page(
    page: Page,
    series_id: str,
    match_url: str,
    region: str,
    verbose: bool = True,
) -> list[dict]:
    """Load a match page and return one row-dict per finished game."""
    await page.goto(match_url, wait_until="networkidle", timeout=45_000)
    await page.wait_for_timeout(3_000)

    raw_maps: list[dict] = await page.evaluate(_EXTRACT_JS)

    if not raw_maps:
        print(f"    WARNING: no games extracted — series may be live or TBD")
        return []

    # Stratz fallback: fill picks for any game where DLTV returned empty heroes
    for m in raw_maps:
        if not any(p for p in m.get("radiantPicks", []) if p):
            fallback = await asyncio.to_thread(
                _stratz_picks, m["dotaMatchId"], _STRATZ_TOKEN
            )
            if fallback:
                m["radiantPicks"] = fallback["radiant"]
                m["direPicks"]    = fallback["dire"]
                print(f"    [Stratz fallback] picks fetched for match {m['dotaMatchId']}")
            else:
                print(f"    [Stratz fallback] no picks found for match {m['dotaMatchId']}")

    rows: list[dict] = []
    for i, m in enumerate(raw_maps, 1):
        rp = (m["radiantPicks"] + [None] * 5)[:5]
        dp = (m["direPicks"]    + [None] * 5)[:5]

        if verbose:
            winner_tag = "Radiant win" if m["radiantWin"] == 1 else ("Dire win" if m["radiantWin"] == 0 else "unknown")
            print(f"    Game {i}: dota_id={m['dotaMatchId']}  [{winner_tag}]")
            print(f"      Radiant: {m['radiantTeam']!r}  picks={rp}")
            print(f"      Dire:    {m['direTeam']!r}  picks={dp}")

        rows.append({
            "dltv_series_id": series_id,
            "dota_match_id":  m["dotaMatchId"],
            "region":         region,
            "team_radiant":   m["radiantTeam"],
            "team_dire":      m["direTeam"],
            "radiant_win":    m["radiantWin"],
            **{f"radiant_pick_{j+1}": rp[j] for j in range(5)},
            **{f"dire_pick_{j+1}":    dp[j] for j in range(5)},
        })

    return rows


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main(
    scrape_all:  bool = False,
    include_ewc: bool = False,
    tier1:       bool = False,
    append:      bool = False,
) -> None:
    out_path = TIER1_CSV if tier1 else TIER2_CSV

    # In append mode: load existing rows and remember which series are already done
    existing_rows: list[dict] = []
    seen_series: set[str] = set()
    if append and out_path.exists():
        existing_rows = list(csv.DictReader(out_path.open(encoding="utf-8")))
        seen_series   = {r["dltv_series_id"] for r in existing_rows}
        print(f"Append mode: {len(existing_rows)} existing rows, {len(seen_series)} series already scraped")

    new_rows: list[dict] = []

    async with async_playwright() as pw:
        _chromium_path = "/opt/pw-browsers/chromium"
        _launch_kwargs = {"executable_path": _chromium_path} if Path(_chromium_path).exists() else {}
        browser = await pw.chromium.launch(headless=True, **_launch_kwargs)
        page    = await browser.new_page()

        if tier1:
            events = dict(TIER1_EVENTS)
        else:
            events: dict[str, str] = {}
            if scrape_all or not include_ewc:
                events.update(TI2026_EVENTS)
            if include_ewc:
                events.update(EWC2026_EVENTS)

        regions = list(events.items())
        test_mode = not scrape_all and not include_ewc and not tier1
        if test_mode:
            regions = regions[:1]  # TI2026 Europe only in test mode

        games_total = 0

        for region, event_url in regions:
            test_label = f" (test: first {TEST_SERIES_LIMIT} series)" if test_mode else ""
            print(f"\n-- {region}{test_label}")
            urls = await get_match_urls(page, event_url)
            print(f"  {len(urls)} series found on event page")

            if test_mode:
                urls = urls[:TEST_SERIES_LIMIT]

            for sid, url in urls:
                if append and sid in seen_series:
                    print(f"  Skipping [{sid}] (already in CSV)")
                    continue
                slug = url.rstrip("/").rsplit("/", 1)[-1]
                print(f"  Scraping [{sid}]  {slug}")
                rows = await scrape_match_page(page, sid, url, region, verbose=False)
                new_rows.extend(rows)
                games_total += len(rows)
                if games_total % 10 == 0 and games_total > 0:
                    print(f"\n  -- Progress: {games_total} new games scraped so far --\n")

        await browser.close()

    all_rows = existing_rows + new_rows

    # Preserve any extra columns from existing rows (e.g. stratz_synergy_score)
    extra_cols = []
    if existing_rows:
        extra_cols = [c for c in existing_rows[0].keys() if c not in CSV_COLUMNS]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS + extra_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nDone. {len(new_rows)} new games added. Total: {len(all_rows)} games -> {out_path}")

    if new_rows:
        import subprocess
        print("\nComputing Stratz synergy scores for new games...")
        subprocess.run(
            [sys.executable, str(Path(__file__).parent / "stratz_matchup.py"), "--file", str(out_path)],
            cwd=Path(__file__).parent,
            check=False,
        )


if __name__ == "__main__":
    asyncio.run(main(
        scrape_all  = "--all"    in sys.argv,
        include_ewc = "--ewc"    in sys.argv,
        tier1       = "--tier1"  in sys.argv,
        append      = "--append" in sys.argv,
    ))

# Project Context

## Goal
Build a model to predict the outcome of pro Dota 2 matches at the moment drafts are finished (TI 2026 closed qualifiers as starting dataset).

## Current State
- `match_scrape.py` — working Playwright-based scraper targeting dltv.org
- `match_data.csv` — output file (one row per game)
- Test mode (default): scrapes 3 series from Europe qualifier only
- Full mode: `python match_scrape.py --all` → all 5 regions

## CSV Schema
`dltv_series_id, dota_match_id, region, team_radiant, team_dire, radiant_pick_1..5, dire_pick_1..5, stratz_radiant_win_prob, stratz_synergy_score, radiant_win, stratz_unsupported`

`radiant_win`: 1 if radiant won, 0 if dire won (the ML target label) — placed next to predictions for easy comparison

## Scraper Technical Notes
- Site is JS-rendered; headless Chromium via Playwright required
- Hero names come from `data-tippy-content` attributes on `.pick` divs (NOT img alt text)
- Map container: `.map__finished-v2`
- Match ID: `.map__finished-v2__head small`
- Team names: `.team__title-name .name`
- Side: `.team__title-name .side.radiant` / `.side.dire`
- Hero picks: `.map__finished-v2__pick .heroes .pick[data-tippy-content]`

## Target Events (TI 2026 Closed Qualifiers)
| Region | URL |
|--------|-----|
| Europe | /the-international-2026-europe-closed-qualifier |
| Southeast Asia | /the-international-2026-southeast-asia-closed-qualifier |
| North America | /the-international-2026-north-america-closed-qualifier |
| South America | /the-international-2026-south-america-closed-qualifier |
| China | /the-international-2026-china-closed-qualifier |

## Scrape Status (as of 2026-06-22)
- 124 games collected across Europe, SEA, SA, China
- North America: 0 games (qualifier hasn't started)
- Europe/SEA/SA: partially complete — later bracket rounds still TBD/live
- Re-run `python match_scrape.py --all` once qualifiers finish to fill in remaining games

## Planned Next Steps
1. Re-scrape when all qualifiers finish (especially NA + later EU/SEA/SA rounds)
2. EDA: hero pick frequencies, radiant/dire win rate, dataset size check
3. Feature engineering: one-hot encode picks (two 130-dim vectors per game) + side
4. Baseline model: logistic regression (use stratz_synergy_score + stratz_radiant_win_prob as features)
5. Improve: XGBoost/LightGBM for hero interaction effects
6. Expand dataset to more tournaments for better generalization

## Stratz Features — Status
API token stored in `.env` (expires 2027-06-18, default tier: ~2000 calls/hour)

### stratz_radiant_win_prob (87/124 games)
- Script: `stratz_synergy.py` — fetches real match player data from Stratz, calls `plus { draft }`,
  computes weighted average of 41-bucket `winValues` weighted by `durationValues`.
- **Blocked on Kez (heroId=145) and Largo (heroId=155)**: `plus { draft }` returns
  "A Player's HeroId Value is an unsupported value" for these two newest heroes (36 games affected).
- `draftMissingLetter` API endpoint returns "Error executing document" for all parameter variants;
  root cause unclear (possible server-side limitation for programmatic tokens).
- The ROSH website's +2.9/−2.9 scores do NOT use `plus { draft }` — they compute client-side
  from pre-fetched `heroStats.matchUp` pairwise data. `plus { draft }` is a separate simulation model.

### stratz_synergy_score (123/124 games)
- Script: `stratz_matchup.py` — fetches `heroStats.matchUp(take=160, matchLimit=0)` for all heroes
  in 2 API calls total, then computes draft advantage locally.
- Formula: sum of pairwise within-team `synergy_with` + cross-team `synergy_vs` for radiant,
  minus the same for dire. Mirrors the ROSH website's TeamTrueSynergy calculation.
- Works for ALL heroes including Kez and Largo. 1 game missing (empty picks, bad DLTV row).

### Key schema facts
- Map container: `.map__finished-v2` | Match ID: `.map__finished-v2__head small`
- Hero names: `data-tippy-content` on `.pick` divs (NOT img alt text)
- `PlusDraftPlayerRequestType` fields: slot (0-9; dire raw 128-132 → subtract 123),
  heroId, steamAccountId, position (POSITION_1..5), rank (0=unknown)
- `gameVersionId=182` is currently the latest patch
- Dire player slots in raw match data: 128–132 (remap to 5–9 for the API)
- PlusQuery fields: draft, draftMissingLetter (returns PlusLetterType enum: A/B/C/D/F/S),
  playerMatchHistory, playerHeroHighlight, teamHeroStatus

## Key Risks
- Dataset size: 124 games so far, target ~200+ once all qualifiers finish; likely need more tournaments
- Patch sensitivity: hero strength shifts each patch; consider recency weighting

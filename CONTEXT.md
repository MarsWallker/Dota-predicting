# Dota 2 Match Predictor — Project Context

## Goal
Predict Dota 2 professional match outcomes using two feature families:
1. **Draft synergy** — Stratz `heroStats.matchUp` pairwise scores
2. **Team power rankings** — Liquipedia Glicko-2 weekly points

---

## Datasets

| File | Games | Description |
|---|---|---|
| `match_data_tier2_pro.csv` | 269 | TI 2026 + EWC 2026 Closed Qualifiers |
| `match_data_tier1_pro.csv` | 406 | PGL Wallachia S8, DreamLeague S29, BLAST Slam 7 |
| `match_data_tier1_pro_with_ratings.csv` | 365 | Tier 1 + Liquipedia Glicko-2 ratings joined |
| `team_ratings.csv` | 20 teams | Rank, team name, points, region (Jun 21 snapshot) |

Tournament start dates (from Stratz match timestamps):
- PGL Wallachia S8: 2026-04-18
- DreamLeague S29: 2026-05-13
- BLAST Slam 7: 2026-05-26

---

## Scripts

| Script | Purpose |
|---|---|
| `match_scrape.py` | DLTV scraper; Stratz fallback for empty picks |
| `stratz_picks.py` | Stratz match picks helper (used as fallback) |
| `stratz_matchup.py` | Computes TeamTrueSynergy score per game; backfills empty picks |
| `synergy_model.py` | Logistic regression: synergy -> P(radiant_win) |
| `scrape_rankings.py` | Fetches Liquipedia Glicko-2 ratings; joins onto tier 1 CSV |
| `ratings_model.py` | Rating disparity contribution; combined model; BLAST Slam 7 section |
| `blast7_analysis.py` | Deep diagnostics on BLAST Slam 7 (calibration, quintiles, marginals) |
| `historical_ratings_model.py` | Per-tournament models using pre-tournament weekly rating snapshots |
| `blast7_table.py` | BLAST Slam 7 points-diff to win% table; selective synergy threshold analysis |

---

## Feature Engineering

### Draft Synergy (TeamTrueSynergy)
- Fetched via Stratz GraphQL `heroStats.matchUp(take=160, matchLimit=0)`
- Within-team synergy: all pairs (i < j) on same side, `synergy_with[(A,B)]`
- Cross-team synergy: all 25 pairs across sides, `synergy_vs[(A,B)]` both directions
- Score = radiant_synergy - dire_synergy

### Team Power Ratings
- Source: Liquipedia Portal:Rankings (Glicko-2 system), fetched via MediaWiki API
  - URL: `https://liquipedia.net/dota2/api.php?action=parse&oldid=2377167&prop=text&format=json`
  - User-Agent required; gzip decompression
- Weekly snapshots available: May 24, May 31, Jun 07, Jun 14, Jun 21 (2026)
- Chart JSON embedded in `<template class="navigation-not-searchable charts-chart">` elements
- 20 teams tracked; Team Yandex chart absent (appeared at rank 1 only in Jun 21 update) -- proxied at 1786 pts constant
- Team Liquid only has data from Jun 07 onward

### Temporal Validity of Snapshots
| Tournament | Rating snapshot used | Status |
|---|---|---|
| PGL Wallachia S8 | May 24 (earliest available) | Post-tournament -- ratings reflect results |
| DreamLeague S29 | May 24 (earliest available) | Mid-tournament -- 11 days in |
| BLAST Slam 7 | May 24 (2 days before start) | Pre-tournament -- temporally valid |

---

## Model Results

### Synergy-only logistic regression
| Dataset | CV Accuracy | Top-quintile accuracy |
|---|---|---|
| Tier 2 (qualifiers) | 55.2% | 64.8% |
| Tier 1 (main events) | 50.3% | 59.8% |

### Rating diff contribution (full tier 1, June 21 snapshot)
- +100 Glicko pts => +12.3pp win probability
- Combined (synergy + rating diff) 5-fold CV: 61.4% accuracy

### Per-tournament models (pre-tournament Glicko-2 snapshot)
| Tournament | Games | Rating diff only | Combined | +100 pts effect |
|---|---|---|---|---|
| PGL Wallachia S8 | 109 | 53.2% / AUC 0.591 | 46.9% (worse) | +6.7 pp |
| DreamLeague S29 | 165 | 63.0% / AUC 0.661 | 61.8% / AUC 0.633 | +12.9 pp |
| BLAST Slam 7 | 91 | 66.1% / AUC 0.664 | 64.0% / AUC 0.651 | +25.8 pp |

Effect size scales with temporal validity: the cleaner the pre-tournament snapshot, the stronger the rating signal.

### BLAST Slam 7 deep analysis (June 21 snapshot, 91 games)
- Rating diff alone: 69.4% accuracy, AUC 0.757
- Combined: marginal synergy contribution -0.001 acc / -0.002 AUC
- Calibration: predicted <30% -> actual 20%; predicted >70% -> actual 83.3%
- Strong dire (prob <35%): 73.1% correct; Strong radiant (prob >65%): 82.4% correct
- +100 Glicko pts => +36.1pp win probability shift

### BLAST Slam 7 -- points diff to win probability (pre-tournament May 24 snapshot)
Model: P(win) = sigmoid(0.01034 * rating_diff - 0.185); baseline 45.4%

| Pts diff | Win % |
|---|---|
| -200 | 9.5% |
| -100 | 22.8% |
| -50 | 33.1% |
| 0 | 45.4% |
| +50 | 58.2% |
| +100 | 70.0% |
| +200 | 86.8% |
| +300 | 94.9% |

### Selective synergy analysis (BLAST Slam 7, |synergy| > 20 threshold)
- 26 games have |synergy| > 20; 65 games have |synergy| <= 20
- Within strong-synergy games: adding synergy gives +3.3pp accuracy but -0.033 AUC (overfitting on 26 games)
- Full-dataset selective strategy (use synergy only where |syn| > 20): 63.7% acc, AUC 0.672 vs 66.1% acc, AUC 0.664 for rating diff alone
- Synergy coefficient in strong-synergy games: +0.0136 (vs rating_diff +0.0096) -- direction is correct but sample too small
- Conclusion: ~80-130 strong-synergy games needed to reliably isolate the effect

---

## Key Findings

1. **Rating diff dominates at tier 1.** A 100-point Glicko advantage translates to roughly 25pp win probability shift when using pre-tournament ratings (BLAST Slam 7).

2. **Synergy has real but weak signal.** It works modestly at tier 2 (qualifiers) where team skill gaps are smaller. At tier 1, skill mismatch swamps draft effects. Synergy becomes noise when combined with a strong rating feature.

3. **Temporal validity matters.** Using post-tournament ratings to predict that tournament's games gives AUC 0.591 (Wallachia). Using pre-tournament ratings gives AUC 0.664 (BLAST Slam 7). The same teams, the same games -- the difference is whether the feature was measured before or after the outcomes.

4. **Dire-side advantage exists.** The intercept in all BLAST Slam 7 models is negative (~-0.19), implying radiant baseline win rate of ~45% in this dataset.

5. **Synergy threshold idea is unconfirmed.** Restricting synergy to games where |synergy| > 20 is theoretically motivated but 26 games is insufficient to validate.

---

## Data Sources & APIs

- **DLTV**: Match/draft scraping -- Playwright-based scraper
- **Stratz GraphQL API**: `https://api.stratz.com/graphql` -- Bearer token in `.env` (expires 2027-06-18)
  - `heroStats.matchUp(take=160, matchLimit=0)` -- global pairwise synergy
  - `match(id) { players { isRadiant hero { displayName } } }` -- picks fallback
- **Liquipedia MediaWiki API**: `https://liquipedia.net/dota2/api.php` -- requires User-Agent header

## Known Issues / Caveats

- Team Yandex has no chart history on Liquipedia (missing graph row); proxied at constant 1786 pts
- Team Liquid only appears in rankings from Jun 07; BLAST Slam 7 games involving them use post-start snapshot
- Liquipedia chart data is dynamically rendered -- cannot retrieve snapshots older than the current 5-week window (May 24-Jun 21) via page revisions
- Wallachia/DreamLeague models use post/mid-tournament ratings -- treat with caution

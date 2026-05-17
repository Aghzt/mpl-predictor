# CLAUDE.md

This file gives Claude Code context for working on this repository. Read it before making changes.

## What this project is

**MPL-Predictor** is a machine learning system that predicts match outcomes for **MPL Indonesia** (Mobile Legends Professional League). The current scope is binary classification: given an upcoming series between two teams, predict which team wins and with what probability.

This is an educational / non-commercial / open-source project led by Israfil Raya (medical student, FK UMI). Long-term goal: expand to predict map scores, then pick/ban, then potentially fan-narrative simulation.

## Critical rules — DO NOT VIOLATE

These come from Liquipedia's API Terms of Use and govern everything we do:

1. **NEVER scrape HTML pages directly.** Liquipedia's ToS explicitly forbids "automated access to non-API endpoints." Use `api.php` only.
2. **Rate limits are absolute:**
   - `action=query` requests: **1 request per 2 seconds maximum**
   - `action=parse` requests: **1 request per 30 seconds maximum**
   - Violation → automatic IP ban (initially temporary, may become permanent).
3. **User-Agent must identify the project and include contact info.** It is set in `src/config.py`. Never blank it. Never use a generic browser UA to "look like a user."
4. **Cache aggressively.** Every API response is cached in `data/mpl.db` (`api_cache` table). Always check cache before requesting again. Default cache lifetime: 7 days.
5. **Attribution is required.** Liquipedia data is CC-BY-SA 3.0. Any output that uses this data (web UI, paper, report) must credit Liquipedia.
6. **Be resumable.** Long scrapes (hours-long) must be safe to interrupt and resume. The `scrape_jobs` table tracks state.

## Architectural decisions already made

- **Primary data source: Liquipedia.** No other source has comparable historical coverage of MPL ID with structured data. Other sources (MPL official site, escharts, YouTube VOD) are supplementary, only added when Liquipedia gaps justify it.
- **Storage: SQLite.** Single file (`data/mpl.db`), zero-config, more than enough capacity for ~10K matches + features. Migrate to Postgres only if real bottleneck appears.
- **Wikitext parser: `mwparserfromhell`** (preferred over `wikitextparser` — more mature, handles Liquipedia's nested templates better).
- **ML model: Gradient Boosting (XGBoost).** Not neural networks — data is tabular, sample size is small (~1,000 matches), interpretability matters. Elo rating is computed as a feature, not a competing model.
- **Train/test split: chronological, not random.** Train on older seasons, test on the newest. Random split leaks future info into past via patch meta correlation.
- **Time decay weights.** Recent matches matter more than old. Use exponential decay on training weights.

## Architectural decisions deliberately deferred

- Pick/ban prediction: out of scope for v1. Requires VOD data that's hard to get reliably.
- Match duration prediction: nice-to-have, but second priority after winner accuracy.
- Multi-region modeling (MPL PH, MPL MY): scope creep risk; only do this if MPL ID data is insufficient for stable training.

## Project structure

```
mpl-predictor/
├── CLAUDE.md              # This file
├── README.md              # Human-facing overview
├── LICENSE                # MIT
├── pyproject.toml         # Dependencies + project metadata
├── .env.example           # Template for user config (User-Agent, paths)
├── data/
│   ├── raw/               # Raw cached API responses (gitignored)
│   ├── processed/         # Cleaned exports (parquet, csv)
│   └── mpl.db             # SQLite database (gitignored)
├── src/
│   ├── config.py          # Config loaded from .env
│   ├── db/
│   │   ├── schema.sql     # Database schema
│   │   └── models.py      # DB access layer
│   ├── scrapers/
│   │   ├── client.py      # MediaWiki API client (rate-limited, cached)
│   │   ├── tournaments.py # Parse season pages
│   │   ├── teams.py       # Parse team pages
│   │   └── jobs.py        # Job queue / resume logic
│   ├── features/
│   │   ├── elo.py         # Elo rating computation
│   │   ├── rolling.py     # Rolling winrate, form, h2h
│   │   └── builder.py     # Assemble feature vector for each match
│   ├── models/
│   │   ├── train.py       # Train XGBoost
│   │   ├── evaluate.py    # Walk-forward validation
│   │   └── predict.py     # Predict an upcoming series
│   └── cli.py             # Typer-based CLI: scrape, train, predict, eval
└── tests/                 # Unit tests
```

## Common workflows

### Initial bulk scrape (run once per project)

```bash
mpl scrape init                  # Seed scrape_jobs queue with all MPL ID seasons
mpl scrape run --resume          # Process queue, respecting rate limits
```

The full historical scrape (Seasons 1-17 + teams + players) at the parse rate limit takes several hours. The scraper is idempotent: kill it, restart, it picks up from `scrape_jobs.status='pending'`.

### Incremental update (run weekly during MPL season)

```bash
mpl scrape update --season 17    # Refresh just the current season page
```

### Training

```bash
mpl features build               # Compute Elo + rolling features for every match
mpl train --model xgboost        # Train on all seasons except the holdout
mpl evaluate --holdout S17       # Walk-forward eval on Season 17
```

### Prediction

```bash
mpl predict --team1 "ONIC Esports" --team2 "RRQ Hoshi"
# Output: { "team1_win_prob": 0.62, "confidence": "medium", "key_features": [...] }
```

## Gotchas

1. **Team renames.** Liquid AURA → Team Liquid ID in S14. Aerowolf Pro Team → Genflix Aerowolf → Aerowolf Limax. The `team_aliases` table maps historical names to a canonical `team_id`. Always join through aliases when matching team names from wikitext.

2. **Nested templates.** Liquipedia uses templates inside templates (e.g., `{{Match|opponent1={{Opponent|team=ONIC}}|...}}`). `mwparserfromhell` handles this; navigate the tree, don't regex.

3. **Patch info is at season level, not match level.** Liquipedia rarely records the exact patch for an individual game. We store the patch *range* on `tournaments.patches` and approximate per-game patch by date interpolation.

4. **`action=parse` is the slow one.** When designing a scrape job, prefer `action=query` (which lists pages, categories, etc.) until you actually need the page content. Bulk-listing all team pages costs ~2 sec; fetching their content costs 30 sec each.

5. **Wikitext is not HTML.** Don't try to parse rendered output with BeautifulSoup. Parse wikitext directly. The visible HTML changes when Liquipedia tweaks CSS; wikitext templates are stable.

6. **Data leakage is the #1 risk.** Features for match at time T must use only data with `date < T`. The feature builder enforces this; never bypass.

7. **Be honest about uncertainty.** A 60% prediction is meaningfully different from 90%. The model outputs calibrated probabilities; downstream code must not round them prematurely.

## When in doubt

- Check this file first.
- If a design decision isn't documented here, raise it with Israfil before committing — these decisions compound.
- Liquipedia's API help: their Discord `#api-help` channel.
- Liquipedia ToS reference: https://liquipedia.net/api-terms-of-use

## Attribution

This project uses data from Liquipedia (https://liquipedia.net/mobilelegends), licensed under CC-BY-SA 3.0. Liquipedia is maintained by community volunteers and is the most comprehensive single source of esports tournament data.

# MPL-Predictor

A match-winner prediction system for **MPL Indonesia** (Mobile Legends Professional League), built for educational and research purposes.

> **Status:** v0.1 — scaffolding. Active development.

## What it does

Given an upcoming MPL ID series between two teams, predicts:
- Which team is likely to win
- The win probability (calibrated, not just argmax)
- Which features drove the prediction (for interpretability)

Future scope (post v1): map score prediction, pick/ban prediction.

## How it works

1. **Data layer.** Pulls historical match data from Liquipedia via their MediaWiki API (rate-limit-respecting, cached). Builds a SQLite database of tournaments, teams, players, rosters, series, and individual games.
2. **Feature layer.** For each match, computes:
   - Team Elo rating (chronological)
   - Recent winrate (last 5 / 10 matches)
   - Season-to-date winrate
   - Head-to-head record
   - Roster stability
   - Side preference (blue vs red side winrate)
   - Patch context
3. **Model layer.** Gradient Boosting (XGBoost) trained chronologically — train on older seasons, validate walk-forward on newer ones.
4. **Serving layer.** CLI for predictions. Web UI is out of scope for v1.

## Why these choices

See [`CLAUDE.md`](./CLAUDE.md) for architectural decisions and rationale.

## Quick start

### Prerequisites

- Python 3.11+
- `uv` (recommended) or `pip`

### Setup

```bash
# Clone
git clone https://github.com/<your-username>/mpl-predictor.git
cd mpl-predictor

# Install dependencies
uv sync   # or: pip install -e .

# Configure
cp .env.example .env
# Edit .env: set USER_AGENT with your contact info (required by Liquipedia ToS)

# Initialize database
mpl db init
```

### Run a scrape (first time)

```bash
mpl scrape init               # Seed job queue with all MPL ID seasons
mpl scrape run --resume       # Process queue (will take several hours due to API rate limits)
```

You can interrupt with Ctrl+C and resume later — progress is saved in the database.

### Train and predict

```bash
mpl features build
mpl train
mpl predict --team1 "ONIC Esports" --team2 "RRQ Hoshi"
```

## Performance expectations

Set realistic targets up front. For binary match outcome prediction in esports:

| Baseline | Accuracy |
|---|---|
| Coin flip | 50% |
| "Always pick higher seed" | 60–65% |
| Elo only | 60–63% |
| **Gradient Boosting + engineered features (target v1)** | **65–70%** |
| With draft data (v2) | 70–75% |
| Theoretical ceiling | ~78–80% |

Anything above 65% is a respectable production model. The remaining gap to 100% is mostly irreducible (upsets, mental factors, game-day form).

## Attribution

This project uses data from [Liquipedia](https://liquipedia.net/mobilelegends), licensed under CC-BY-SA 3.0. We extend our thanks to the volunteer editors who maintain that resource.

This project is not affiliated with or endorsed by Moonton or any MPL team.

## License

MIT — see [`LICENSE`](./LICENSE).

## Contributing

Issues and PRs welcome. Before contributing, please read [`CLAUDE.md`](./CLAUDE.md) for project conventions and architectural decisions.

"""Elo rating computation for MPL teams.

Why Elo:
- Interpretable: difference in rating directly implies win probability
- Cheap to compute, cheap to update
- Works as a strong baseline AND as a feature for the main XGBoost model
- Handles new teams via cold-start rating

Mechanics:
- Each team starts at `initial_rating` (default 1500).
- After a series, both teams' ratings are updated based on:
    - actual outcome (1 = team1 won, 0 = team2 won)
    - expected outcome (from rating difference)
- K-factor controls update magnitude. Higher K = more reactive, more noise.

We process series CHRONOLOGICALLY. A team's rating at time T is computed
from all series with date < T. This avoids data leakage when used as a feature.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class EloConfig:
    initial_rating: float = 1500.0
    k_factor: float = 32.0          # FIDE-style; tune later
    home_advantage: float = 0.0     # MPL is offline neutral; keep 0 for now
    margin_multiplier: bool = True  # use score margin as a bonus
    season_reset: float = 0.25      # regress (1 - season_reset) toward mean at each new season
                                    # 0.0 = no reset, 1.0 = full reset to initial_rating

    def __post_init__(self) -> None:
        if self.k_factor <= 0:
            raise ValueError("k_factor must be positive")
        if not 0.0 <= self.season_reset <= 1.0:
            raise ValueError("season_reset must be in [0, 1]")


@dataclass
class EloTracker:
    """Stateful Elo tracker that ingests series chronologically."""

    config: EloConfig = field(default_factory=EloConfig)
    ratings: dict[int, float] = field(default_factory=dict)

    def get(self, team_id: int) -> float:
        """Current rating for `team_id` (cold-start to initial_rating)."""
        return self.ratings.get(team_id, self.config.initial_rating)

    def expected(self, rating_a: float, rating_b: float) -> float:
        """Classic Elo expected score formula."""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def update(
        self,
        team1_id: int,
        team2_id: int,
        score1: int,
        score2: int,
    ) -> tuple[float, float]:
        """Update ratings for one series. Returns ratings AFTER update."""
        if score1 == score2:
            # Draws are vanishingly rare in MOBA series, but treat them carefully.
            actual = 0.5
        else:
            actual = 1.0 if score1 > score2 else 0.0

        r1 = self.get(team1_id)
        r2 = self.get(team2_id)
        exp1 = self.expected(r1, r2)

        k = self.config.k_factor
        if self.config.margin_multiplier:
            # Modest bonus for dominant wins. Bounded so a 3-0 doesn't break Elo.
            margin = abs(score1 - score2)
            k = k * (1.0 + 0.25 * (margin - 1)) if margin > 1 else k

        delta = k * (actual - exp1)
        self.ratings[team1_id] = r1 + delta
        self.ratings[team2_id] = r2 - delta
        return self.ratings[team1_id], self.ratings[team2_id]


def compute_elo_timeline(
    series_df: pd.DataFrame,
    config: EloConfig | None = None,
) -> pd.DataFrame:
    """Compute Elo for every team at every point in time.

    Input columns required: series_id, team1_id, team2_id, score1, score2, series_date
    Optional column: season  (used for season-boundary rating reset)

    Output: input df + four new columns:
        team1_rating_before, team2_rating_before  -- ratings going IN (no leakage)
        team1_rating_after,  team2_rating_after   -- ratings going OUT
    """
    if config is None:
        config = EloConfig()
    tracker = EloTracker(config=config)

    required = {"team1_id", "team2_id", "score1", "score2", "series_date"}
    missing = required - set(series_df.columns)
    if missing:
        raise ValueError(f"series_df missing required columns: {missing}")

    has_season = "season" in series_df.columns
    df = series_df.sort_values("series_date").reset_index(drop=True).copy()

    before1, before2, after1, after2 = [], [], [], []
    current_season: int | None = None

    for row in df.itertuples(index=False):
        # Season soft-reset: regress ratings toward initial_rating at each new season.
        if has_season and config.season_reset > 0.0:
            row_season = getattr(row, "season", None)
            if row_season is not None and row_season != current_season:
                if current_season is not None:
                    for team_id in list(tracker.ratings.keys()):
                        r = tracker.ratings[team_id]
                        tracker.ratings[team_id] = (
                            r + config.season_reset * (config.initial_rating - r)
                        )
                current_season = row_season

        r1_before = tracker.get(row.team1_id)
        r2_before = tracker.get(row.team2_id)
        r1_after, r2_after = tracker.update(
            row.team1_id, row.team2_id, int(row.score1), int(row.score2)
        )
        before1.append(r1_before)
        before2.append(r2_before)
        after1.append(r1_after)
        after2.append(r2_after)

    df["team1_rating_before"] = before1
    df["team2_rating_before"] = before2
    df["team1_rating_after"] = after1
    df["team2_rating_after"] = after2
    return df


def baseline_win_prob(rating_a: float, rating_b: float) -> float:
    """Probability team A beats team B given current ratings. Pure function."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

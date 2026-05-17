"""Feature builder: assemble the training matrix from raw series."""

from __future__ import annotations

import pandas as pd

from src.db.models import connect
from src.features.elo import EloConfig, baseline_win_prob, compute_elo_timeline
from src.features.rolling import (
    blue_side_winrate,
    head_to_head,
    recent_winrate,
    rest_days,
    score_margin,
    season_winrate,
)


def load_series() -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql_query(
            """
            SELECT
                s.id           AS series_id,
                s.tournament_id,
                s.stage,
                s.team1_id,
                s.team2_id,
                s.score1,
                s.score2,
                s.winner_team_id,
                s.best_of,
                s.series_date,
                t.region,
                t.season,
                t.patches
            FROM series s
            JOIN tournaments t ON t.id = s.tournament_id
            WHERE s.winner_team_id IS NOT NULL
              AND s.series_date IS NOT NULL
            ORDER BY s.series_date ASC
            """,
            conn,
        )


def load_games() -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql_query(
            """
            SELECT g.series_id, g.game_number, g.team1_side, g.team2_side,
                   g.winner_team_id, g.duration_seconds
            FROM games g
            """,
            conn,
        )


def build_features(
    elo_config: EloConfig | None = None,
    rolling_windows: tuple[int, ...] = (3, 5, 10),
) -> pd.DataFrame:
    """Return one row per series with all engineered features."""
    df = load_series()
    if df.empty:
        raise RuntimeError("No series in database yet. Run `mpl scrape run` first.")

    games_df = load_games()

    df = compute_elo_timeline(df, config=elo_config)

    for w in rolling_windows:
        df = recent_winrate(df, window=w)

    df = season_winrate(df)
    df = rest_days(df)
    df = score_margin(df)
    df = blue_side_winrate(df, games_df)
    df = head_to_head(df)

    # Fill h2h NaN with Elo-based expected win probability
    elo_prior = df.apply(
        lambda r: baseline_win_prob(r["team1_rating_before"], r["team2_rating_before"]),
        axis=1,
    )
    df["h2h_winrate_team1"] = df["h2h_winrate_team1"].fillna(elo_prior)

    df["rating_diff"]    = df["team1_rating_before"] - df["team2_rating_before"]
    df["form3_diff"]     = df["team1_recent_winrate_3"]  - df["team2_recent_winrate_3"]
    df["form5_diff"]     = df["team1_recent_winrate_5"]  - df["team2_recent_winrate_5"]
    df["season_wr_diff"] = df["team1_season_winrate"]    - df["team2_season_winrate"]
    df["margin_diff"]    = df["team1_avg_margin"]        - df["team2_avg_margin"]
    df["blue_wr_diff"]   = df["team1_blue_winrate"]      - df["team2_blue_winrate"]

    # Playoff flag: Bo5/Bo7 series (playoffs) have different dynamics
    df["is_playoff"] = (df["best_of"] > 3).astype(int)

    df["target"] = (df["score1"] > df["score2"]).astype(int)

    feature_cols = [
        "series_id", "series_date", "season", "team1_id", "team2_id",
        "team1_rating_before", "team2_rating_before",
        "team1_rating_after",  "team2_rating_after",
        "rating_diff",
        "form3_diff", "form5_diff", "season_wr_diff", "margin_diff", "blue_wr_diff",
        *[f"team1_recent_winrate_{w}" for w in rolling_windows],
        *[f"team2_recent_winrate_{w}" for w in rolling_windows],
        "team1_season_winrate", "team2_season_winrate",
        "team1_rest_days",      "team2_rest_days",
        "team1_avg_margin",     "team2_avg_margin",
        "team1_blue_winrate",   "team1_red_winrate",
        "team2_blue_winrate",   "team2_red_winrate",
        "h2h_winrate_team1",
        "is_playoff",
        "target",
    ]
    return df[feature_cols]

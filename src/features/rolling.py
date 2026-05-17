"""Rolling features: recent winrate, form streaks, head-to-head.

All features here MUST be leak-free: a feature for match at time T uses only
data with `series_date < T`. Enforced via cumulative ops on sorted data.
"""

from __future__ import annotations

import pandas as pd


def recent_winrate(series_df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """For each team, winrate over their last `window` series before this one.

    Returns df + two new columns:
        team1_recent_winrate_{window}
        team2_recent_winrate_{window}

    Uses min_periods=1 so teams with < window games get a valid (partial) value
    instead of NaN — avoids dropping early-season rows from training.
    """
    df = series_df.sort_values("series_date").reset_index(drop=True).copy()

    rows = []
    for r in df.itertuples(index=False):
        rows.append({"series_id": r.series_id, "team_id": r.team1_id,
                     "won": 1 if r.score1 > r.score2 else 0,
                     "series_date": r.series_date})
        rows.append({"series_id": r.series_id, "team_id": r.team2_id,
                     "won": 1 if r.score2 > r.score1 else 0,
                     "series_date": r.series_date})
    long_df = pd.DataFrame(rows).sort_values(["team_id", "series_date"])

    long_df["recent_winrate"] = (
        long_df.groupby("team_id")["won"]
        .transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())
    )

    wr_map = long_df.set_index(["series_id", "team_id"])["recent_winrate"]
    df[f"team1_recent_winrate_{window}"] = df.apply(
        lambda r: wr_map.get((r["series_id"], r["team1_id"])), axis=1
    )
    df[f"team2_recent_winrate_{window}"] = df.apply(
        lambda r: wr_map.get((r["series_id"], r["team2_id"])), axis=1
    )
    return df


def season_winrate(series_df: pd.DataFrame) -> pd.DataFrame:
    """For each series, each team's win rate so far in the current season.

    Resets at the start of every season — captures within-season momentum.
    Returns df + two new columns:
        team1_season_winrate
        team2_season_winrate

    NaN for a team's first match of the season (no prior data); filled with 0.5.
    """
    df = series_df.sort_values("series_date").reset_index(drop=True).copy()

    rows = []
    for r in df.itertuples(index=False):
        rows.append({"series_id": r.series_id, "team_id": r.team1_id,
                     "won": 1 if r.score1 > r.score2 else 0,
                     "series_date": r.series_date, "season": r.season})
        rows.append({"series_id": r.series_id, "team_id": r.team2_id,
                     "won": 1 if r.score2 > r.score1 else 0,
                     "series_date": r.series_date, "season": r.season})
    long_df = pd.DataFrame(rows).sort_values(["team_id", "season", "series_date"])

    # Cumulative winrate within each (team, season), shifted to exclude current row
    long_df["season_wr"] = (
        long_df.groupby(["team_id", "season"])["won"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )
    long_df["season_wr"] = long_df["season_wr"].fillna(0.5)

    wr_map = long_df.set_index(["series_id", "team_id"])["season_wr"]
    df["team1_season_winrate"] = df.apply(
        lambda r: wr_map.get((r["series_id"], r["team1_id"])), axis=1
    )
    df["team2_season_winrate"] = df.apply(
        lambda r: wr_map.get((r["series_id"], r["team2_id"])), axis=1
    )
    return df


def rest_days(series_df: pd.DataFrame) -> pd.DataFrame:
    """Days since each team last played, capped at 30 (longer rest ≈ cold start).

    Returns df + two new columns:
        team1_rest_days, team2_rest_days
    """
    df = series_df.sort_values("series_date").reset_index(drop=True).copy()
    dates = pd.to_datetime(df["series_date"])

    rows = []
    for i, r in df.iterrows():
        rows.append({"series_id": r["series_id"], "team_id": r["team1_id"],
                     "date": dates[i]})
        rows.append({"series_id": r["series_id"], "team_id": r["team2_id"],
                     "date": dates[i]})
    long_df = pd.DataFrame(rows).sort_values(["team_id", "date"])

    long_df["prev_date"] = long_df.groupby("team_id")["date"].shift(1)
    long_df["rest"] = (long_df["date"] - long_df["prev_date"]).dt.days.clip(upper=30)
    long_df["rest"] = long_df["rest"].fillna(14)  # unknown first match → neutral 14

    rd_map = long_df.set_index(["series_id", "team_id"])["rest"]
    df["team1_rest_days"] = df.apply(
        lambda r: rd_map.get((r["series_id"], r["team1_id"])), axis=1
    )
    df["team2_rest_days"] = df.apply(
        lambda r: rd_map.get((r["series_id"], r["team2_id"])), axis=1
    )
    return df


def blue_side_winrate(series_df: pd.DataFrame, games_df: pd.DataFrame) -> pd.DataFrame:
    """Each team's rolling win rate when playing on blue side (before this match).

    Blue side in MLBB has a real win-rate advantage (~55%) on many patches.
    Teams that exploit blue side well are more predictable.

    Returns df + four new columns:
        team1_blue_winrate, team1_red_winrate
        team2_blue_winrate, team2_red_winrate
    """
    df = series_df.sort_values("series_date").reset_index(drop=True).copy()

    # Join games with series to get team + side + outcome per game
    g = games_df.copy()
    s_lookup = df[["series_id", "team1_id", "team2_id", "series_date"]].copy()
    g = g.merge(s_lookup, on="series_id", how="inner")

    rows = []
    for _, row in g.iterrows():
        if pd.isna(row["winner_team_id"]):
            continue
        won = int(row["winner_team_id"])
        for team_col, side_col in [("team1_id", "team1_side"), ("team2_id", "team2_side")]:
            tid  = row[team_col]
            side = row[side_col]
            if pd.isna(side):
                continue
            rows.append({
                "series_id":   row["series_id"],
                "team_id":     tid,
                "side":        side,
                "won":         1 if tid == won else 0,
                "series_date": row["series_date"],
            })

    if not rows:
        for col in ["team1_blue_winrate", "team1_red_winrate",
                    "team2_blue_winrate", "team2_red_winrate"]:
            df[col] = 0.5
        return df

    long_df = pd.DataFrame(rows).sort_values(["team_id", "side", "series_date"])

    long_df["side_wr"] = (
        long_df.groupby(["team_id", "side"])["won"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    long_df["side_wr"] = long_df["side_wr"].fillna(0.5)

    # Aggregate to series level: take last game value for (team, series, side)
    last_side = (
        long_df.sort_values("series_date")
        .groupby(["series_id", "team_id", "side"])["side_wr"]
        .last()
        .reset_index()
    )

    def _lookup(sid, tid, side):
        row = last_side[
            (last_side["series_id"] == sid) &
            (last_side["team_id"] == tid) &
            (last_side["side"] == side)
        ]
        return float(row["side_wr"].iloc[0]) if len(row) > 0 else 0.5

    df["team1_blue_winrate"] = df.apply(lambda r: _lookup(r["series_id"], r["team1_id"], "blue"), axis=1)
    df["team1_red_winrate"]  = df.apply(lambda r: _lookup(r["series_id"], r["team1_id"], "red"),  axis=1)
    df["team2_blue_winrate"] = df.apply(lambda r: _lookup(r["series_id"], r["team2_id"], "blue"), axis=1)
    df["team2_red_winrate"]  = df.apply(lambda r: _lookup(r["series_id"], r["team2_id"], "red"),  axis=1)
    return df


def score_margin(series_df: pd.DataFrame) -> pd.DataFrame:
    """Each team's rolling average score margin (team_score - opp_score) per series.

    A team consistently winning 3-0 vs 3-2 is a signal of dominance.
    Returns df + two new columns:
        team1_avg_margin, team2_avg_margin  (positive = win-dominant)
    """
    df = series_df.sort_values("series_date").reset_index(drop=True).copy()

    rows = []
    for r in df.itertuples(index=False):
        rows.append({"series_id": r.series_id, "team_id": r.team1_id,
                     "margin": r.score1 - r.score2, "series_date": r.series_date})
        rows.append({"series_id": r.series_id, "team_id": r.team2_id,
                     "margin": r.score2 - r.score1, "series_date": r.series_date})
    long_df = pd.DataFrame(rows).sort_values(["team_id", "series_date"])

    long_df["avg_margin"] = (
        long_df.groupby("team_id")["margin"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    long_df["avg_margin"] = long_df["avg_margin"].fillna(0.0)

    mg_map = long_df.set_index(["series_id", "team_id"])["avg_margin"]
    df["team1_avg_margin"] = df.apply(lambda r: mg_map.get((r["series_id"], r["team1_id"])), axis=1)
    df["team2_avg_margin"] = df.apply(lambda r: mg_map.get((r["series_id"], r["team2_id"])), axis=1)
    return df


def head_to_head(series_df: pd.DataFrame) -> pd.DataFrame:
    """For each series, team1's h2h winrate vs team2 over PRIOR meetings only.

    Returns df + new column:
        h2h_winrate_team1   -- NaN if they've never played before
    """
    df = series_df.sort_values("series_date").reset_index(drop=True).copy()
    df["pair_key"] = df.apply(
        lambda r: tuple(sorted([r["team1_id"], r["team2_id"]])), axis=1
    )
    df["team1_won"] = (df["score1"] > df["score2"]).astype(int)

    h2h: list[float] = []
    for idx, row in df.iterrows():
        prior = df.loc[(df.index < idx) & (df["pair_key"] == row["pair_key"])]
        if prior.empty:
            h2h.append(float("nan"))
            continue
        wins = sum(
            h["team1_won"] if h["team1_id"] == row["team1_id"] else 1 - h["team1_won"]
            for _, h in prior.iterrows()
        )
        h2h.append(wins / len(prior))

    df["h2h_winrate_team1"] = h2h
    return df.drop(columns=["pair_key", "team1_won"])

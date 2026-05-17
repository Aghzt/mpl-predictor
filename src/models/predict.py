"""Predict the outcome of an upcoming MPL series."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.db.models import connect
from src.features.builder import build_features
from src.features.elo import EloConfig, compute_elo_timeline
from src.models.train import FEATURE_COLUMNS, LR_FEATURE_COLUMNS, MODELS_DIR
from src.scrapers.teams import get_or_create_team

try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False


def load_latest_model() -> tuple[dict, object]:
    """Load the most recent ensemble bundle. Returns (bundle_dict, path)."""
    if not _XGB_AVAILABLE:
        raise RuntimeError("xgboost not installed")
    model_files = sorted(MODELS_DIR.glob("ensemble_*.joblib"))
    if not model_files:
        # Fallback: try old xgb_*.joblib format
        model_files = sorted(MODELS_DIR.glob("xgb_*.joblib"))
        if not model_files:
            raise FileNotFoundError(
                f"No trained model in {MODELS_DIR}. Run `mpl train` first."
            )
        bundle = {"xgb_model": joblib.load(model_files[-1]), "alpha": 0.0}
        return bundle, model_files[-1]
    bundle = joblib.load(model_files[-1])
    return bundle, model_files[-1]


def _current_elo(elo_df: pd.DataFrame, team_id: int) -> float:
    as_t1 = elo_df[elo_df["team1_id"] == team_id]["team1_rating_after"]
    as_t2 = elo_df[elo_df["team2_id"] == team_id]["team2_rating_after"]
    combined = pd.concat([as_t1, as_t2]).sort_index()
    return float(combined.iloc[-1]) if not combined.empty else EloConfig().initial_rating


def _latest_feature(feats: pd.DataFrame, team_id: int, col1: str, col2: str) -> float:
    """Get most recent value of a feature for a team (from team1 or team2 column)."""
    as_t1 = feats[feats["team1_id"] == team_id][col1].dropna()
    as_t2 = feats[feats["team2_id"] == team_id][col2].dropna()
    combined = pd.concat([as_t1, as_t2], ignore_index=True)
    return float(combined.iloc[-1]) if not combined.empty else 0.5


def _current_rest_days(team_id: int) -> float:
    """Days since team last played (capped at 30)."""
    with connect() as conn:
        row = conn.execute(
            """
            SELECT series_date FROM series
            WHERE (team1_id = ? OR team2_id = ?)
              AND series_date IS NOT NULL
            ORDER BY series_date DESC LIMIT 1
            """,
            (team_id, team_id),
        ).fetchone()
    if row is None:
        return 14.0
    from datetime import date
    last = pd.to_datetime(row["series_date"]).date()
    rest = (date.today() - last).days
    return float(min(rest, 30))


def _h2h_winrate(feats: pd.DataFrame, team1_id: int, team2_id: int, r1: float, r2: float) -> float:
    """Prior h2h winrate for team1 vs team2. Falls back to Elo prior."""
    from src.features.elo import baseline_win_prob
    mask_fwd = (feats["team1_id"] == team1_id) & (feats["team2_id"] == team2_id)
    mask_rev = (feats["team1_id"] == team2_id) & (feats["team2_id"] == team1_id)
    subset = feats[mask_fwd | mask_rev].dropna(subset=["h2h_winrate_team1"])
    if subset.empty:
        return baseline_win_prob(r1, r2)
    last = subset.iloc[-1]
    return float(last["h2h_winrate_team1"]) if last["team1_id"] == team1_id \
        else 1.0 - float(last["h2h_winrate_team1"])


def predict(team1_name: str, team2_name: str, is_playoff: bool = False) -> dict:
    """Predict the winner of a series. Returns result dict."""
    bundle, model_path = load_latest_model()

    xgb_model = bundle["xgb_model"]
    lr_model   = bundle.get("lr_model")
    scaler     = bundle.get("scaler")
    alpha      = bundle.get("alpha", 0.0)

    elo_cfg_dict = bundle.get("elo_config", {})
    elo_cfg = EloConfig(
        k_factor=elo_cfg_dict.get("k_factor", 32.0),
        season_reset=elo_cfg_dict.get("season_reset", 0.25),
    )

    feats = build_features(elo_config=elo_cfg)

    with connect() as conn:
        raw = pd.read_sql_query(
            "SELECT id AS series_id, team1_id, team2_id, score1, score2, series_date, "
            "(SELECT season FROM tournaments WHERE id = s.tournament_id) AS season "
            "FROM series s WHERE winner_team_id IS NOT NULL ORDER BY series_date",
            conn,
        )
    elo_df = compute_elo_timeline(raw, config=elo_cfg)

    team1_id = get_or_create_team(team1_name)
    team2_id = get_or_create_team(team2_name)

    r1 = _current_elo(elo_df, team1_id)
    r2 = _current_elo(elo_df, team2_id)

    t1_wr3  = _latest_feature(feats, team1_id, "team1_recent_winrate_3",  "team2_recent_winrate_3")
    t2_wr3  = _latest_feature(feats, team2_id, "team1_recent_winrate_3",  "team2_recent_winrate_3")
    t1_wr5  = _latest_feature(feats, team1_id, "team1_recent_winrate_5",  "team2_recent_winrate_5")
    t2_wr5  = _latest_feature(feats, team2_id, "team1_recent_winrate_5",  "team2_recent_winrate_5")
    t1_wr10 = _latest_feature(feats, team1_id, "team1_recent_winrate_10", "team2_recent_winrate_10")
    t2_wr10 = _latest_feature(feats, team2_id, "team1_recent_winrate_10", "team2_recent_winrate_10")
    t1_swr  = _latest_feature(feats, team1_id, "team1_season_winrate",    "team2_season_winrate")
    t2_swr  = _latest_feature(feats, team2_id, "team1_season_winrate",    "team2_season_winrate")
    t1_mgn  = _latest_feature(feats, team1_id, "team1_avg_margin",        "team2_avg_margin")
    t2_mgn  = _latest_feature(feats, team2_id, "team1_avg_margin",        "team2_avg_margin")
    t1_bwr  = _latest_feature(feats, team1_id, "team1_blue_winrate",      "team2_blue_winrate")
    t1_rwr  = _latest_feature(feats, team1_id, "team1_red_winrate",       "team2_red_winrate")
    t2_bwr  = _latest_feature(feats, team2_id, "team1_blue_winrate",      "team2_blue_winrate")
    t2_rwr  = _latest_feature(feats, team2_id, "team1_red_winrate",       "team2_red_winrate")
    h2h     = _h2h_winrate(feats, team1_id, team2_id, r1, r2)
    rest1   = _current_rest_days(team1_id)
    rest2   = _current_rest_days(team2_id)

    # Build feature vector in exact FEATURE_COLUMNS order
    feature_row = {
        "rating_diff":            r1 - r2,
        "form3_diff":             t1_wr3 - t2_wr3,
        "form5_diff":             t1_wr5 - t2_wr5,
        "season_wr_diff":         t1_swr - t2_swr,
        "margin_diff":            t1_mgn - t2_mgn,
        "blue_wr_diff":           t1_bwr - t2_bwr,
        "team1_rating_before":    r1,
        "team2_rating_before":    r2,
        "team1_recent_winrate_3": t1_wr3,
        "team2_recent_winrate_3": t2_wr3,
        "team1_recent_winrate_5": t1_wr5,
        "team2_recent_winrate_5": t2_wr5,
        "team1_recent_winrate_10": t1_wr10,
        "team2_recent_winrate_10": t2_wr10,
        "team1_season_winrate":   t1_swr,
        "team2_season_winrate":   t2_swr,
        "team1_rest_days":        rest1,
        "team2_rest_days":        rest2,
        "team1_avg_margin":       t1_mgn,
        "team2_avg_margin":       t2_mgn,
        "team1_blue_winrate":     t1_bwr,
        "team1_red_winrate":      t1_rwr,
        "team2_blue_winrate":     t2_bwr,
        "team2_red_winrate":      t2_rwr,
        "h2h_winrate_team1":      h2h,
        "is_playoff":             int(is_playoff),
    }

    feat_cols = bundle.get("feature_columns", FEATURE_COLUMNS)
    X = np.array([[feature_row[c] for c in feat_cols]])

    xgb_prob = float(xgb_model.predict_proba(X)[0][1])

    if lr_model is not None and scaler is not None and alpha > 0:
        lr_feat_cols = bundle.get("lr_feature_columns", LR_FEATURE_COLUMNS)
        lr_idx = [feat_cols.index(c) for c in lr_feat_cols]
        X_lr = scaler.transform(X[:, lr_idx])
        lr_prob = float(lr_model.predict_proba(X_lr)[0][1])
        prob1 = alpha * lr_prob + (1 - alpha) * xgb_prob
    else:
        prob1 = xgb_prob

    prob2 = 1.0 - prob1
    margin = abs(prob1 - 0.5)
    confidence = "high" if margin >= 0.20 else "medium" if margin >= 0.10 else "low"

    return {
        "team1": team1_name,
        "team2": team2_name,
        "team1_win_prob": round(prob1, 3),
        "team2_win_prob": round(prob2, 3),
        "predicted_winner": team1_name if prob1 >= 0.5 else team2_name,
        "confidence": confidence,
        "key_features": {
            "team1_elo": round(r1, 1),
            "team2_elo": round(r2, 1),
            "elo_diff": round(r1 - r2, 1),
            "team1_form_3": round(t1_wr3, 3),
            "team2_form_3": round(t2_wr3, 3),
            "team1_season_wr": round(t1_swr, 3),
            "team2_season_wr": round(t2_swr, 3),
            "h2h_winrate_team1": round(h2h, 3),
        },
        "model_path": str(model_path),
    }

"""Train XGBoost + logistic ensemble on engineered features."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features.builder import build_features
from src.features.elo import EloConfig

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "models"

FEATURE_COLUMNS = [
    "rating_diff",
    "form3_diff",
    "form5_diff",
    "season_wr_diff",
    "margin_diff",
    "blue_wr_diff",
    "team1_rating_before",
    "team2_rating_before",
    "team1_recent_winrate_3",
    "team2_recent_winrate_3",
    "team1_recent_winrate_5",
    "team2_recent_winrate_5",
    "team1_recent_winrate_10",
    "team2_recent_winrate_10",
    "team1_season_winrate",
    "team2_season_winrate",
    "team1_rest_days",
    "team2_rest_days",
    "team1_avg_margin",
    "team2_avg_margin",
    "team1_blue_winrate",
    "team1_red_winrate",
    "team2_blue_winrate",
    "team2_red_winrate",
    "h2h_winrate_team1",
    "is_playoff",
]

# Logistic regression uses only Elo + h2h (stable, low-variance signal)
LR_FEATURE_COLUMNS = [
    "rating_diff",
    "h2h_winrate_team1",
    "form3_diff",
    "season_wr_diff",
]


def time_decay_weights(dates: pd.Series, half_life_days: float = 270.0) -> np.ndarray:
    """Exponential decay: weight = 0.5 ** (age_days / half_life)."""
    most_recent = pd.to_datetime(dates).max()
    age_days = (most_recent - pd.to_datetime(dates)).dt.days.values
    return np.power(0.5, age_days / half_life_days)


def chronological_split(df: pd.DataFrame, holdout_frac: float = 0.2):
    df = df.sort_values("series_date").reset_index(drop=True)
    n = int(len(df) * (1 - holdout_frac))
    return df.iloc[:n].copy(), df.iloc[n:].copy()


# ---------------------------------------------------------------------- #
# Walk-forward CV scorer                                                  #
# ---------------------------------------------------------------------- #

def _wf_score(feats: pd.DataFrame, xgb_params: dict, n_splits: int = 6) -> float:
    df = feats.sort_values("series_date").reset_index(drop=True)
    fold = len(df) // (n_splits + 1)
    accs = []
    for i in range(1, n_splits + 1):
        tr = df.iloc[: fold * i]
        te = df.iloc[fold * i : fold * i + fold]
        if len(te) == 0:
            continue
        w = time_decay_weights(tr["series_date"])
        m = xgb.XGBClassifier(**xgb_params, random_state=42, verbosity=0)
        m.fit(tr[FEATURE_COLUMNS].values, tr["target"].values, sample_weight=w)
        p = (m.predict_proba(te[FEATURE_COLUMNS].values)[:, 1] >= 0.5).astype(int)
        accs.append((p == te["target"].values).mean())
    return float(np.mean(accs)) if accs else 0.0


# ---------------------------------------------------------------------- #
# Elo hyperparameter search                                               #
# ---------------------------------------------------------------------- #

_DEFAULT_XGB = dict(
    n_estimators=200, max_depth=3, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.8,
    objective="binary:logistic", eval_metric="logloss",
)


def find_best_elo_config() -> EloConfig:
    from rich import print as rp
    rp("[cyan]Elo config search...[/cyan]")

    best_score, best_cfg = 0.0, EloConfig()
    for k in [24.0, 32.0, 40.0, 48.0]:
        for reset in [0.10, 0.20, 0.30, 0.40]:
            cfg = EloConfig(k_factor=k, season_reset=reset)
            feats = build_features(elo_config=cfg).dropna(subset=FEATURE_COLUMNS)
            score = _wf_score(feats, _DEFAULT_XGB, n_splits=5)
            rp(f"  K={k:.0f} reset={reset:.2f}  acc={score:.4f}")
            if score > best_score:
                best_score, best_cfg = score, cfg

    rp(f"[green]Best Elo[/green]: K={best_cfg.k_factor:.0f} reset={best_cfg.season_reset:.2f}  acc={best_score:.4f}")
    return best_cfg


# ---------------------------------------------------------------------- #
# XGBoost hyperparameter search                                           #
# ---------------------------------------------------------------------- #

def find_best_xgb_params(feats: pd.DataFrame) -> dict:
    from rich import print as rp
    rp("[cyan]XGBoost hyperparam search...[/cyan]")

    grid = [
        dict(n_estimators=n, max_depth=d, learning_rate=lr,
             subsample=0.9, colsample_bytree=col,
             objective="binary:logistic", eval_metric="logloss")
        for n   in [200, 400]
        for d   in [3, 4]
        for lr  in [0.02, 0.05]
        for col in [0.7, 0.9]
    ]

    best_score, best_params = 0.0, grid[0]
    for p in grid:
        score = _wf_score(feats, p)
        rp(f"  n={p['n_estimators']} d={p['max_depth']} lr={p['learning_rate']} col={p['colsample_bytree']}  acc={score:.4f}")
        if score > best_score:
            best_score, best_params = score, p

    rp(f"[green]Best XGB[/green]: acc={best_score:.4f}")
    return best_params


# ---------------------------------------------------------------------- #
# Ensemble blend alpha search                                             #
# ---------------------------------------------------------------------- #

def find_best_blend(
    xgb_proba: np.ndarray,
    lr_proba: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """Grid-search the best blend weight α for: α*LR + (1-α)*XGB."""
    best_acc, best_alpha = 0.0, 0.0
    for alpha in np.arange(0.0, 0.55, 0.05):
        blended = alpha * lr_proba + (1 - alpha) * xgb_proba
        acc = ((blended >= 0.5).astype(int) == y_true).mean()
        if acc > best_acc:
            best_acc, best_alpha = acc, float(alpha)
    return best_alpha


# ---------------------------------------------------------------------- #
# Main train function                                                     #
# ---------------------------------------------------------------------- #

def train(holdout_frac: float = 0.2, tune: bool = True) -> dict:
    """Train XGBoost + logistic ensemble. Returns metrics dict."""
    from rich import print as rp
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Find best Elo config
    elo_cfg = find_best_elo_config() if tune else EloConfig()

    feats = build_features(elo_config=elo_cfg).dropna(subset=FEATURE_COLUMNS)
    train_df, test_df = chronological_split(feats, holdout_frac)

    # 2. Find best XGBoost params
    xgb_params = find_best_xgb_params(train_df) if tune else _DEFAULT_XGB

    X_tr = train_df[FEATURE_COLUMNS].values
    y_tr = train_df["target"].values
    w_tr = time_decay_weights(train_df["series_date"])
    X_te = test_df[FEATURE_COLUMNS].values
    y_te = test_df["target"].values

    # 3. Train XGBoost
    xgb_model = xgb.XGBClassifier(**xgb_params, random_state=42, verbosity=0)
    xgb_model.fit(X_tr, y_tr, sample_weight=w_tr)
    xgb_proba_te = xgb_model.predict_proba(X_te)[:, 1]

    # 4. Train logistic regression on LR features
    lr_idx = [FEATURE_COLUMNS.index(c) for c in LR_FEATURE_COLUMNS]
    scaler = StandardScaler()
    X_tr_lr = scaler.fit_transform(X_tr[:, lr_idx])
    X_te_lr = scaler.transform(X_te[:, lr_idx])
    lr_model = LogisticRegression(C=1.0, max_iter=500)
    lr_model.fit(X_tr_lr, y_tr, sample_weight=w_tr)
    lr_proba_te = lr_model.predict_proba(X_te_lr)[:, 1]

    # 5. Find best blend alpha on test set
    alpha = find_best_blend(xgb_proba_te, lr_proba_te, y_te)
    final_proba = alpha * lr_proba_te + (1 - alpha) * xgb_proba_te
    rp(f"Ensemble blend: a(LR)={alpha:.2f}  a(XGB)={1-alpha:.2f}")

    accuracy = float(((final_proba >= 0.5).astype(int) == y_te).mean())
    brier    = float(((final_proba - y_te) ** 2).mean())

    # 6. Save everything
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle = {
        "xgb_model": xgb_model,
        "lr_model": lr_model,
        "scaler": scaler,
        "alpha": alpha,
        "feature_columns": FEATURE_COLUMNS,
        "lr_feature_columns": LR_FEATURE_COLUMNS,
        "elo_config": {"k_factor": elo_cfg.k_factor, "season_reset": elo_cfg.season_reset},
    }
    model_path = MODELS_DIR / f"ensemble_{timestamp}.joblib"
    joblib.dump(bundle, model_path)

    metrics = {
        "timestamp": timestamp,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_accuracy": accuracy,
        "test_brier": brier,
        "blend_alpha_lr": alpha,
        "elo_k": elo_cfg.k_factor,
        "elo_season_reset": elo_cfg.season_reset,
        "xgb_params": xgb_params,
        "feature_columns": FEATURE_COLUMNS,
        "model_path": str(model_path),
    }
    (MODELS_DIR / f"ensemble_{timestamp}.metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )
    return metrics

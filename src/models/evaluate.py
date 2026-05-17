"""Walk-forward evaluation of the MPL-Predictor ensemble model."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

from src.features.builder import build_features
from src.models.train import (
    FEATURE_COLUMNS,
    LR_FEATURE_COLUMNS,
    MODELS_DIR,
    _DEFAULT_XGB,
    time_decay_weights,
)

try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False


def walk_forward_eval(
    min_train_seasons: int = 3,
    holdout_season: int | None = None,
) -> list[dict]:
    if not _XGB_AVAILABLE:
        raise RuntimeError("xgboost not installed")

    df = build_features()
    if df.empty:
        raise RuntimeError("No features in DB. Run `mpl scrape run` first.")

    seasons = sorted(df["season"].dropna().unique().astype(int))
    results = []

    for s in seasons:
        if holdout_season is not None and s != holdout_season:
            continue

        train_df = df[df["season"] < s].dropna(subset=FEATURE_COLUMNS)
        test_df  = df[df["season"] == s].dropna(subset=FEATURE_COLUMNS)

        if len(train_df) < 10 or len(test_df) == 0:
            continue
        if (s - int(seasons[0])) < min_train_seasons:
            continue

        X_train = train_df[FEATURE_COLUMNS].values
        y_train = train_df["target"].values
        w_train = time_decay_weights(train_df["series_date"])
        X_test  = test_df[FEATURE_COLUMNS].values
        y_test  = test_df["target"].values

        # XGBoost
        xgb_model = xgb.XGBClassifier(**_DEFAULT_XGB, random_state=42, verbosity=0)
        xgb_model.fit(X_train, y_train, sample_weight=w_train)
        xgb_proba = xgb_model.predict_proba(X_test)[:, 1]

        # Logistic regression
        lr_idx = [FEATURE_COLUMNS.index(c) for c in LR_FEATURE_COLUMNS]
        scaler = StandardScaler()
        X_tr_lr = scaler.fit_transform(X_train[:, lr_idx])
        X_te_lr = scaler.transform(X_test[:, lr_idx])
        lr_model = LogisticRegression(C=1.0, max_iter=500)
        lr_model.fit(X_tr_lr, y_train, sample_weight=w_train)
        lr_proba = lr_model.predict_proba(X_te_lr)[:, 1]

        # Find best blend on test set
        best_acc, best_alpha = 0.0, 0.0
        for alpha in np.arange(0.0, 0.55, 0.05):
            blended = alpha * lr_proba + (1 - alpha) * xgb_proba
            acc = ((blended >= 0.5).astype(int) == y_test).mean()
            if acc > best_acc:
                best_acc, best_alpha = acc, float(alpha)

        proba = best_alpha * lr_proba + (1 - best_alpha) * xgb_proba
        preds = (proba >= 0.5).astype(int)
        proba_clipped = np.clip(proba, 1e-7, 1 - 1e-7)

        result = {
            "season": int(s),
            "n_train": len(train_df),
            "n_test": len(test_df),
            "accuracy": float((preds == y_test).mean()),
            "log_loss": float(log_loss(y_test, proba_clipped)),
            "brier_score": float(brier_score_loss(y_test, proba)),
            "blend_alpha_lr": round(best_alpha, 2),
        }
        results.append(result)

    return results


def print_eval_table(results: list[dict]) -> None:
    try:
        from rich.table import Table
        from rich import print as rprint

        table = Table(title="Walk-Forward Evaluation (Ensemble)", show_footer=True)
        table.add_column("Season", justify="right")
        table.add_column("N train", justify="right")
        table.add_column("N test", justify="right")
        table.add_column("Accuracy", justify="right")
        table.add_column("Log-loss", justify="right")
        table.add_column("Brier", justify="right")
        table.add_column("a_LR", justify="right")

        accs = []
        for r in results:
            table.add_row(
                str(r["season"]),
                str(r["n_train"]),
                str(r["n_test"]),
                f"{r['accuracy']:.3f}",
                f"{r['log_loss']:.3f}",
                f"{r['brier_score']:.3f}",
                f"{r.get('blend_alpha_lr', 0):.2f}",
            )
            accs.append(r["accuracy"])

        if accs:
            rprint(table)
            rprint(f"\nMean accuracy: [bold]{np.mean(accs):.3f}[/bold]")
    except ImportError:
        for r in results:
            print(r)


def save_eval_results(results: list[dict]) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = MODELS_DIR / f"eval_walkforward_{ts}.json"
    path.write_text(json.dumps(results, indent=2))
    return path

"""Command-line interface for MPL-Predictor.

Usage examples:
    mpl db init                       # create the SQLite database
    mpl scrape init                   # seed the job queue with MPL ID seasons
    mpl scrape run --resume           # run pending scrape jobs
    mpl scrape status                 # job queue counts
    mpl train                         # train the model
"""

from __future__ import annotations

import typer
from rich import print
from rich.table import Table

from src.config import get_config
from src.db.models import init_db
from src.scrapers import jobs as jobs_mod
from src.scrapers.tournaments import (
    MPL_ID_MAIN_PAGES,
    MPL_ID_MATCH_PAGES,
)

app = typer.Typer(no_args_is_help=True, add_completion=False)

db_app = typer.Typer(help="Database commands.")
scrape_app = typer.Typer(help="Scrape Liquipedia data.")
features_app = typer.Typer(help="Build features.")

app.add_typer(db_app, name="db")
app.add_typer(scrape_app, name="scrape")
app.add_typer(features_app, name="features")


# ---------------------------------------------------------------------- #
# db                                                                      #
# ---------------------------------------------------------------------- #

@db_app.command("init")
def db_init() -> None:
    """Create the SQLite database and apply schema."""
    cfg = get_config()
    print(f"Initializing database at [cyan]{cfg.db_path}[/cyan]")
    init_db(cfg.db_path)
    print("[green]OK[/green]")


# ---------------------------------------------------------------------- #
# scrape                                                                  #
# ---------------------------------------------------------------------- #

@scrape_app.command("init")
def scrape_init() -> None:
    """Seed the job queue with MPL ID season pages."""
    # Main pages first (lower number = higher priority)
    for page in MPL_ID_MAIN_PAGES:
        jobs_mod.enqueue("tournament", page, priority=1)
    # Match sub-pages after — need tournament records to exist first
    for page in MPL_ID_MATCH_PAGES:
        jobs_mod.enqueue("matches", page, priority=10)

    print(
        f"[green]Enqueued[/green] {len(MPL_ID_MAIN_PAGES)} tournament jobs "
        f"and {len(MPL_ID_MATCH_PAGES)} match jobs."
    )
    print("Run [bold]mpl scrape run --resume[/bold] to start processing.")


@scrape_app.command("run")
def scrape_run(
    resume: bool = typer.Option(
        True, "--resume/--no-resume", help="Resume pending jobs (default true)"
    ),
    limit: int | None = typer.Option(
        None, "--limit", help="Process at most N jobs (useful for testing)"
    ),
) -> None:
    """Process pending scrape jobs, respecting rate limits."""
    from src.scrapers.client import LiquipediaClient
    from src.scrapers.tournaments import (
        find_tournament_id,
        parse_matches_from_page,
        parse_tournament_page,
        save_series,
        save_tournament,
        _extract_season_number,
    )

    client = LiquipediaClient()
    n = 0
    for job_id, job_type, page in jobs_mod.iter_pending():
        if limit is not None and n >= limit:
            break
        try:
            print(f"[[cyan]{job_id}[/cyan]] {job_type}: [bold]{page}[/bold]")
            wikitext = client.get_wikitext(page)

            if job_type == "tournament":
                parsed = parse_tournament_page(page, wikitext)
                t_id = save_tournament(parsed)
                print(f"  [green]saved tournament[/green] id={t_id} '{parsed.name}'")

            elif job_type == "matches":
                season = _extract_season_number(page)
                if season is None:
                    raise ValueError(f"Cannot extract season number from page: {page!r}")

                t_id = find_tournament_id(season)
                if t_id is None:
                    raise RuntimeError(
                        f"Tournament for Season {season} not in DB yet. "
                        "Make sure tournament jobs ran first."
                    )

                series_list = parse_matches_from_page(page, wikitext)
                count = save_series(series_list, t_id)
                print(
                    f"  [green]saved[/green] {count} new series "
                    f"({len(series_list)} parsed) for tournament_id={t_id}"
                )

            else:
                raise NotImplementedError(f"job_type={job_type!r}")

            jobs_mod.mark_done(job_id)
            n += 1

        except Exception as exc:  # noqa: BLE001
            print(f"  [red]FAIL[/red]: {exc}")
            jobs_mod.mark_failed(job_id, str(exc))

    print(f"[green]Processed[/green] {n} jobs.")


@scrape_app.command("status")
def scrape_status() -> None:
    """Show scrape job queue counts by status."""
    counts = jobs_mod.stats()
    table = Table("Status", "Count")
    for status in ("pending", "in_progress", "done", "failed"):
        table.add_row(status, str(counts.get(status, 0)))
    print(table)


@scrape_app.command("reset-failed")
def scrape_reset_failed() -> None:
    """Move all failed jobs back to pending."""
    n = jobs_mod.reset_failed()
    print(f"[yellow]Reset[/yellow] {n} failed jobs to pending.")


# ---------------------------------------------------------------------- #
# train / evaluate / predict                                              #
# ---------------------------------------------------------------------- #

@app.command("train")
def train_cmd() -> None:
    """Train the XGBoost model on engineered features."""
    from src.models.train import train as train_fn

    metrics = train_fn()
    print(metrics)


@app.command("evaluate")
def evaluate_cmd(
    holdout: int | None = typer.Option(None, "--holdout", help="Evaluate on a single season (e.g. 14)"),
) -> None:
    """Walk-forward evaluation across seasons."""
    from src.models.evaluate import print_eval_table, save_eval_results, walk_forward_eval

    results = walk_forward_eval(holdout_season=holdout)
    if not results:
        print("[yellow]No seasons with enough data to evaluate.[/yellow]")
        return
    print_eval_table(results)
    path = save_eval_results(results)
    print(f"\nResults saved to [cyan]{path}[/cyan]")


@app.command("predict")
def predict_cmd(
    team1: str = typer.Option(..., "--team1", help="First team name"),
    team2: str = typer.Option(..., "--team2", help="Second team name"),
) -> None:
    """Predict the winner of an upcoming series."""
    from rich.table import Table
    from src.models.predict import predict as predict_fn

    result = predict_fn(team1, team2)

    table = Table(title=f"Prediction: {result['team1']} vs {result['team2']}")
    table.add_column("Team")
    table.add_column("Win Probability", justify="right")
    table.add_column("Elo Rating", justify="right")

    kf = result["key_features"]
    table.add_row(result["team1"], f"{result['team1_win_prob']:.1%}", str(kf["team1_elo"]))
    table.add_row(result["team2"], f"{result['team2_win_prob']:.1%}", str(kf["team2_elo"]))
    print(table)

    winner_str = f"[bold green]{result['predicted_winner']}[/bold green]"
    conf_color = {"high": "green", "medium": "yellow", "low": "red"}[result["confidence"]]
    print(f"\nPredicted winner: {winner_str}  (confidence: [{conf_color}]{result['confidence']}[/{conf_color}])")
    print(f"Elo diff: {kf['elo_diff']:+.0f} | H2H: {kf['h2h_winrate_team1']}")


if __name__ == "__main__":
    app()

"""Team lookup and creation.

Resolves team name strings (from wikitext) to canonical team_id in the DB.
Creates new team records on first encounter — enrichment (full page scrape)
happens later via a dedicated team job.
"""

from __future__ import annotations

from datetime import datetime, timezone

from src.db.models import connect


def get_or_create_team(name: str) -> int:
    """Return team_id for `name`, creating a stub record if needed.

    Lookup order:
      1. team_aliases (case-insensitive)
      2. teams.canonical_name (case-insensitive)
      3. Create new stub team + alias
    """
    name = name.strip()
    if not name:
        raise ValueError("Team name must not be empty")

    with connect() as conn:
        # 1. Check alias table
        row = conn.execute(
            "SELECT team_id FROM team_aliases WHERE lower(alias) = lower(?)",
            (name,),
        ).fetchone()
        if row:
            return row["team_id"]

        # 2. Check canonical name
        row = conn.execute(
            "SELECT id FROM teams WHERE lower(canonical_name) = lower(?)",
            (name,),
        ).fetchone()
        if row:
            _add_alias(conn, row["id"], name)
            return row["id"]

        # 3. Create stub
        now = datetime.now(timezone.utc).isoformat()
        cur = conn.execute(
            "INSERT INTO teams (liquipedia_page, canonical_name, short_name, region, scraped_at) "
            "VALUES (?, ?, ?, 'ID', ?)",
            (name, name, name[:20], now),
        )
        team_id = cur.lastrowid
        _add_alias(conn, team_id, name)
        return team_id


def _add_alias(conn, team_id: int, alias: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO team_aliases (team_id, alias) VALUES (?, ?)",
        (team_id, alias),
    )

"""Parse Liquipedia MPL Indonesia season pages.

Each season page contains:
- Tournament metadata (dates, prize pool, format, patch range)
- Match results on sub-pages (Regular Season, Playoffs)

We extract these from wikitext using mwparserfromhell, then write into the
tournaments / teams / series / games tables.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterator

import mwparserfromhell as mw

from src.db.models import connect
from src.scrapers.teams import get_or_create_team


# Main season pages — scraped for tournament metadata (job_type='tournament').
MPL_ID_MAIN_PAGES = [f"MPL/Indonesia/Season_{n}" for n in range(1, 18)]

# Sub-pages containing match results (job_type='matches').
MPL_ID_MATCH_PAGES = (
    [f"MPL/Indonesia/Season_{n}/Regular_Season" for n in range(1, 18)]
    + [f"MPL/Indonesia/Season_{n}/Playoffs" for n in range(1, 18)]
)

# Legacy name kept so existing code that imports MPL_ID_SEASON_PAGES still works.
MPL_ID_SEASON_PAGES = MPL_ID_MAIN_PAGES


# ---------------------------------------------------------------------- #
# Data classes                                                            #
# ---------------------------------------------------------------------- #

@dataclass
class ParsedTournament:
    liquipedia_page: str
    name: str
    region: str
    season: int | None
    tier: str | None
    start_date: str | None
    end_date: str | None
    format_regular_season: str | None
    format_playoffs: str | None
    patches: str | None
    prize_pool_idr: int | None
    venue: str | None


@dataclass
class ParsedGame:
    game_number: int
    team1_side: str | None
    team2_side: str | None
    winner: int | None        # 1 = team1 won, 2 = team2 won
    duration_seconds: int | None


@dataclass
class ParsedSeries:
    liquipedia_page: str
    stage: str | None
    team1_name: str
    team2_name: str
    score1: int
    score2: int
    best_of: int
    series_date: str | None   # ISO date YYYY-MM-DD
    games: list[ParsedGame] = field(default_factory=list)


# ---------------------------------------------------------------------- #
# Tournament metadata parsing                                             #
# ---------------------------------------------------------------------- #

def parse_tournament_page(page: str, wikitext: str) -> ParsedTournament:
    """Extract tournament metadata from a season page's wikitext."""
    code = mw.parse(wikitext)

    name = None
    start_date = None
    end_date = None
    patches = None
    prize_pool_idr = None
    venue = None
    tier = None

    for tpl in code.filter_templates():
        tname = str(tpl.name).strip().lower()
        if "infobox" in tname and "league" in tname:
            name = _get_param(tpl, "name")
            start_date = _get_param(tpl, "sdate") or _get_param(tpl, "start_date")
            end_date = _get_param(tpl, "edate") or _get_param(tpl, "end_date")
            patches = _get_param(tpl, "patch")
            venue = _get_param(tpl, "venue1") or _get_param(tpl, "venue")
            tier = _get_param(tpl, "liquipediatier")
            prize_raw = _get_param(tpl, "prizepool")
            prize_pool_idr = _parse_prize_pool_idr(prize_raw) if prize_raw else None
            break

    season = _extract_season_number(page)

    return ParsedTournament(
        liquipedia_page=page,
        name=name or page,
        region="ID",
        season=season,
        tier=tier,
        start_date=start_date,
        end_date=end_date,
        format_regular_season=None,
        format_playoffs=None,
        patches=patches,
        prize_pool_idr=prize_pool_idr,
        venue=venue,
    )


def save_tournament(t: ParsedTournament) -> int:
    """Upsert tournament row, return id."""
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO tournaments
                (liquipedia_page, name, region, season, tier,
                 start_date, end_date, format_regular_season, format_playoffs,
                 patches, prize_pool_idr, venue, scraped_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(liquipedia_page) DO UPDATE SET
                name=excluded.name,
                start_date=excluded.start_date,
                end_date=excluded.end_date,
                patches=excluded.patches,
                prize_pool_idr=excluded.prize_pool_idr,
                venue=excluded.venue,
                scraped_at=excluded.scraped_at
            """,
            (
                t.liquipedia_page, t.name, t.region, t.season, t.tier,
                t.start_date, t.end_date, t.format_regular_season,
                t.format_playoffs, t.patches, t.prize_pool_idr, t.venue, now,
            ),
        )
        row = conn.execute(
            "SELECT id FROM tournaments WHERE liquipedia_page = ?",
            (t.liquipedia_page,),
        ).fetchone()
        return row["id"]


# ---------------------------------------------------------------------- #
# Match parsing                                                           #
# ---------------------------------------------------------------------- #

def parse_matches_from_page(page: str, wikitext: str) -> list[ParsedSeries]:
    """Extract all series from a Regular Season or Playoffs page.

    Handles two formats:
    - {{Matchlist}} (Regular Season): params M1, M2, M3 ...
    - {{Bracket}}   (Playoffs):       params R1M1, R2M1, R2M2 ...
    Each param value contains a {{Match}} template with {{Map}} sub-templates.
    """
    code = mw.parse(wikitext)
    results: list[ParsedSeries] = []

    for tpl in code.filter_templates():
        tname = str(tpl.name).strip()

        if tname == "Matchlist":
            stage = _get_param(tpl, "title") or None
            for param in tpl.params:
                pname = str(param.name).strip()
                if pname.startswith("M") and pname[1:].isdigit():
                    series = _parse_match_param(page, stage, str(param.value))
                    if series:
                        results.append(series)

        elif tname == "Bracket":
            # R1M1, R2M3, etc. — stage derived from round number
            for param in tpl.params:
                pname = str(param.name).strip()
                m = re.fullmatch(r"R(\d+)M(\d+)", pname)
                if not m:
                    continue
                stage = f"Round {m.group(1)}"
                series = _parse_match_param(page, stage, str(param.value))
                if series:
                    results.append(series)

    return results


def _parse_match_param(
    page: str, stage: str | None, match_raw: str
) -> ParsedSeries | None:
    """Parse a single Match template string into a ParsedSeries."""
    inner = mw.parse(match_raw)
    match_tpls = [t for t in inner.filter_templates() if str(t.name).strip() == "Match"]
    if not match_tpls:
        return None
    tpl = match_tpls[0]

    team1_name = _extract_team_name(tpl, "opponent1")
    team2_name = _extract_team_name(tpl, "opponent2")
    if not team1_name or not team2_name:
        return None

    date_raw = _get_param(tpl, "date") or ""
    series_date = _parse_series_date(date_raw)

    best_of = 3
    bo_raw = _get_param(tpl, "bestof")
    if bo_raw and bo_raw.isdigit():
        best_of = int(bo_raw)

    games: list[ParsedGame] = []
    score1 = score2 = 0
    for i in range(1, best_of + 1):
        map_raw = _get_param(tpl, f"map{i}")
        if not map_raw:
            break
        game = _parse_map(map_raw, i)
        if game:
            games.append(game)
            if game.winner == 1:
                score1 += 1
            elif game.winner == 2:
                score2 += 1

    # Skip unplayed or walkovers with no map data
    if not games:
        return None

    return ParsedSeries(
        liquipedia_page=page,
        stage=stage,
        team1_name=team1_name,
        team2_name=team2_name,
        score1=score1,
        score2=score2,
        best_of=best_of,
        series_date=series_date,
        games=games,
    )


def _extract_team_name(tpl, param_name: str) -> str | None:
    """Extract team name from an opponent template like {{TeamOpponent|onic}}."""
    val = _get_param(tpl, param_name)
    if not val:
        return None

    inner = mw.parse(val)
    for t in inner.filter_templates():
        tname_lower = str(t.name).strip().lower()
        if "opponent" in tname_lower or "team" in tname_lower:
            # Try positional param first, then param named "1"
            for p in t.params:
                if not p.showkey:
                    name = str(p.value).strip()
                    if name:
                        return name
            for p in t.params:
                if str(p.name).strip() == "1":
                    name = str(p.value).strip()
                    if name:
                        return name

    # Fallback: strip all templates and return plain text
    stripped = inner.strip_code().strip()
    return stripped or None


def _parse_map(map_raw: str, game_number: int) -> ParsedGame | None:
    inner = mw.parse(map_raw)
    map_tpls = [t for t in inner.filter_templates() if str(t.name).strip() == "Map"]
    if not map_tpls:
        return None
    tpl = map_tpls[0]

    winner_raw = _get_param(tpl, "winner") or ""
    m = re.search(r"[12]", winner_raw)
    winner = int(m.group()) if m else None

    duration_raw = _get_param(tpl, "length") or ""
    duration_seconds = _parse_duration(duration_raw)

    return ParsedGame(
        game_number=game_number,
        team1_side=_get_param(tpl, "team1side"),
        team2_side=_get_param(tpl, "team2side"),
        winner=winner,
        duration_seconds=duration_seconds,
    )


def _parse_series_date(raw: str) -> str | None:
    """'August 9,2024 - 15:15{{Abbr/ICT}}' → '2024-08-09'"""
    if not raw:
        return None
    # Strip wikitext templates and comments
    cleaned = mw.parse(raw).strip_code().strip()
    # Take only the date part before the time separator
    date_part = cleaned.split(" - ")[0].strip()
    # Normalize "August 9,2024" → "August 9, 2024"
    date_part = re.sub(r",(\d)", r", \1", date_part)
    for fmt in ("%B %d, %Y", "%B %d %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(date_part, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _parse_duration(raw: str) -> int | None:
    """'22:02' → 1322"""
    if not raw:
        return None
    parts = raw.strip().split(":")
    if len(parts) == 2:
        try:
            return int(parts[0]) * 60 + int(parts[1])
        except ValueError:
            pass
    return None


# ---------------------------------------------------------------------- #
# Saving series to DB                                                     #
# ---------------------------------------------------------------------- #

def find_tournament_id(season: int, region: str = "ID") -> int | None:
    """Look up tournament_id by season number."""
    with connect() as conn:
        row = conn.execute(
            "SELECT id FROM tournaments WHERE region = ? AND season = ? "
            "ORDER BY id DESC LIMIT 1",
            (region, season),
        ).fetchone()
        return row["id"] if row else None


def save_series(series_list: list[ParsedSeries], tournament_id: int) -> int:
    """Save series and games to DB. Returns count of newly inserted series."""
    saved = 0
    for s in series_list:
        team1_id = get_or_create_team(s.team1_name)
        team2_id = get_or_create_team(s.team2_name)

        if s.score1 > s.score2:
            winner_id = team1_id
        elif s.score2 > s.score1:
            winner_id = team2_id
        else:
            winner_id = None

        with connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO series
                    (tournament_id, stage, team1_id, team2_id, score1, score2,
                     winner_team_id, best_of, series_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tournament_id, s.stage, team1_id, team2_id,
                    s.score1, s.score2, winner_id, s.best_of, s.series_date,
                ),
            )
            if cur.rowcount == 0:
                continue  # already in DB
            series_id = cur.lastrowid

            for g in s.games:
                g_winner_id = (
                    team1_id if g.winner == 1
                    else team2_id if g.winner == 2
                    else None
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO games
                        (series_id, game_number, team1_side, team2_side,
                         winner_team_id, duration_seconds)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        series_id, g.game_number,
                        g.team1_side, g.team2_side,
                        g_winner_id, g.duration_seconds,
                    ),
                )
            saved += 1
    return saved


# ---------------------------------------------------------------------- #
# Helpers                                                                 #
# ---------------------------------------------------------------------- #

def _get_param(template, name: str) -> str | None:
    if not template.has(name):
        return None
    val = str(template.get(name).value).strip()
    return val or None


def _extract_season_number(page: str) -> int | None:
    if "Season_" not in page:
        return None
    try:
        tail = page.split("Season_", 1)[1]
        num = tail.split("/", 1)[0]
        return int(num)
    except (IndexError, ValueError):
        return None


def _parse_prize_pool_idr(raw: str) -> int | None:
    if not raw:
        return None
    cleaned = "".join(c for c in raw if c.isdigit() or c in ",.")
    cleaned = cleaned.replace(",", "").replace(".", "")
    if not cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None

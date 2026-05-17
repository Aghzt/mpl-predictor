-- MPL-Predictor database schema (SQLite)
--
-- Conventions:
--   - All timestamps ISO 8601 strings (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)
--   - All scraped_at fields record when WE pulled the data (for cache invalidation)
--   - Use canonical team_id / player_id everywhere; resolve aliases via team_aliases

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

------------------------------------------------------------
-- Tournaments: each MPL ID season, MSC, M-series, etc.
------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tournaments (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    liquipedia_page         TEXT    UNIQUE NOT NULL,    -- e.g. "MPL/Indonesia/Season_14"
    name                    TEXT    NOT NULL,
    region                  TEXT    NOT NULL,           -- 'ID', 'PH', 'MY', 'INT'
    season                  INTEGER,                    -- nullable for non-MPL tournaments
    tier                    TEXT,                       -- 'A-Tier', 'S-Tier'
    start_date              TEXT,
    end_date                TEXT,
    format_regular_season   TEXT,                       -- 'Bo3', 'Bo5'
    format_playoffs         TEXT,                       -- 'Bo5', 'Bo7'
    patches                 TEXT,                       -- e.g. "1.9.42E – 1.9.64C"
    prize_pool_idr          INTEGER,
    venue                   TEXT,
    scraped_at              TEXT
);

CREATE INDEX IF NOT EXISTS idx_tournaments_region_season
    ON tournaments(region, season);

------------------------------------------------------------
-- Teams (canonical identity)
------------------------------------------------------------
CREATE TABLE IF NOT EXISTS teams (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    liquipedia_page     TEXT    UNIQUE NOT NULL,
    canonical_name      TEXT    NOT NULL,
    short_name          TEXT,
    region              TEXT,
    scraped_at          TEXT
);

-- Aliases handle renames: "Liquid AURA" -> "Team Liquid ID" etc.
CREATE TABLE IF NOT EXISTS team_aliases (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id         INTEGER NOT NULL,
    alias           TEXT    NOT NULL,
    valid_from      TEXT,
    valid_until     TEXT,
    FOREIGN KEY (team_id) REFERENCES teams(id) ON DELETE CASCADE,
    UNIQUE(alias, valid_from)
);

CREATE INDEX IF NOT EXISTS idx_team_aliases_alias ON team_aliases(alias);

------------------------------------------------------------
-- Players
------------------------------------------------------------
CREATE TABLE IF NOT EXISTS players (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    liquipedia_page     TEXT    UNIQUE NOT NULL,
    canonical_id        TEXT    NOT NULL,               -- in-game ID
    real_name           TEXT,
    nationality         TEXT,
    scraped_at          TEXT
);

-- Roster timeline: which player was on which team, in which role, when
CREATE TABLE IF NOT EXISTS rosters (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id       INTEGER NOT NULL,
    team_id         INTEGER NOT NULL,
    role            TEXT,                               -- 'Gold', 'EXP', 'Jungler', 'Mid', 'Roamer', 'Coach'
    join_date       TEXT,
    leave_date      TEXT,                               -- NULL = active
    FOREIGN KEY (player_id) REFERENCES players(id),
    FOREIGN KEY (team_id) REFERENCES teams(id)
);

CREATE INDEX IF NOT EXISTS idx_rosters_team_date ON rosters(team_id, join_date);
CREATE INDEX IF NOT EXISTS idx_rosters_player ON rosters(player_id);

------------------------------------------------------------
-- Series (Bo3 / Bo5 / Bo7 between two teams)
------------------------------------------------------------
CREATE TABLE IF NOT EXISTS series (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    tournament_id       INTEGER NOT NULL,
    stage               TEXT,                           -- 'Regular Season Week 1', 'Upper Bracket', 'Grand Final'
    team1_id            INTEGER NOT NULL,
    team2_id            INTEGER NOT NULL,
    score1              INTEGER,
    score2              INTEGER,
    winner_team_id      INTEGER,
    best_of             INTEGER NOT NULL,               -- 3, 5, 7
    series_date         TEXT NOT NULL,                  -- ISO date
    FOREIGN KEY (tournament_id) REFERENCES tournaments(id),
    FOREIGN KEY (team1_id) REFERENCES teams(id),
    FOREIGN KEY (team2_id) REFERENCES teams(id),
    FOREIGN KEY (winner_team_id) REFERENCES teams(id),
    UNIQUE(tournament_id, team1_id, team2_id, series_date)
);

CREATE INDEX IF NOT EXISTS idx_series_date ON series(series_date);
CREATE INDEX IF NOT EXISTS idx_series_tournament ON series(tournament_id);
CREATE INDEX IF NOT EXISTS idx_series_teams ON series(team1_id, team2_id);

------------------------------------------------------------
-- Games (individual game within a series)
------------------------------------------------------------
CREATE TABLE IF NOT EXISTS games (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id           INTEGER NOT NULL,
    game_number         INTEGER NOT NULL,
    team1_side          TEXT,                           -- 'blue', 'red' (team1's side in this game)
    team2_side          TEXT,
    winner_team_id      INTEGER,
    duration_seconds    INTEGER,
    patch               TEXT,
    FOREIGN KEY (series_id) REFERENCES series(id) ON DELETE CASCADE,
    FOREIGN KEY (winner_team_id) REFERENCES teams(id),
    UNIQUE(series_id, game_number)
);

------------------------------------------------------------
-- Drafts (pick/ban) — future use, scaffolded now
------------------------------------------------------------
CREATE TABLE IF NOT EXISTS drafts (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id             INTEGER NOT NULL,
    team_id             INTEGER NOT NULL,
    action_type         TEXT    NOT NULL,               -- 'pick', 'ban'
    sequence_order      INTEGER NOT NULL,               -- 1..N within game
    hero                TEXT,
    player_id           INTEGER,                        -- NULL for bans, set for picks
    FOREIGN KEY (game_id) REFERENCES games(id) ON DELETE CASCADE,
    FOREIGN KEY (team_id) REFERENCES teams(id),
    FOREIGN KEY (player_id) REFERENCES players(id)
);

------------------------------------------------------------
-- Operational: job queue for resumable scrapes
------------------------------------------------------------
CREATE TABLE IF NOT EXISTS scrape_jobs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    job_type        TEXT    NOT NULL,                   -- 'tournament', 'team', 'player'
    target_page     TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'pending', -- 'pending', 'in_progress', 'done', 'failed'
    priority        INTEGER DEFAULT 5,                  -- 1 = highest
    created_at      TEXT    NOT NULL,
    started_at      TEXT,
    completed_at    TEXT,
    error_message   TEXT,
    UNIQUE(job_type, target_page)
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_priority
    ON scrape_jobs(status, priority);

------------------------------------------------------------
-- Operational: API response cache (key by URL)
------------------------------------------------------------
CREATE TABLE IF NOT EXISTS api_cache (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    request_url     TEXT    UNIQUE NOT NULL,
    response_json   TEXT    NOT NULL,
    fetched_at      TEXT    NOT NULL,
    expires_at      TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cache_expires ON api_cache(expires_at);

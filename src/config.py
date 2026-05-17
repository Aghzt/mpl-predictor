"""Project configuration loaded from environment.

All knobs live here so the rest of the code never reads env vars directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root = parent of `src/`
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env (silently no-op if absent — useful for CI/tests)
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Config:
    """Immutable runtime config."""

    user_agent: str
    db_path: Path
    cache_days: int
    liquipedia_base: str
    lpdb_api_key: str | None

    def validate(self) -> None:
        """Sanity-check the config. Called at startup of any entry point."""
        if "CHANGE_ME" in self.user_agent or "example.com" in self.user_agent:
            raise RuntimeError(
                "User-Agent is still the template default. "
                "Edit .env and set a real contact email before running scrapers. "
                "Liquipedia bans bots without identifying User-Agents."
            )

        if "/" not in self.user_agent or "(" not in self.user_agent:
            raise RuntimeError(
                "User-Agent must follow the format "
                "'ProjectName/version (description; contact_email)'. "
                "See https://liquipedia.net/api-terms-of-use"
            )


def load_config() -> Config:
    """Build a Config from environment variables."""
    user_agent = os.getenv(
        "USER_AGENT",
        "MPL-Predictor/0.1 (educational research; CHANGE_ME@example.com)",
    )
    db_path = Path(os.getenv("DB_PATH", "data/mpl.db"))
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path

    cache_days = int(os.getenv("CACHE_DAYS", "7"))
    liquipedia_base = os.getenv(
        "LIQUIPEDIA_BASE", "https://liquipedia.net/mobilelegends/api.php"
    )
    lpdb_api_key = os.getenv("LPDB_API_KEY") or None

    return Config(
        user_agent=user_agent,
        db_path=db_path,
        cache_days=cache_days,
        liquipedia_base=liquipedia_base,
        lpdb_api_key=lpdb_api_key,
    )


# Convenience: a module-level config object for code that doesn't want to
# pass a Config around. Validation happens lazily on first access.
_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = load_config()
    return _config

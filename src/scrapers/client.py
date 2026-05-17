"""Liquipedia MediaWiki API client.

Respects Liquipedia's API Terms of Use:
- Rate-limits action=query to 1 req / 2 sec
- Rate-limits action=parse to 1 req / 30 sec
- Sends identifying User-Agent on every request
- Caches responses in api_cache table (default 7 days TTL)
- Retries with exponential backoff on transient errors
- NEVER scrapes HTML — only uses api.php

Reference: https://liquipedia.net/api-terms-of-use
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import requests

from src.config import Config, get_config
from src.db.models import connect


class RateLimitExceeded(Exception):
    """Raised after retries are exhausted on a 429."""


class LiquipediaClient:
    """Thin, polite wrapper over Liquipedia's MediaWiki API."""

    # Per ToS: https://liquipedia.net/api-terms-of-use
    QUERY_INTERVAL_SEC = 2.0
    PARSE_INTERVAL_SEC = 30.0

    HEAVY_ACTIONS = frozenset({"parse"})

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or get_config()
        self.config.validate()

        self._session = requests.Session()
        self._session.headers.update({"User-Agent": self.config.user_agent})

        # Monotonic timestamps of last request, per "lane" (query vs parse).
        self._last_query_ts: float = 0.0
        self._last_parse_ts: float = 0.0

    # ------------------------------------------------------------------ #
    # Public methods                                                     #
    # ------------------------------------------------------------------ #

    def get_wikitext(self, page: str, use_cache: bool = True) -> str:
        """Fetch raw wikitext for `page` via action=parse.

        Slow path: limited to 1 req / 30 sec by Liquipedia ToS.
        """
        data = self._request(
            {"action": "parse", "page": page, "prop": "wikitext"},
            use_cache=use_cache,
        )
        try:
            return data["parse"]["wikitext"]["*"]
        except KeyError as e:
            raise ValueError(
                f"Unexpected response shape for page={page!r}: {data}"
            ) from e

    def list_pages_by_prefix(
        self, prefix: str, limit_per_request: int = 500
    ) -> list[str]:
        """Return all page titles starting with `prefix` (handles pagination)."""
        titles: list[str] = []
        apcontinue: str | None = None
        while True:
            params: dict[str, Any] = {
                "action": "query",
                "list": "allpages",
                "apprefix": prefix,
                "aplimit": str(limit_per_request),
            }
            if apcontinue:
                params["apcontinue"] = apcontinue
            data = self._request(params)
            page_block = data.get("query", {}).get("allpages", [])
            titles.extend(p["title"] for p in page_block)
            cont = data.get("continue", {}).get("apcontinue")
            if not cont:
                break
            apcontinue = cont
        return titles

    # ------------------------------------------------------------------ #
    # Internals                                                          #
    # ------------------------------------------------------------------ #

    def _request(
        self,
        params: dict[str, Any],
        use_cache: bool = True,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        params = {**params, "format": "json"}
        url = f"{self.config.liquipedia_base}?{urlencode(params)}"

        if use_cache:
            cached = self._cache_get(url)
            if cached is not None:
                return cached

        action = params.get("action", "query")
        self._respect_rate_limit(action)

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self._session.get(
                    self.config.liquipedia_base, params=params, timeout=30
                )

                # 429 means we've been rate-limited despite our pacing.
                # Back off generously — much longer than the regular interval.
                if resp.status_code == 429:
                    backoff = 60.0 * (2**attempt)
                    print(
                        f"  [rate-limited] HTTP 429, backing off {backoff:.0f}s "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(backoff)
                    continue

                resp.raise_for_status()
                data = resp.json()

                if "error" in data:
                    raise RuntimeError(f"Liquipedia API error: {data['error']}")

                if use_cache:
                    self._cache_set(url, data)
                return data

            except requests.exceptions.RequestException as e:
                last_exc = e
                backoff = 5.0 * (2**attempt)
                print(
                    f"  [transient error] {e}; retry in {backoff:.0f}s "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                time.sleep(backoff)

        raise RateLimitExceeded(
            f"Exhausted {max_retries} retries for {url}. Last error: {last_exc}"
        )

    def _respect_rate_limit(self, action: str) -> None:
        """Block until enough time has passed since our last request of this kind."""
        now = time.monotonic()
        if action in self.HEAVY_ACTIONS:
            elapsed = now - self._last_parse_ts
            need = self.PARSE_INTERVAL_SEC - elapsed
            if need > 0:
                time.sleep(need)
            self._last_parse_ts = time.monotonic()
        else:
            elapsed = now - self._last_query_ts
            need = self.QUERY_INTERVAL_SEC - elapsed
            if need > 0:
                time.sleep(need)
            self._last_query_ts = time.monotonic()

    # ------------------------------------------------------------------ #
    # Cache                                                              #
    # ------------------------------------------------------------------ #

    def _cache_get(self, url: str) -> dict[str, Any] | None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM api_cache "
                "WHERE request_url = ? AND expires_at > ?",
                (url, now_iso),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["response_json"])

    def _cache_set(self, url: str, data: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=self.config.cache_days)
        with connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO api_cache "
                "(request_url, response_json, fetched_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (url, json.dumps(data), now.isoformat(), expires.isoformat()),
            )

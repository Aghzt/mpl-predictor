"""Job queue for resumable scrapes.

A full historical scrape takes hours due to Liquipedia's parse rate limit.
We persist progress to the scrape_jobs table so we can interrupt and resume.

Job lifecycle: pending -> in_progress -> done (or failed)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator

from src.db.models import connect


def enqueue(job_type: str, target_page: str, priority: int = 5) -> None:
    """Add a job (idempotent: duplicates are silently ignored)."""
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO scrape_jobs "
            "(job_type, target_page, status, priority, created_at) "
            "VALUES (?, ?, 'pending', ?, ?)",
            (job_type, target_page, priority, now),
        )


def claim_next() -> tuple[int, str, str] | None:
    """Atomically claim the next pending job, returning (id, job_type, target_page)."""
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        row = conn.execute(
            "SELECT id, job_type, target_page FROM scrape_jobs "
            "WHERE status = 'pending' ORDER BY priority ASC, id ASC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE scrape_jobs SET status = 'in_progress', started_at = ? "
            "WHERE id = ?",
            (now, row["id"]),
        )
        return row["id"], row["job_type"], row["target_page"]


def mark_done(job_id: int) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        conn.execute(
            "UPDATE scrape_jobs SET status = 'done', completed_at = ? WHERE id = ?",
            (now, job_id),
        )


def mark_failed(job_id: int, error: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        conn.execute(
            "UPDATE scrape_jobs "
            "SET status = 'failed', completed_at = ?, error_message = ? "
            "WHERE id = ?",
            (now, error[:1000], job_id),  # truncate giant tracebacks
        )


def iter_pending() -> Iterator[tuple[int, str, str]]:
    """Yield jobs one at a time, claiming each before yielding.

    Designed to be the main loop of `mpl scrape run --resume`.
    """
    while True:
        claimed = claim_next()
        if claimed is None:
            return
        yield claimed


def stats() -> dict[str, int]:
    """Return counts by status — useful for `mpl scrape status`."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS n FROM scrape_jobs GROUP BY status"
        ).fetchall()
        return {row["status"]: row["n"] for row in rows}


def reset_failed() -> int:
    """Move all failed jobs back to pending. Returns count reset."""
    with connect() as conn:
        cur = conn.execute(
            "UPDATE scrape_jobs SET status = 'pending', error_message = NULL "
            "WHERE status = 'failed'"
        )
        return cur.rowcount

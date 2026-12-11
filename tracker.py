# tracker.py: long-term memory. Every job the agent finds, and what happened to it.
import os
import sqlite3
from datetime import datetime

# Absolute path: works no matter which folder the program is started from
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jobhunt.db")

STATUSES = ["found", "approved", "rejected", "applied", "interview", "offer"]


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    return conn


def init_db():
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS applications (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                role       TEXT,
                company    TEXT,
                location   TEXT,
                url        TEXT UNIQUE,          -- UNIQUE: the same job can't be stored twice
                status     TEXT NOT NULL,
                found_at   TEXT,
                updated_at TEXT
            )
        """)


def add_job(role: str, company: str, location: str, url: str):
    now = datetime.now().isoformat(timespec="seconds")
    with _conn() as conn:
        conn.execute(
            """INSERT OR IGNORE INTO applications
               (role, company, location, url, status, found_at, updated_at)
               VALUES (?, ?, ?, ?, 'found', ?, ?)""",
            (role, company, location, url, now, now),
        )


def seen_urls() -> set:
    with _conn() as conn:
        return {row["url"] for row in conn.execute("SELECT url FROM applications")}


def update_status(url: str, status: str):
    now = datetime.now().isoformat(timespec="seconds")
    with _conn() as conn:
        conn.execute("UPDATE applications SET status = ?, updated_at = ? WHERE url = ?",
                     (status, now, url))


def update_status_by_id(job_id: int, status: str) -> bool:
    """Returns True if a row was updated, False if no job has that id."""
    now = datetime.now().isoformat(timespec="seconds")
    with _conn() as conn:
        cur = conn.execute("UPDATE applications SET status = ?, updated_at = ? WHERE id = ?",
                           (status, now, job_id))
        return cur.rowcount > 0


def stats() -> dict:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS n FROM applications GROUP BY status")
        return {r["status"]: r["n"] for r in rows}


def list_applications() -> list:
    with _conn() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM applications ORDER BY id DESC")]


init_db()   # create the table the first time this file is imported


if __name__ == "__main__":
    rows = list_applications()
    if not rows:
        print("No jobs tracked yet.")
    for r in rows:
        print(f"#{r['id']:<3} {r['status']:<9} {r['role']} @ {r['company']} ({r['location']})")
        print(f"      {r['url']}")
    print(f"\n📊 {stats()}")
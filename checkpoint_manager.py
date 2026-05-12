"""
SQLite-backed checkpoint manager.
Every company × year combination is a job tracked through:
  pending → in_progress → completed | failed
On restart, in_progress jobs are reset to pending for retry.
"""

import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager
from typing import Optional, List, Dict

from config import CHECKPOINT_DB

logger = logging.getLogger(__name__)


DDL = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS companies (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    symbol      TEXT,
    cin         TEXT,
    exchange    TEXT,
    sector      TEXT,
    market_cap_rank INTEGER,
    year        INTEGER NOT NULL,
    brsr_url    TEXT,
    annual_url  TEXT,
    source_url  TEXT,
    created_at  TEXT    DEFAULT (datetime('now')),
    UNIQUE(name, year)
);

CREATE TABLE IF NOT EXISTS scraping_jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id   INTEGER NOT NULL,
    year         INTEGER NOT NULL,
    status       TEXT    NOT NULL DEFAULT 'pending',
    started_at   TEXT,
    completed_at TEXT,
    error_msg    TEXT,
    retry_count  INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (company_id) REFERENCES companies(id),
    UNIQUE(company_id, year)
);

CREATE TABLE IF NOT EXISTS esg_results (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id  INTEGER NOT NULL,
    year        INTEGER NOT NULL,
    payload     TEXT    NOT NULL,
    saved_at    TEXT    DEFAULT (datetime('now')),
    FOREIGN KEY (company_id) REFERENCES companies(id),
    UNIQUE(company_id, year)
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON scraping_jobs(status);
CREATE INDEX IF NOT EXISTS idx_companies_year ON companies(year);
"""


@contextmanager
def _conn():
    con = sqlite3.connect(CHECKPOINT_DB, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


class CheckpointManager:
    def __init__(self):
        with _conn() as con:
            con.executescript(DDL)
        self._reset_stale_jobs()
        logger.info(f"Checkpoint DB ready at {CHECKPOINT_DB}")

    # ------------------------------------------------------------------ #
    # RESET                                                                #
    # ------------------------------------------------------------------ #
    def _reset_stale_jobs(self):
        """Jobs left in_progress from a previous crashed run → back to pending."""
        with _conn() as con:
            n = con.execute(
                "UPDATE scraping_jobs SET status='pending', started_at=NULL "
                "WHERE status='in_progress'"
            ).rowcount
        if n:
            logger.warning(f"Reset {n} stale in_progress jobs → pending")

    # ------------------------------------------------------------------ #
    # COMPANIES                                                            #
    # ------------------------------------------------------------------ #
    def upsert_company(self, company: dict, year: int) -> int:
        with _conn() as con:
            con.execute(
                """
                INSERT INTO companies
                    (name, symbol, cin, exchange, sector, market_cap_rank,
                     year, brsr_url, annual_url, source_url)
                VALUES
                    (:name, :symbol, :cin, :exchange, :sector, :rank,
                     :year, :brsr_url, :annual_url, :source_url)
                ON CONFLICT(name, year) DO UPDATE SET
                    symbol = excluded.symbol,
                    cin    = excluded.cin,
                    brsr_url = excluded.brsr_url,
                    annual_url = excluded.annual_url
                """,
                {
                    "name":       company.get("name", ""),
                    "symbol":     company.get("symbol"),
                    "cin":        company.get("cin"),
                    "exchange":   company.get("exchange"),
                    "sector":     company.get("sector"),
                    "rank":       company.get("market_cap_rank"),
                    "year":       year,
                    "brsr_url":   company.get("brsr_report_url"),
                    "annual_url": company.get("annual_report_url"),
                    "source_url": company.get("source_url"),
                },
            )
            row = con.execute(
                "SELECT id FROM companies WHERE name=? AND year=?",
                (company["name"], year),
            ).fetchone()
            return row["id"]

    def get_companies_for_year(self, year: int) -> List[sqlite3.Row]:
        with _conn() as con:
            return con.execute(
                "SELECT * FROM companies WHERE year=? ORDER BY market_cap_rank",
                (year,),
            ).fetchall()

    def all_discovered_years(self) -> List[int]:
        with _conn() as con:
            rows = con.execute(
                "SELECT DISTINCT year FROM companies ORDER BY year"
            ).fetchall()
            return [r["year"] for r in rows]

    # ------------------------------------------------------------------ #
    # SCRAPING JOBS                                                        #
    # ------------------------------------------------------------------ #
    def create_job(self, company_id: int, year: int):
        with _conn() as con:
            con.execute(
                "INSERT OR IGNORE INTO scraping_jobs (company_id, year) VALUES (?,?)",
                (company_id, year),
            )

    def pending_jobs(self) -> List[sqlite3.Row]:
        with _conn() as con:
            return con.execute(
                """
                SELECT j.*, c.name, c.symbol, c.cin, c.exchange,
                       c.brsr_url, c.annual_url
                FROM scraping_jobs j
                JOIN companies c ON c.id = j.company_id
                WHERE j.status IN ('pending', 'failed')
                  AND j.retry_count < 4
                ORDER BY j.year, c.market_cap_rank
                """
            ).fetchall()

    def mark_started(self, job_id: int):
        with _conn() as con:
            con.execute(
                "UPDATE scraping_jobs SET status='in_progress', started_at=? WHERE id=?",
                (datetime.utcnow().isoformat(), job_id),
            )

    def mark_done(self, job_id: int):
        with _conn() as con:
            con.execute(
                "UPDATE scraping_jobs SET status='completed', completed_at=? WHERE id=?",
                (datetime.utcnow().isoformat(), job_id),
            )

    def mark_failed(self, job_id: int, error: str):
        with _conn() as con:
            con.execute(
                """
                UPDATE scraping_jobs
                SET status='failed', error_msg=?, retry_count=retry_count+1
                WHERE id=?
                """,
                (str(error)[:2000], job_id),
            )

    def progress(self) -> Dict:
        with _conn() as con:
            rows = con.execute(
                "SELECT status, COUNT(*) n FROM scraping_jobs GROUP BY status"
            ).fetchall()
            return {r["status"]: r["n"] for r in rows}

    # ------------------------------------------------------------------ #
    # ESG RESULTS                                                          #
    # ------------------------------------------------------------------ #
    def save_esg(self, company_id: int, year: int, payload: dict):
        with _conn() as con:
            con.execute(
                """
                INSERT INTO esg_results (company_id, year, payload)
                VALUES (?,?,?)
                ON CONFLICT(company_id, year) DO UPDATE SET
                    payload=excluded.payload, saved_at=datetime('now')
                """,
                (company_id, year, json.dumps(payload, ensure_ascii=False)),
            )

    def load_esg(self, company_id: int, year: int) -> Optional[dict]:
        with _conn() as con:
            row = con.execute(
                "SELECT payload FROM esg_results WHERE company_id=? AND year=?",
                (company_id, year),
            ).fetchone()
            return json.loads(row["payload"]) if row else None

    def all_esg_for_year(self, year: int) -> List[dict]:
        with _conn() as con:
            rows = con.execute(
                """
                SELECT r.payload, c.name, c.symbol, c.sector, c.market_cap_rank
                FROM esg_results r
                JOIN companies c ON c.id = r.company_id
                WHERE r.year=?
                ORDER BY c.market_cap_rank
                """,
                (year,),
            ).fetchall()
            results = []
            for row in rows:
                payload = json.loads(row["payload"])
                payload["_rank"] = row["market_cap_rank"]
                results.append(payload)
            return results

#!/usr/bin/env python3
"""
BRSR ESG Scraper — Main Orchestrator

Usage:
  python main.py                          # Run all years, both agents
  python main.py --years 2023 2024        # Specific years
  python main.py --agent 1                # Only Agent 1 (discovery)
  python main.py --agent 2                # Only Agent 2 (ESG extraction)
  python main.py --export-only            # Rebuild final JSON from checkpoint DB

nohup usage:
  nohup python main.py >> scraper.log 2>&1 &
  tail -f scraper.log                     # Monitor progress

Signal handling:
  SIGINT / SIGTERM → graceful shutdown after current job completes
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
from datetime import datetime

from config import BRSR_YEARS, LOG_FILE
from checkpoint_manager import CheckpointManager
from vertex_client import GeminiClient
from agent1_company_discovery import CompanyDiscoveryAgent
from agent2_esg_extractor import ESGExtractorAgent
from data_formatter import build_output, save_output, save_year_outputs, generate_summary_report


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging():
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter(fmt, datefmt))
    root.addHandler(ch)

    # File handler — safe for nohup
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt, datefmt))
    root.addHandler(fh)


logger = logging.getLogger("main")


# ─────────────────────────────────────────────────────────────────────────────
# Graceful shutdown
# ─────────────────────────────────────────────────────────────────────────────

_SHUTDOWN = False


def _handle_signal(sig, frame):
    global _SHUTDOWN
    logger.warning(f"Signal {sig} received — will stop after current job completes.")
    _SHUTDOWN = True


signal.signal(signal.SIGINT,  _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="BRSR ESG Scraper")
    p.add_argument(
        "--years", nargs="+", type=int, default=list(BRSR_YEARS.keys()),
        help="Years to process (default: all)"
    )
    p.add_argument(
        "--agent", type=int, choices=[1, 2], default=0,
        help="Run only Agent 1 or Agent 2 (default: both)"
    )
    p.add_argument(
        "--export-only", action="store_true",
        help="Skip scraping; rebuild final JSON from checkpoint DB"
    )
    return p.parse_args()


def main():
    setup_logging()
    args = parse_args()

    logger.info("=" * 70)
    logger.info("  BRSR ESG Scraper started")
    logger.info(f"  Started at : {datetime.utcnow().isoformat()}Z")
    logger.info(f"  Years      : {args.years}")
    logger.info(f"  Agent mode : {'both' if args.agent == 0 else args.agent}")
    logger.info("=" * 70)

    checkpoint = CheckpointManager()

    if args.export_only:
        logger.info("Export-only mode — rebuilding final JSON")
        output = build_output(checkpoint, args.years)
        path = save_output(output)
        save_year_outputs(output)
        print(generate_summary_report(output))
        logger.info(f"Export complete → {path}")
        return

    # Shared Gemini client (initialised once, reused across agents)
    client = GeminiClient()

    # ── Agent 1: Company Discovery ─────────────────────────────────────
    if args.agent in (0, 1):
        logger.info("▶▶▶ Starting Agent 1 — Company Discovery")
        a1 = CompanyDiscoveryAgent(client, checkpoint)
        a1_summary = a1.run(args.years)
        logger.info(f"Agent 1 complete: {a1_summary}")
        prog = checkpoint.progress()
        logger.info(f"Checkpoint state: {prog}")

        if _SHUTDOWN:
            logger.info("Shutdown requested after Agent 1 — exiting.")
            sys.exit(0)

    # ── Agent 2: ESG Extraction ────────────────────────────────────────
    if args.agent in (0, 2):
        logger.info("▶▶▶ Starting Agent 2 — ESG Extraction")
        a2 = ESGExtractorAgent(client, checkpoint)

        # Patch the agent's run to honour _SHUTDOWN per-job
        jobs = checkpoint.pending_jobs()
        if args.years:
            jobs = [j for j in jobs if j["year"] in args.years]

        total  = len(jobs)
        done   = 0
        failed = 0
        logger.info(f"Agent 2: {total} jobs to process")

        for i, job in enumerate(jobs, 1):
            if _SHUTDOWN:
                logger.info(f"Graceful shutdown — stopping at job {i}/{total}")
                break
            logger.info(f"[{i}/{total}] {job['name']} ({job['year']})")
            ok = a2.process_job(job)
            if ok:
                done += 1
            else:
                failed += 1

            # Progress snapshot every 50 jobs
            if i % 50 == 0:
                prog = checkpoint.progress()
                logger.info(f"Progress snapshot: {prog}")

        logger.info(f"Agent 2 done — completed={done} failed={failed} total={total}")

    # ── Final Export ───────────────────────────────────────────────────
    logger.info("▶▶▶ Building final output JSON")
    output = build_output(checkpoint, args.years)
    path = save_output(output)
    save_year_outputs(output)

    summary = generate_summary_report(output)
    print(summary)
    logger.info(f"All done. Output → {path}")
    logger.info(f"Finished at: {datetime.utcnow().isoformat()}Z")


if __name__ == "__main__":
    main()

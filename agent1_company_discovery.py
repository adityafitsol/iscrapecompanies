"""
Agent 1 — BRSR Company Discovery

For each target year, uses Gemini 2.5 Pro with Google Search grounding to:
  1. Find the official SEBI-mandated list of top 1000 companies
  2. Cross-reference with NSE/BSE filings for BRSR submission
  3. Return a deduplicated, ranked list with citations

Writes discovered companies to checkpoint DB (idempotent — reruns are safe).
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from typing import Optional

from config import BRSR_YEARS, BRSR_REGULATORY_CONTEXT, RAW_DIR, FINAL_DIR
from checkpoint_manager import CheckpointManager
from vertex_client import GeminiClient

LIVE_JSON = FINAL_DIR / "companies_all_years.json"

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────

DISCOVERY_BATCH_PROMPT = """
You are researching Indian listed companies that filed BRSR reports.

TASK: Find as many of the TOP 1000 NSE/BSE-listed Indian companies (by market cap) that
filed a BRSR (Business Responsibility and Sustainability Reporting) for fiscal year {fy_label} ({year}).

Context:
- BRSR was mandated by SEBI via Circular SEBI/HO/CFD/CMD-2/P/CIR/2021/562
- {regulatory_context}
- Filing year: {fy_label} (published in annual reports released in {pub_year})

Search these sources:
  • sebi.gov.in — official mandated company lists and circulars
  • nseindia.com/companies-listing/corporate-filings — BRSR filings tab
  • bseindia.com — sustainability / BRSR filings
  • Each company's investor-relations page for annual report / BRSR document links
  • moneycontrol.com / screener.in / trendlyne.com for NIFTY/BSE 500/1000 lists

Return a JSON object exactly in this schema:
{{
  "year": {year},
  "fiscal_year": "{fy_label}",
  "regulatory_requirement": "<one-sentence summary>",
  "total_found": <integer>,
  "companies": [
    {{
      "name": "<full legal company name>",
      "symbol": "<NSE or BSE ticker>",
      "cin": "<Corporate Identity Number if available, else null>",
      "exchange": "NSE" | "BSE" | "NSE/BSE",
      "sector": "<GICS or broad sector>",
      "market_cap_rank": <integer rank among top 1000, or null>,
      "brsr_report_url": "<direct URL to BRSR document, or null>",
      "annual_report_url": "<URL to annual report page, or null>",
      "source_url": "<URL where this filing was confirmed>"
    }}
  ]
}}

Important:
- Include at least 200 companies (aim for 500+).
- Do NOT fabricate URLs. Use null if URL is unknown.
- Rank by market cap (rank 1 = largest).
- Return ONLY valid JSON — no prose, no markdown fences.
"""

SUPPLEMENTAL_SECTOR_PROMPT = """
Search for additional Indian companies in the {sector} sector that filed BRSR for {fy_label}.
These should be from the BSE 500 / NIFTY 500 list.

Return JSON array of company objects:
[
  {{
    "name": "<full legal name>",
    "symbol": "<ticker>",
    "cin": null,
    "exchange": "NSE/BSE",
    "sector": "{sector}",
    "market_cap_rank": null,
    "brsr_report_url": null,
    "annual_report_url": null,
    "source_url": "<confirmation URL>"
  }}
]

Return ONLY valid JSON array.
"""

NIFTY1000_PROMPT = """
List all companies in the NIFTY 1000 index as of {pub_year} (which covers NIFTY 500 + NIFTY Next 50 + etc).
This is the universe that SEBI mandated for BRSR filing in {fy_label}.

For each company include:
  name, symbol (NSE), sector, market_cap_rank (approximate)

Return JSON array. At least 500 companies. Return ONLY valid JSON.
[
  {{"name": "...", "symbol": "...", "sector": "...", "market_cap_rank": <int>}}
]
"""

BRSR_VERIFY_PROMPT = """
For fiscal year {fy_label}, verify which of the following Indian companies actually
submitted a BRSR report. Check NSE/BSE filing portals and company websites.

Companies to verify (batch {batch_num}):
{company_list}

Return JSON array with only those that DID file BRSR, adding brsr_report_url where found:
[
  {{
    "name": "...",
    "symbol": "...",
    "brsr_report_url": "<url or null>",
    "confirmed": true,
    "source_url": "<where verified>"
  }}
]
Return ONLY valid JSON array.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

SECTORS = [
    "Banking & Financial Services", "Information Technology", "Energy & Oil Gas",
    "Pharmaceuticals & Healthcare", "Automotive", "Metals & Mining",
    "Consumer Goods & FMCG", "Telecommunications", "Infrastructure & Construction",
    "Real Estate", "Chemicals", "Cement & Building Materials",
    "Power & Utilities", "Retail", "Media & Entertainment",
]


def _clean_companies(raw: list) -> list:
    seen = set()
    clean = []
    for c in raw:
        if not isinstance(c, dict):
            continue
        name = (c.get("name") or "").strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        clean.append({
            "name":              name,
            "symbol":            c.get("symbol") or c.get("ticker"),
            "cin":               c.get("cin"),
            "exchange":          c.get("exchange", "NSE/BSE"),
            "sector":            c.get("sector"),
            "market_cap_rank":   c.get("market_cap_rank") or c.get("rank"),
            "brsr_report_url":   c.get("brsr_report_url") or c.get("brsr_url"),
            "annual_report_url": c.get("annual_report_url") or c.get("annual_url"),
            "source_url":        c.get("source_url") or c.get("source"),
        })
    # Sort by rank
    clean.sort(key=lambda x: x["market_cap_rank"] or 9999)
    return clean


# ─────────────────────────────────────────────────────────────────────────────
# Agent 1
# ─────────────────────────────────────────────────────────────────────────────

class CompanyDiscoveryAgent:
    def __init__(self, client: GeminiClient, checkpoint: CheckpointManager):
        self.client = client
        self.checkpoint = checkpoint

    def _already_done(self, year: int) -> bool:
        existing = self.checkpoint.get_companies_for_year(year)
        if len(existing) >= 50:
            logger.info(f"Year {year}: {len(existing)} companies already in DB — skipping discovery")
            return True
        return False

    def _save_raw(self, year: int, tag: str, data):
        path = RAW_DIR / f"discovery_{year}_{tag}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _flush_live_json(self):
        """Rewrite the live companies_all_years.json from the DB after each batch."""
        snapshot = {
            "_meta": {
                "updated_at": datetime.utcnow().isoformat() + "Z",
                "years": list(BRSR_YEARS.keys()),
            }
        }
        total = 0
        for y in BRSR_YEARS.keys():
            rows = self.checkpoint.get_companies_for_year(y)
            companies = []
            for r in rows:
                companies.append({
                    "name":               r["name"],
                    "symbol":             r["symbol"],
                    "cin":                r["cin"],
                    "exchange":           r["exchange"],
                    "sector":             r["sector"],
                    "market_cap_rank":    r["market_cap_rank"],
                    "brsr_report_url":    r["brsr_url"],
                    "annual_report_url":  r["annual_url"],
                    "source_url":         r["source_url"],
                })
            snapshot[str(y)] = {
                "fiscal_year":              BRSR_YEARS[y],
                "regulatory_requirement":   BRSR_REGULATORY_CONTEXT[y],
                "total_found":              len(companies),
                "companies":                companies,
            }
            total += len(companies)
        snapshot["_meta"]["total_companies"] = total

        tmp = LIVE_JSON.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2)
        tmp.replace(LIVE_JSON)   # atomic rename

    def _persist_batch(self, year: int, companies: list):
        """Save a batch to DB and immediately flush the live JSON."""
        for co in companies:
            cid = self.checkpoint.upsert_company(co, year)
            self.checkpoint.create_job(cid, year)
        self._flush_live_json()

    def discover_year(self, year: int) -> int:
        if self._already_done(year):
            return len(self.checkpoint.get_companies_for_year(year))

        fy_label = BRSR_YEARS[year]
        reg_ctx = BRSR_REGULATORY_CONTEXT[year]
        pub_year = year         # Annual reports for FY 2022-23 are published in 2023

        logger.info(f"═══ Agent 1: Discovering companies for {fy_label} ═══")

        all_citations: list[dict] = []

        # ── Step 1: Main discovery batch ──────────────────────────────────
        prompt = DISCOVERY_BATCH_PROMPT.format(
            year=year,
            fy_label=fy_label,
            regulatory_context=reg_ctx,
            pub_year=pub_year,
        )
        try:
            parsed, citations = self.client.search_and_extract_json(prompt)
            all_citations.extend(citations)
            companies_raw = parsed.get("companies", []) if isinstance(parsed, dict) else parsed
            companies = _clean_companies(companies_raw if isinstance(companies_raw, list) else [])
            self._persist_batch(year, companies)
            logger.info(f"  Main batch: {len(companies)} companies → JSON updated")
            self._save_raw(year, "main_batch", parsed)
        except Exception as e:
            logger.error(f"  Main batch failed: {e}")

        # ── Step 2: NIFTY 1000 universe ───────────────────────────────────
        try:
            parsed2, cit2 = self.client.search_and_extract_json(
                NIFTY1000_PROMPT.format(pub_year=pub_year, fy_label=fy_label)
            )
            all_citations.extend(cit2)
            universe = _clean_companies(parsed2 if isinstance(parsed2, list) else [])
            self._persist_batch(year, universe)
            logger.info(f"  NIFTY 1000 universe: {len(universe)} companies → JSON updated")
            self._save_raw(year, "nifty1000", parsed2)
        except Exception as e:
            logger.warning(f"  NIFTY 1000 fetch failed: {e}")

        # ── Step 3: Sector sweeps ─────────────────────────────────────────
        for sector in SECTORS:
            try:
                parsed3, cit3 = self.client.search_and_extract_json(
                    SUPPLEMENTAL_SECTOR_PROMPT.format(sector=sector, fy_label=fy_label)
                )
                all_citations.extend(cit3)
                sector_cos = _clean_companies(parsed3 if isinstance(parsed3, list) else [])
                self._persist_batch(year, sector_cos)
                logger.info(f"  Sector '{sector}': +{len(sector_cos)} → JSON updated")
                self._save_raw(year, f"sector_{sector.replace(' ', '_')[:20]}", parsed3)
            except Exception as e:
                logger.warning(f"  Sector '{sector}' failed: {e}")

        # Save citations alongside
        self._save_raw(year, "all_citations", all_citations)

        total = len(self.checkpoint.get_companies_for_year(year))
        logger.info(f"  Total unique companies for {fy_label}: {total}")
        return total

    def run(self, years: Optional[list] = None) -> dict:
        target_years = years or list(BRSR_YEARS.keys())
        summary = {}
        for year in target_years:
            n = self.discover_year(year)
            summary[year] = n
            logger.info(f"Year {year}: {n} companies discovered/loaded")
        return summary

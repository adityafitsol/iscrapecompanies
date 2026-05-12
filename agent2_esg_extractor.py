"""
Agent 2 — ESG Data Extractor

For each company × year job from checkpoint DB:
  1. Find BRSR report URL (if not already known)
  2. Extract all ESG metrics (E + S + G) using Gemini with Google Search grounding
  3. Fetch CDP ratings (Climate / Water / Forest)
  4. Fetch S&P Global ESG score
  5. Fetch MSCI ESG rating
  6. Run ESG scoring engine
  7. Persist full payload to checkpoint DB + raw JSON file

Fully resumable — any job can be retried without side effects.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Optional

from config import BRSR_YEARS, RAW_DIR
from checkpoint_manager import CheckpointManager
from vertex_client import GeminiClient
from esg_scoring import compute_esg_scores

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Prompts
# ─────────────────────────────────────────────────────────────────────────────

FIND_REPORT_PROMPT = """
Find the BRSR (Business Responsibility and Sustainability Reporting) document and Annual Report
for {company_name} (NSE/BSE symbol: {symbol}) for fiscal year {fy_label} (India).

Search:
  • {company_name} site:nseindia.com annual report {fy_label}
  • {company_name} site:bseindia.com sustainability report {fy_label}
  • {company_name} investor relations BRSR {fy_label}
  • {company_name} annual report {year} PDF

Return JSON:
{{
  "brsr_report_url": "<direct PDF URL or webpage, null if not found>",
  "annual_report_url": "<URL, null if not found>",
  "ir_page_url": "<investor relations page URL, null if not found>",
  "confidence": <0.0 to 1.0>
}}
Return ONLY valid JSON.
"""

ENVIRONMENTAL_PROMPT = """
Extract ENVIRONMENTAL data for {company_name} ({symbol}) from their {fy_label} BRSR / Annual Report.
{url_context}

For each metric return: {{"value": <number or true/false or null>, "unit": "<unit>", "confidence": <0-1>, "source_page": <page# or null>, "source_text": "<verbatim snippet or null>"}}

Return this exact JSON structure:
{{
  "scope1_emissions":          {{"value": null, "unit": "tCO2e",   "confidence": 0, "source_page": null, "source_text": null}},
  "scope2_emissions":          {{"value": null, "unit": "tCO2e",   "confidence": 0, "source_page": null, "source_text": null}},
  "scope3_emissions":          {{"value": null, "unit": "tCO2e",   "confidence": 0, "source_page": null, "source_text": null}},
  "renewable_energy_pct":      {{"value": null, "unit": "%",       "confidence": 0, "source_page": null, "source_text": null}},
  "total_energy_consumption":  {{"value": null, "unit": "GJ",      "confidence": 0, "source_page": null, "source_text": null}},
  "water_consumption":         {{"value": null, "unit": "KL",      "confidence": 0, "source_page": null, "source_text": null}},
  "water_recycled_pct":        {{"value": null, "unit": "%",       "confidence": 0, "source_page": null, "source_text": null}},
  "waste_generated":           {{"value": null, "unit": "MT",      "confidence": 0, "source_page": null, "source_text": null}},
  "waste_recycled_pct":        {{"value": null, "unit": "%",       "confidence": 0, "source_page": null, "source_text": null}},
  "air_pollution_violations":  {{"value": null, "unit": "count",   "confidence": 0, "source_page": null, "source_text": null}},
  "biodiversity_policy":       {{"value": null, "unit": "boolean", "confidence": 0, "source_page": null, "source_text": null}},
  "environmental_fines":       {{"value": null, "unit": "INR",     "confidence": 0, "source_page": null, "source_text": null}},
  "net_zero_commitment":       {{"value": null, "unit": "boolean", "confidence": 0, "source_page": null, "source_text": null}},
  "carbon_reduction_target":   {{"value": null, "unit": "boolean", "confidence": 0, "source_page": null, "source_text": null}}
}}
Fill in real values where you can find them. Return ONLY valid JSON.
"""

SOCIAL_PROMPT = """
Extract SOCIAL data for {company_name} ({symbol}) from their {fy_label} BRSR / Annual Report.
{url_context}

Return this exact JSON structure (fill in real values where found):
{{
  "employee_attrition_pct":     {{"value": null, "unit": "%",      "confidence": 0, "source_page": null, "source_text": null}},
  "employee_satisfaction_score":{{"value": null, "unit": "score",  "confidence": 0, "source_page": null, "source_text": null}},
  "workplace_injuries":         {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "fatalities":                 {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "women_workforce_pct":        {{"value": null, "unit": "%",      "confidence": 0, "source_page": null, "source_text": null}},
  "women_leadership_pct":       {{"value": null, "unit": "%",      "confidence": 0, "source_page": null, "source_text": null}},
  "avg_training_hours":         {{"value": null, "unit": "hours",  "confidence": 0, "source_page": null, "source_text": null}},
  "child_labor_cases":          {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "forced_labor_cases":         {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "csr_spend_pct":              {{"value": null, "unit": "%",      "confidence": 0, "source_page": null, "source_text": null}},
  "customer_complaints":        {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "data_privacy_incidents":     {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "accessibility_policies":     {{"value": null, "unit": "boolean","confidence": 0, "source_page": null, "source_text": null}},
  "grievances_resolved_pct":    {{"value": null, "unit": "%",      "confidence": 0, "source_page": null, "source_text": null}}
}}
Return ONLY valid JSON.
"""

GOVERNANCE_PROMPT = """
Extract GOVERNANCE data for {company_name} ({symbol}) from their {fy_label} BRSR / Annual Report.
{url_context}

Return this exact JSON structure (fill in real values where found):
{{
  "independent_directors_pct":  {{"value": null, "unit": "%",      "confidence": 0, "source_page": null, "source_text": null}},
  "women_directors_pct":        {{"value": null, "unit": "%",      "confidence": 0, "source_page": null, "source_text": null}},
  "anti_corruption_policy":     {{"value": null, "unit": "boolean","confidence": 0, "source_page": null, "source_text": null}},
  "corruption_cases":           {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "regulatory_violations":      {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "pending_litigation":         {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "esg_disclosure_quality":     {{"value": null, "unit": "score",  "confidence": 0, "source_page": null, "source_text": null}},
  "data_breaches":              {{"value": null, "unit": "count",  "confidence": 0, "source_page": null, "source_text": null}},
  "iso27001_certification":     {{"value": null, "unit": "boolean","confidence": 0, "source_page": null, "source_text": null}},
  "whistleblower_mechanism":    {{"value": null, "unit": "boolean","confidence": 0, "source_page": null, "source_text": null}},
  "esg_linked_exec_pay":        {{"value": null, "unit": "boolean","confidence": 0, "source_page": null, "source_text": null}},
  "independent_audit":          {{"value": null, "unit": "boolean","confidence": 0, "source_page": null, "source_text": null}},
  "enterprise_risk_framework":  {{"value": null, "unit": "boolean","confidence": 0, "source_page": null, "source_text": null}}
}}
Return ONLY valid JSON.
"""

RATINGS_PROMPT = """
Find the following ESG ratings for {company_name} ({symbol}) for the year {year}:

1. CDP Climate Score (search cdp.net, CDP disclosure scores India {year})
2. CDP Water Security Score
3. CDP Forests Score
4. S&P Global ESG Score (search spglobal.com ESG scores, 0-100 scale)
5. MSCI ESG Rating (search msci.com/esg-ratings, AAA/AA/A/BBB/BB/B/CCC scale)

Also search: "{company_name} CDP score {year}", "{company_name} MSCI ESG rating", "{company_name} S&P ESG"

Return JSON:
{{
  "cdp_climate":  {{"score": null, "confidence": 0.0, "source": null}},
  "cdp_water":    {{"score": null, "confidence": 0.0, "source": null}},
  "cdp_forest":   {{"score": null, "confidence": 0.0, "source": null}},
  "sp_esg":       {{"score": null, "confidence": 0.0, "source": null}},
  "msci":         {{"rating": null, "score": null, "confidence": 0.0, "source": null}}
}}
Return ONLY valid JSON.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _url_context(brsr_url: Optional[str], annual_url: Optional[str]) -> str:
    parts = []
    if brsr_url:
        parts.append(f"BRSR document URL: {brsr_url}")
    if annual_url and annual_url != brsr_url:
        parts.append(f"Annual Report URL: {annual_url}")
    if parts:
        return "Use these documents: " + " | ".join(parts)
    return "Search the web for this company's BRSR report."


def _safe_get(d: Any, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, default)
    return d


def _merge_env_data(parsed: Any) -> dict:
    if isinstance(parsed, dict):
        return parsed
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Agent 2
# ─────────────────────────────────────────────────────────────────────────────

class ESGExtractorAgent:
    def __init__(self, client: GeminiClient, checkpoint: CheckpointManager):
        self.client = client
        self.checkpoint = checkpoint

    def _save_raw(self, company_name: str, year: int, tag: str, data):
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in company_name)[:40]
        path = RAW_DIR / f"{safe_name}_{year}_{tag}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _find_reports(self, name: str, symbol: str, year: int,
                      brsr_url: Optional[str], annual_url: Optional[str]
                      ) -> tuple[Optional[str], Optional[str]]:
        if brsr_url and annual_url:
            return brsr_url, annual_url
        fy = BRSR_YEARS[year]
        try:
            parsed, _ = self.client.search_and_extract_json(
                FIND_REPORT_PROMPT.format(company_name=name, symbol=symbol or "", fy_label=fy, year=year)
            )
            if isinstance(parsed, dict):
                brsr_url = brsr_url or parsed.get("brsr_report_url")
                annual_url = annual_url or parsed.get("annual_report_url")
        except Exception as e:
            logger.warning(f"  Report URL discovery failed for {name}: {e}")
        return brsr_url, annual_url

    def _extract_env(self, name: str, symbol: str, year: int,
                     brsr_url: Optional[str], annual_url: Optional[str]) -> tuple[dict, list]:
        fy = BRSR_YEARS[year]
        url_ctx = _url_context(brsr_url, annual_url)
        try:
            parsed, citations = self.client.search_and_extract_json(
                ENVIRONMENTAL_PROMPT.format(company_name=name, symbol=symbol or "", fy_label=fy, url_context=url_ctx)
            )
            env = _merge_env_data(parsed)
            self._save_raw(name, year, "env", env)
            return env, citations
        except Exception as e:
            logger.warning(f"  ENV extraction failed for {name}/{year}: {e}")
            return {}, []

    def _extract_soc(self, name: str, symbol: str, year: int,
                     brsr_url: Optional[str], annual_url: Optional[str]) -> tuple[dict, list]:
        fy = BRSR_YEARS[year]
        url_ctx = _url_context(brsr_url, annual_url)
        try:
            parsed, citations = self.client.search_and_extract_json(
                SOCIAL_PROMPT.format(company_name=name, symbol=symbol or "", fy_label=fy, url_context=url_ctx)
            )
            soc = _merge_env_data(parsed)
            self._save_raw(name, year, "soc", soc)
            return soc, citations
        except Exception as e:
            logger.warning(f"  SOC extraction failed for {name}/{year}: {e}")
            return {}, []

    def _extract_gov(self, name: str, symbol: str, year: int,
                     brsr_url: Optional[str], annual_url: Optional[str]) -> tuple[dict, list]:
        fy = BRSR_YEARS[year]
        url_ctx = _url_context(brsr_url, annual_url)
        try:
            parsed, citations = self.client.search_and_extract_json(
                GOVERNANCE_PROMPT.format(company_name=name, symbol=symbol or "", fy_label=fy, url_context=url_ctx)
            )
            gov = _merge_env_data(parsed)
            self._save_raw(name, year, "gov", gov)
            return gov, citations
        except Exception as e:
            logger.warning(f"  GOV extraction failed for {name}/{year}: {e}")
            return {}, []

    def _extract_ratings(self, name: str, symbol: str, year: int) -> tuple[dict, list]:
        try:
            parsed, citations = self.client.search_and_extract_json(
                RATINGS_PROMPT.format(company_name=name, symbol=symbol or "", year=year)
            )
            ratings = _merge_env_data(parsed)
            self._save_raw(name, year, "ratings", ratings)
            return ratings, citations
        except Exception as e:
            logger.warning(f"  Ratings extraction failed for {name}/{year}: {e}")
            return {}, []

    def process_job(self, job) -> bool:
        """
        Process a single scraping job row from checkpoint DB.
        Returns True on success.
        """
        job_id    = job["id"]
        co_id     = job["company_id"]
        year      = job["year"]
        name      = job["name"]
        symbol    = job["symbol"] or ""
        brsr_url  = job["brsr_url"]
        annual_url = job["annual_url"]

        fy = BRSR_YEARS.get(year, str(year))
        logger.info(f"  ▶ {name} ({symbol}) | {fy}")

        self.checkpoint.mark_started(job_id)
        try:
            # 1. Find report URLs if missing
            brsr_url, annual_url = self._find_reports(name, symbol, year, brsr_url, annual_url)

            # 2. Extract E / S / G in sequence (to respect rate limits)
            env, cit_e = self._extract_env(name, symbol, year, brsr_url, annual_url)
            soc, cit_s = self._extract_soc(name, symbol, year, brsr_url, annual_url)
            gov, cit_g = self._extract_gov(name, symbol, year, brsr_url, annual_url)

            # 3. Ratings
            ratings, cit_r = self._extract_ratings(name, symbol, year)

            # 4. Score
            esg_scores = compute_esg_scores(env, soc, gov)

            # 5. Assemble payload
            all_citations = cit_e + cit_s + cit_g + cit_r
            # Deduplicate citations by URI
            seen_uris = set()
            dedup_citations = []
            for c in all_citations:
                uri = c.get("uri", "")
                if uri and uri not in seen_uris:
                    seen_uris.add(uri)
                    dedup_citations.append(c)

            payload = {
                "company_name":      name,
                "symbol":            symbol,
                "cin":               job.get("cin"),
                "exchange":          job.get("exchange"),
                "year":              year,
                "fiscal_year":       fy,
                "brsr_report_url":   brsr_url,
                "annual_report_url": annual_url,
                "citations":         dedup_citations,
                "environmental":     env,
                "social":            soc,
                "governance":        gov,
                "ratings":           ratings,
                "esg_scores":        esg_scores,
                "scraped_at":        datetime.utcnow().isoformat() + "Z",
            }

            # 6. Persist
            self.checkpoint.save_esg(co_id, year, payload)
            self.checkpoint.mark_done(job_id)
            logger.info(f"    ✓ ESG score={esg_scores.get('final_esg_score')}  grade={esg_scores.get('grade')}")
            return True

        except Exception as e:
            logger.error(f"    ✗ {name}/{year} FAILED: {e}", exc_info=True)
            self.checkpoint.mark_failed(job_id, str(e))
            return False

    def run(self, years: Optional[list] = None) -> dict:
        jobs = self.checkpoint.pending_jobs()
        if years:
            jobs = [j for j in jobs if j["year"] in years]

        total  = len(jobs)
        done   = 0
        failed = 0
        logger.info(f"Agent 2: {total} pending scraping jobs")

        for i, job in enumerate(jobs, 1):
            logger.info(f"[{i}/{total}] Processing {job['name']} {job['year']}")
            ok = self.process_job(job)
            if ok:
                done += 1
            else:
                failed += 1

        logger.info(f"Agent 2 done — completed={done} failed={failed}")
        return {"completed": done, "failed": failed, "total": total}

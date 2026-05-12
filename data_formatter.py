"""
Data Formatter

Assembles the final nested JSON output from checkpoint DB:

{
  "metadata": { ... },
  "data": {
    "2022": {
      "fiscal_year": "FY 2021-22",
      "regulatory_requirement": "...",
      "total_companies_reported": 523,
      "companies": [ { full company ESG payload } ]
    },
    ...
  }
}
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import BRSR_YEARS, BRSR_REGULATORY_CONTEXT, FINAL_DIR
from checkpoint_manager import CheckpointManager

logger = logging.getLogger(__name__)


def _grade_label(score: Optional[float]) -> str:
    if score is None:
        return "N/A"
    if score >= 85:
        return "A+"
    if score >= 75:
        return "A"
    if score >= 65:
        return "B+"
    if score >= 55:
        return "B"
    if score >= 45:
        return "C+"
    if score >= 35:
        return "C"
    return "D"


def _cdp_letter_to_score(letter: Optional[str]) -> Optional[float]:
    """Convert CDP letter grade to numeric (for display)."""
    mapping = {"A": 100, "A-": 90, "B": 75, "B-": 65, "C": 50, "C-": 40, "D": 25, "D-": 15, "F": 5}
    return mapping.get(str(letter).strip().upper()) if letter else None


def _msci_to_numeric(rating: Optional[str]) -> Optional[float]:
    mapping = {"AAA": 10, "AA": 8.5, "A": 7, "BBB": 5.5, "BB": 4, "B": 2.5, "CCC": 1}
    return mapping.get(str(rating).strip().upper()) if rating else None


def _enrich_company(payload: dict) -> dict:
    """Add derived fields and ensure complete structure."""
    # Ratings — add numeric equivalents
    ratings = payload.get("ratings", {})
    for key in ("cdp_climate", "cdp_water", "cdp_forest"):
        if key in ratings and isinstance(ratings[key], dict):
            score = ratings[key].get("score")
            ratings[key]["numeric"] = _cdp_letter_to_score(score)
    if "msci" in ratings and isinstance(ratings["msci"], dict):
        ratings["msci"]["numeric"] = _msci_to_numeric(ratings["msci"].get("rating"))

    # Ensure grade
    esg = payload.get("esg_scores", {})
    if esg and esg.get("grade") in (None, "N/A"):
        esg["grade"] = _grade_label(esg.get("final_esg_score"))

    return payload


def build_output(checkpoint: CheckpointManager, years: Optional[list] = None) -> dict:
    target_years = years or list(BRSR_YEARS.keys())
    output = {
        "metadata": {
            "generated_at":    datetime.utcnow().isoformat() + "Z",
            "scraper_version": "1.0.0",
            "model":           "gemini-2.5-pro",
            "years_covered":   target_years,
            "schema_version":  "BRSR-ESG-v1",
            "esg_weights": {
                "environmental": "40%",
                "social":        "30%",
                "governance":    "30%",
            },
        },
        "data": {},
    }

    for year in target_years:
        fy = BRSR_YEARS.get(year, str(year))
        reg = BRSR_REGULATORY_CONTEXT.get(year, "")

        companies_data = checkpoint.all_esg_for_year(year)
        companies_data = [_enrich_company(c) for c in companies_data]

        # Year-level stats
        scores = [c["esg_scores"]["final_esg_score"]
                  for c in companies_data
                  if c.get("esg_scores", {}).get("final_esg_score") is not None]
        avg_score = round(sum(scores) / len(scores), 2) if scores else None

        output["data"][str(year)] = {
            "fiscal_year":              fy,
            "regulatory_requirement":   reg,
            "total_companies_reported": len(companies_data),
            "avg_esg_score":            avg_score,
            "companies":                companies_data,
        }
        logger.info(f"Year {year}: {len(companies_data)} companies, avg_esg={avg_score}")

    return output


def save_output(output: dict, filename: str = "brsr_esg_data.json") -> Path:
    path = FINAL_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    size_mb = path.stat().st_size / 1_048_576
    logger.info(f"Output saved → {path}  ({size_mb:.1f} MB)")
    return path


def save_year_outputs(output: dict) -> list[Path]:
    """Also write one file per year for easy consumption."""
    paths = []
    for year_str, year_data in output["data"].items():
        fname = f"brsr_esg_{year_str}.json"
        path = FINAL_DIR / fname
        with open(path, "w", encoding="utf-8") as f:
            json.dump(year_data, f, ensure_ascii=False, indent=2)
        paths.append(path)
        logger.info(f"  Year file → {path}")
    return paths


def generate_summary_report(output: dict) -> str:
    """Human-readable summary to stdout / log."""
    lines = [
        "═" * 70,
        "  BRSR ESG SCRAPER — SUMMARY REPORT",
        f"  Generated: {output['metadata']['generated_at']}",
        "═" * 70,
    ]
    for year_str, year_data in sorted(output["data"].items()):
        lines.append(f"\n  {year_data['fiscal_year']} ({year_str})")
        lines.append(f"    Companies: {year_data['total_companies_reported']}")
        lines.append(f"    Avg ESG Score: {year_data.get('avg_esg_score', 'N/A')}")
        lines.append(f"    Regulatory: {year_data['regulatory_requirement'][:70]}...")

        # Grade distribution
        grades: dict[str, int] = {}
        for co in year_data["companies"]:
            g = co.get("esg_scores", {}).get("grade", "N/A")
            grades[g] = grades.get(g, 0) + 1
        grade_str = "  ".join(f"{g}:{n}" for g, n in sorted(grades.items()))
        lines.append(f"    Grades: {grade_str}")
    lines.append("\n" + "═" * 70)
    return "\n".join(lines)

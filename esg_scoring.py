"""
ESG Scoring Engine — 4-layer architecture:
  Layer 1: raw metrics (from agent 2)
  Layer 2: normalized KPI scores (0-100)
  Layer 3: weighted pillar scores (E / S / G)
  Layer 4: final ESG score + grade + confidence
"""

from __future__ import annotations
from typing import Optional
from config import E_WEIGHT, S_WEIGHT, G_WEIGHT, GRADE_THRESHOLDS


# ─────────────────────────────────────────────────────────────────────────────
# KPI catalogue
# Each entry: (category, kpi_key, direction, weight)
# direction: "positive" → higher=better, "negative" → lower=better, "boolean"
# ─────────────────────────────────────────────────────────────────────────────
ENVIRONMENTAL_KPIS = [
    ("emissions",    "scope1_emissions",             "negative",  10),
    ("emissions",    "scope2_emissions",             "negative",   8),
    ("emissions",    "scope3_emissions",             "negative",   8),
    ("energy",       "renewable_energy_pct",         "positive",  10),
    ("energy",       "total_energy_consumption",     "negative",   5),
    ("water",        "water_consumption",            "negative",   5),
    ("water",        "water_recycled_pct",           "positive",   5),
    ("waste",        "waste_generated",              "negative",   5),
    ("waste",        "waste_recycled_pct",           "positive",   7),
    ("pollution",    "air_pollution_violations",     "negative",   8),
    ("biodiversity", "biodiversity_policy",          "boolean",    5),
    ("compliance",   "environmental_fines",          "negative",  10),
    ("targets",      "net_zero_commitment",          "boolean",    7),
    ("targets",      "carbon_reduction_target",      "boolean",    7),
]

SOCIAL_KPIS = [
    ("workforce",    "employee_attrition_pct",       "negative",   8),
    ("workforce",    "employee_satisfaction_score",  "positive",  10),
    ("safety",       "workplace_injuries",           "negative",  10),
    ("safety",       "fatalities",                   "negative",  15),
    ("dei",          "women_workforce_pct",          "positive",   7),
    ("dei",          "women_leadership_pct",         "positive",   8),
    ("training",     "avg_training_hours",           "positive",   5),
    ("human_rights", "child_labor_cases",            "negative",  15),
    ("human_rights", "forced_labor_cases",           "negative",  15),
    ("community",    "csr_spend_pct",                "positive",   5),
    ("customer",     "customer_complaints",          "negative",   5),
    ("customer",     "data_privacy_incidents",       "negative",  10),
    ("inclusion",    "accessibility_policies",       "boolean",    5),
    ("grievance",    "grievances_resolved_pct",      "positive",   7),
]

GOVERNANCE_KPIS = [
    ("board",        "independent_directors_pct",    "positive",  10),
    ("board",        "women_directors_pct",          "positive",   8),
    ("ethics",       "anti_corruption_policy",       "boolean",    8),
    ("ethics",       "corruption_cases",             "negative",  15),
    ("compliance",   "regulatory_violations",        "negative",  15),
    ("compliance",   "pending_litigation",           "negative",   7),
    ("transparency", "esg_disclosure_quality",       "positive",  10),
    ("cybersecurity","data_breaches",                "negative",  12),
    ("cybersecurity","iso27001_certification",       "boolean",    5),
    ("whistleblower","whistleblower_mechanism",      "boolean",    5),
    ("compensation", "esg_linked_exec_pay",          "boolean",    5),
    ("audit",        "independent_audit",            "boolean",    7),
    ("risk",         "enterprise_risk_framework",    "boolean",    8),
]

# Expected max values for normalization of "negative" numeric KPIs
# These are industry-wide upper bounds for Indian listed companies
MAX_VALUES = {
    "scope1_emissions":          5_000_000,   # tCO2e  (large conglomerate)
    "scope2_emissions":          2_000_000,
    "scope3_emissions":         10_000_000,
    "total_energy_consumption":  50_000_000,  # GJ
    "water_consumption":         500_000_000, # KL
    "waste_generated":           5_000_000,   # MT
    "air_pollution_violations":  50,
    "environmental_fines":       1_000_000_000,  # INR
    "workplace_injuries":        500,
    "fatalities":                50,
    "child_labor_cases":         20,
    "forced_labor_cases":        20,
    "customer_complaints":       10_000,
    "data_privacy_incidents":    50,
    "corruption_cases":          20,
    "regulatory_violations":     50,
    "pending_litigation":        200,
    "data_breaches":             20,
    "employee_attrition_pct":    80,          # %
}

MAX_VALUES_POSITIVE = {
    "renewable_energy_pct":     100,
    "water_recycled_pct":       100,
    "waste_recycled_pct":       100,
    "employee_satisfaction_score": 100,
    "women_workforce_pct":      100,
    "women_leadership_pct":     100,
    "avg_training_hours":       200,
    "csr_spend_pct":            10,
    "grievances_resolved_pct":  100,
    "independent_directors_pct":100,
    "women_directors_pct":      100,
    "esg_disclosure_quality":   100,
}


def _extract_val(metric: Optional[dict]) -> Optional[float]:
    if metric is None:
        return None
    if isinstance(metric, dict):
        v = metric.get("value")
    else:
        v = metric
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _extract_conf(metric: Optional[dict]) -> float:
    if isinstance(metric, dict):
        return float(metric.get("confidence", 0.5))
    return 0.5 if metric is not None else 0.0


def _normalize(kpi_key: str, direction: str, raw_val: float) -> float:
    """Return 0-100 score."""
    if direction == "boolean":
        return 100.0 if raw_val else 0.0

    if direction == "positive":
        max_v = MAX_VALUES_POSITIVE.get(kpi_key, 100)
        score = (raw_val / max_v) * 100
    else:  # negative
        max_v = MAX_VALUES.get(kpi_key, 1)
        score = 100 - ((raw_val / max_v) * 100)

    return max(0.0, min(100.0, score))


def _pillar_score(kpi_defs: list, pillar_data: dict) -> dict:
    """Return weighted pillar score + per-KPI breakdown."""
    total_weight = 0
    weighted_sum = 0.0
    conf_sum = 0.0
    conf_count = 0
    kpi_scores = {}

    for _cat, key, direction, weight in kpi_defs:
        raw_metric = pillar_data.get(key)
        raw_val = _extract_val(raw_metric)
        conf = _extract_conf(raw_metric)

        if raw_val is None:
            kpi_scores[key] = {"score": None, "weight": weight, "confidence": 0.0}
            continue

        norm = _normalize(key, direction, raw_val)
        weighted_contribution = (norm * weight) / 100
        weighted_sum += weighted_contribution
        total_weight += weight
        conf_sum += conf
        conf_count += 1

        kpi_scores[key] = {
            "score": round(norm, 2),
            "raw_value": raw_val,
            "weight": weight,
            "confidence": round(conf, 2),
        }

    if total_weight == 0:
        return {"score": None, "kpi_scores": kpi_scores, "data_coverage": 0.0}

    pillar = (weighted_sum / total_weight) * 100
    coverage = total_weight / sum(w for _, _, _, w in kpi_defs)
    avg_conf = conf_sum / conf_count if conf_count else 0.0

    return {
        "score": round(pillar, 2),
        "kpi_scores": kpi_scores,
        "data_coverage": round(coverage, 3),
        "avg_confidence": round(avg_conf, 3),
    }


def _grade(score: float) -> str:
    for g, threshold in GRADE_THRESHOLDS.items():
        if score >= threshold:
            return g
    return "D"


def compute_esg_scores(env_data: dict, soc_data: dict, gov_data: dict) -> dict:
    """
    Top-level entry point.
    env_data / soc_data / gov_data are dicts of {kpi_key: {value, unit, confidence, ...}}
    """
    e = _pillar_score(ENVIRONMENTAL_KPIS, env_data)
    s = _pillar_score(SOCIAL_KPIS, soc_data)
    g = _pillar_score(GOVERNANCE_KPIS, gov_data)

    scores = [sc["score"] for sc in [e, s, g] if sc["score"] is not None]
    if not scores:
        return {
            "environmental": e, "social": s, "governance": g,
            "final_esg_score": None, "grade": "N/A", "confidence_score": 0.0
        }

    e_s = e["score"] or 0
    s_s = s["score"] or 0
    g_s = g["score"] or 0
    final = (e_s * E_WEIGHT) + (s_s * S_WEIGHT) + (g_s * G_WEIGHT)

    coverages = [p["data_coverage"] for p in [e, s, g] if p.get("data_coverage") is not None]
    confs = [p["avg_confidence"] for p in [e, s, g] if p.get("avg_confidence") is not None]
    confidence = (sum(coverages) / len(coverages)) * (sum(confs) / len(confs)) if coverages and confs else 0.0

    return {
        "environmental": e,
        "social": s,
        "governance": g,
        "final_esg_score": round(final, 2),
        "grade": _grade(final),
        "confidence_score": round(confidence, 3),
    }

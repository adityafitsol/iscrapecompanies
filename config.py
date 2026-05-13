import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
FINAL_DIR = DATA_DIR / "final"
CHECKPOINT_DB = DATA_DIR / "checkpoint.db"
LOG_FILE = BASE_DIR / "scraper.log"

SERVICE_ACCOUNT_FILE = str(BASE_DIR / "quiet-mechanic-451307-s9-1bd5db312124.json")
PROJECT_ID = "quiet-mechanic-451307-s9"
LOCATION = "us-central1"
MODEL_ID = "gemini-2.5-pro"

# BRSR reporting years → fiscal year labels
BRSR_YEARS = {
    2021: "FY 2020-21",
    2022: "FY 2021-22",
    2023: "FY 2022-23",
    2024: "FY 2023-24",
    2025: "FY 2024-25",
}

# SEBI BRSR regulatory context per year
BRSR_REGULATORY_CONTEXT = {
    2021: "BRR (Business Responsibility Report) — predecessor of BRSR — required for top 1000 NSE-listed companies by market cap (SEBI Circular CIR/CFD/CMD/10/2015). Early adopters also filed voluntary BRSR.",
    2022: "Voluntary BRSR for top 1000 NSE-listed companies by market cap (SEBI Circular SEBI/HO/CFD/CMD-2/P/CIR/2021/562)",
    2023: "Mandatory BRSR for top 1000 NSE-listed companies by market cap (SEBI Circular SEBI/HO/CFD/CMD-2/P/CIR/2021/562)",
    2024: "Mandatory BRSR + BRSR Core mandatory for top 150 companies by market cap (SEBI Circular SEBI/HO/CFD/CFD-SEC-2/P/CIR/2023/122)",
    2025: "Mandatory BRSR + BRSR Core mandatory for top 250 companies by market cap",
}

# Rate limiting
REQUESTS_PER_MINUTE = 30          # Stay safely under Vertex AI quota
SLEEP_BETWEEN_REQUESTS = 2.5      # seconds
MAX_RETRIES = 4
RETRY_BACKOFF_BASE = 5            # seconds, exponential

# ESG weights
E_WEIGHT = 0.40
S_WEIGHT = 0.30
G_WEIGHT = 0.30

# Grade thresholds
GRADE_THRESHOLDS = {
    "A+": 85,
    "A":  75,
    "B+": 65,
    "B":  55,
    "C+": 45,
    "C":  35,
    "D":  0,
}

for d in [DATA_DIR, RAW_DIR, FINAL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

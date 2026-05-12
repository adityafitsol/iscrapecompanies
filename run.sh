#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────
# BRSR ESG Scraper — nohup launcher
#
# Usage examples:
#   bash run.sh                          # Full run, all years
#   bash run.sh --years 2023 2024        # Only 2023-24
#   bash run.sh --agent 1                # Only discovery
#   bash run.sh --agent 2                # Only ESG extraction
#   bash run.sh --export-only            # Rebuild JSON from DB
#
# To monitor:
#   tail -f scraper.log
#   tail -f nohup.out
# ─────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── 1. Virtual env ────────────────────────────────────────────────
if [ ! -d ".venv" ]; then
    echo "[run.sh] Creating virtual environment..."
    python3 -m venv .venv
fi

source .venv/bin/activate

# ── 2. Install deps ───────────────────────────────────────────────
echo "[run.sh] Installing / upgrading dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

# ── 3. Launch with nohup ─────────────────────────────────────────
echo "[run.sh] Launching scraper (nohup)..."
echo "[run.sh] Monitor with: tail -f scraper.log"

nohup python main.py "$@" >> nohup.out 2>&1 &
PID=$!

echo "[run.sh] PID=$PID"
echo "$PID" > scraper.pid
echo "[run.sh] PID saved to scraper.pid"
echo "[run.sh] Done. Scraper running in background."
echo ""
echo "  tail -f scraper.log     # structured logs"
echo "  tail -f nohup.out       # stdout / stderr"
echo "  kill \$(cat scraper.pid) # graceful stop"

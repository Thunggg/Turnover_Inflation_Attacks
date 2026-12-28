#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[1/3] Running preflight unit tests..."
python3 tests/test_preflight.py

echo "[2/3] Running quick smoke test to verify end-to-end pipeline..."
python3 scripts/run_experiments.py --mode smoke --out-dir results/v2_smoke

echo "[3/3] Starting full 5-seed paper suite (resumable)..."
WORKERS="${WORKERS:-4}"
python3 scripts/run_experiments.py --mode paper --workers "${WORKERS}" --resume --out-dir results/v2

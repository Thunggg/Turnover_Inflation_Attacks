#!/usr/bin/env bash
# Run the full experimental campaign on one EC2 instance, resumably.
#
#   bash scripts/run_all_ec2.sh                 # everything in configs/ec2/campaign.yaml order
#   bash scripts/run_all_ec2.sh rq1 rq3         # selected parts
#   WORKERS=32 bash scripts/run_all_ec2.sh rq2
#
# Every part uses a fixed run id (<part>_main), so rerunning the script after an
# interruption resumes: trained checkpoints and finished cells are skipped. Logs go to
# outputs/logs/<part>.log. Nothing here downloads data or contacts external services.
set -euo pipefail

cd "$(dirname "$0")/.."
WORKERS="${WORKERS:-$(python -c 'import os; print(max(1, (os.cpu_count() or 2) - 1))')}"
OUT="${OUTPUTS:-outputs}"
mkdir -p "$OUT/logs"

ALL_PARTS=(theory verify rq1 rq2 rq3 rq4 rq5 sens_eps sens_margin sens_fee sens_eta)
PARTS=("$@")
[ ${#PARTS[@]} -eq 0 ] && PARTS=("${ALL_PARTS[@]}")

config_of() {
  case "$1" in
    theory) echo configs/theory_validation.yaml ;;
    rq1|rq2|rq3|rq4|rq5) echo "configs/$1.yaml" ;;
    sens_eps) echo configs/sensitivity/eps_grid.yaml ;;
    sens_margin) echo configs/sensitivity/margin.yaml ;;
    sens_fee) echo configs/sensitivity/fee_ratio.yaml ;;
    sens_eta) echo configs/sensitivity/eta.yaml ;;
    *) echo "" ;;
  esac
}

python -c "import tia, gymnasium" || { echo "install the package first: pip install -e '.[all]'"; exit 1; }

for part in "${PARTS[@]}"; do
  log="$OUT/logs/$part.log"
  echo "[$(date -u +%FT%TZ)] start $part (workers=$WORKERS)" | tee -a "$log"
  if [ "$part" = "verify" ]; then
    python -m tia.cli --outputs "$OUT" verify-theory --full --run-id verify_main >>"$log" 2>&1 || \
      echo "theory checks reported a failure; see $OUT/verify_main/theory_checks.md" | tee -a "$log"
    continue
  fi
  cfg="$(config_of "$part")"
  [ -z "$cfg" ] && { echo "unknown part $part" | tee -a "$log"; exit 2; }
  if [ "$part" = "theory" ]; then
    python -m tia.cli --outputs "$OUT" theory-validate --config "$cfg" --run-id theory_main >>"$log" 2>&1
  else
    for stage in prepare run evaluate; do
      python -m tia.cli --outputs "$OUT" run --config "$cfg" --stage "$stage" --run-id "${part}_main" \
        --workers "$WORKERS" >>"$log" 2>&1
      echo "[$(date -u +%FT%TZ)] $part: $stage done" | tee -a "$log"
    done
  fi
  python -m tia.cli --outputs "$OUT" plots --input "$OUT/${part}_main" >>"$log" 2>&1 || true
  echo "[$(date -u +%FT%TZ)] end $part" | tee -a "$log"
done
python -m tia.cli --outputs "$OUT" check-outputs | tee -a "$OUT/logs/check_outputs.log"

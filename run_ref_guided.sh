#!/bin/bash
# Reference-guided pseudo-labels, step 1 of REF_GUIDED_PLAN.md: everything that needs no training.
#
#   bash run_ref_guided.sh             # from WSL; safe to rerun: finished seeds are skipped
#
# 1. align_report.py: how many ACDC pairs align, per condition (CPU, images only), and a figure
#    to check the bonnet mask by eye. Look at it before trusting the rest.
# 2. ref_guided.py for each weather_fda seed, mode guard (fixed in the plan, not chosen from 3).
# 3. score_pseudo.py on the filled labels and on the filled pixels alone, then ref_report.py:
#    the step-1 table for EXPERIMENT_LOG.md. This is the only part that opens ACDC train labels.
# Training (st_ref_unseen) is section 12 of run_experiments.sh, to run once the setup is agreed.
set -eu
cd "$(dirname "$0")"
source ~/venvs/rocm72/bin/activate
export HSA_ENABLE_DXG_DETECTION=1

PSEUDO=~/datasets/pseudo
[ -f results/ref_alignment.json ] || python -u align_report.py --out results/ref_alignment.json --figure results/ref_alignment.jpg

for s in 0 1 2 3 4; do
  base=$PSEUDO/weather_fda_s$s
  [ -f "$base/meta.json" ] || { echo "no base pseudo-labels in $base: run section 10 of run_experiments.sh first"; exit 1; }
  if [ -f "${base}_ref/meta.json" ]; then echo "== skip weather_fda_s$s (filled)"; continue; fi
  python -u ref_guided.py --run "runs/weather_fda_s$s" --base "$base" --out "${base}_ref" --filled-out "${base}_ref_filled"
done

python score_pseudo.py "$PSEUDO"/weather_fda_s?_ref --out results/pseudo_quality_ref.json
python score_pseudo.py "$PSEUDO"/weather_fda_s?_ref_filled --out results/pseudo_quality_ref_filled.json
python ref_report.py --pseudo "$PSEUDO" --out results/ref_guided_step1.md
echo "== step 1 finished $(date '+%F %T'): results/ref_alignment.jpg, results/ref_guided_step1.md"

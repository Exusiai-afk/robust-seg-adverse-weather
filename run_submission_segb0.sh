#!/bin/bash
# Second ACDC test-server submission (12-16, EXPERIMENT_LOG): segb0_st_all_s0, the SegFormer-B0
# counterpart of the submitted st_all_s0. From WSL, once run_experiments.sh (with section 17) and the
# full-size evaluations of the 12-16 batch have finished:
#
#   bash run_submission_segb0.sh
#
# Trains the run (section 17 of run_experiments.sh; every other run is skipped as done), evaluates it
# like the other runs, checks that predict_test.py reproduces its full-size val scores, writes the test
# predictions and the model file, checks the zip, and copies the files to LAB/final/submission/.
# Uploading is done by hand on acdc.vision.ee.ethz.ch/submit.
set -eu
cd "$(dirname "$0")"
source ~/venvs/rocm72/bin/activate
export HSA_ENABLE_DXG_DETECTION=1

name=segb0_st_all_s0
sub=~/datasets/submission
full=~/datasets/prepared_acdc_full

bash run_experiments.sh
[ -f "runs/$name/done" ] || { echo "$name did not finish"; exit 1; }
echo "== evaluate $name  $(date '+%F %T')"
python evaluate_runs.py --only "$name" --sets acdc:val --data "$full" --suffix @full
python evaluate_runs.py --only "$name" --sets foggy_driving:test --data ~/datasets/prepared_fd_half --suffix @half
echo "== val check: must equal the acdc/val/*@full scores above  $(date '+%F %T')"
python predict_test.py --run "runs/$name" --data "$full" --split val --out "$sub/${name}_val_check" --score ~/datasets/acdc
echo "== test predictions  $(date '+%F %T')"
python predict_test.py --run "runs/$name" --data "$full" --out "$sub/${name}_full" --zip
python check_submission.py "$sub/${name}_full.zip" --compare "$sub/st_all_s0_full.zip"
python export_weights.py --run "runs/$name" --out "$sub/${name}_last_weights.pth"
cp "$sub/${name}_full.zip" "$sub/${name}_full.json" "$sub/${name}_last_weights.pth" ../submission/
echo "== submission files ready  $(date '+%F %T')"

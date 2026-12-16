#!/bin/bash
# Experiment batch (2026-11-01): 2000-step fine-tunes of VainF from its Cityscapes weights.
#
#   bash run_experiments.sh            # from WSL; safe to rerun: finished runs are skipped,
#                                      # interrupted ones resume from their last.pth
#
# 1. Main comparison, 3 seeds: no weather vs all four effects (p = 0.5).
# 2. One effect at a time (p = 0.5), seed 0, including night_simple for the night ablation.
# Each run evaluates every 500 steps on Cityscapes val and every prepared adverse set.
# summarize_runs.py reports the final (2000-step) evaluation, not best.pth.
set -u
cd "$(dirname "$0")"
source ~/venvs/rocm72/bin/activate
export HSA_ENABLE_DXG_DETECTION=1

ITERS=2000
run() {  # run NAME [train.py options...]
  local name=$1; shift
  if [ -f "runs/$name/done" ]; then echo "== skip $name (done)"; return; fi
  echo "== $name  $(date '+%F %T')"
  if [ -f "runs/$name/last.pth" ]; then
    python -u train.py --resume "runs/$name/last.pth" --iters "$ITERS"
  else
    python -u train.py --name "$name" --iters "$ITERS" --eval-every 500 --log-every 100 "$@"
  fi && touch "runs/$name/done"
}

for s in 0 1 2; do
  run "plain_s$s"   --weather none --seed "$s"
  run "weather_s$s" --weather fog night rain snow --seed "$s"
done
for e in fog night rain snow night_simple; do
  run "only_${e}_s0" --weather "$e" --seed 0
done
# 3. Follow-up: fog alone hurt every adverse set; retry with lighter fog (Foggy Cityscapes range).
run "only_fog_light_s0" --weather fog --fog-beta 0.005 0.02 --seed 0
# 4. The cause was a depth bug: unmeasured top/bottom rows were set to 1000 m, so fog hid
#    labelled buildings and road completely. Runs above used the old depth maps
#    (kept as cityscapes/*/depth_rowbug); these use the fixed ones.
run "only_fog_fixed_s0" --weather fog --seed 0
run "only_fog_light_fixed_s0" --weather fog --fog-beta 0.005 0.02 --seed 0
# 5. The main weather comparison again on the fixed depth (fog and night use depth).
for s in 0 1 2; do
  run "weather_fixed_s$s" --weather fog night rain snow --seed "$s"
done
# 6. Two more seeds on the main comparison (5 in total): with 3, most ACDC gains had p > 0.05.
for s in 3 4; do
  run "plain_s$s"         --weather none --seed "$s"
  run "weather_fixed_s$s" --weather fog night rain snow --seed "$s"
done
# 7. FDA with unlabeled ACDC train images as targets, alone and next to the synthetic effects.
for s in 0 1 2 3 4; do
  run "fda_s$s"         --weather fda --fda-targets acdc:train --seed "$s"
  run "weather_fda_s$s" --weather fog night rain snow fda --fda-targets acdc:train --seed "$s"
done
# 8. What does FDA fix? Copy only the target's mean colour (beta 0), or copy ACDC's clear-weather
#    references (the same camera, without the weather).
for s in 0 1 2; do
  run "fda_mean_s$s" --weather fda --fda-beta 0 0 --seed "$s"
  run "fda_ref_s$s"  --weather fda --fda-targets acdc:train:ref --seed "$s"
done
# 9. Does the FDA gain need ACDC at all? Ordinary colour jitter, with no target images, as VainF
#    used for the weights we start from.
for s in 0 1 2; do
  run "jitter_s$s" --weather jitter --seed "$s"
done
# 10. Self-training, one round. Each weather_fda seed labels ACDC train; its student restarts from
#     VainF's weights with half of each batch pseudo-labelled. st_unseen leaves out the recordings
#     that also appear in ACDC val; st_all uses all 1600 images.
for s in 0 1 2 3 4; do
  labels=~/datasets/pseudo/weather_fda_s$s
  [ -f "$labels/meta.json" ] || python -u pseudo_labels.py --run "runs/weather_fda_s$s" --out "$labels" || exit 1
  run "st_unseen_s$s" --weather fog night rain snow fda --pseudo "$labels" --pseudo-unseen --seed "$s"
  run "st_all_s$s"    --weather fog night rain snow fda --pseudo "$labels" --seed "$s"
done
# 11. Control for section 10: the teacher through the same mixed batches at learning rate 0, so that
#     only its BatchNorm statistics move.
ITERS=200
for s in 0 1 2 3 4; do
  run "bn_mix_s$s" --weather fog night rain snow fda --pseudo ~/datasets/pseudo/weather_fda_s$s --pseudo-unseen \
      --init "runs/weather_fda_s$s/last.pth" --lr 0 --seed "$s"
done
# 12. Reference-guided pseudo-labels (REF_GUIDED_PLAN.md): as st_unseen, but pixels the pseudo-labels left
#     ignored are filled from the teacher's labels on ACDC's clear-weather photo (ref_guided.py, mode guard).
#     Missing labels are made here with the same call as run_ref_guided.sh (step 1, no training), which
#     also writes the alignment and accuracy reports to read before training.
ITERS=2000
for s in 0 1 2 3 4; do
  labels=~/datasets/pseudo/weather_fda_s${s}_ref
  [ -f "$labels/meta.json" ] || python -u ref_guided.py --run "runs/weather_fda_s$s"       --base ~/datasets/pseudo/weather_fda_s$s --out "$labels" --filled-out "${labels}_filled" || exit 1
  run "st_ref_unseen_s$s" --weather fog night rain snow fda --pseudo "$labels" --pseudo-unseen --seed "$s"
done
# 13. Control for section 10: st_unseen with the pseudo-label loss switched off, so the ACDC crops only pass
#     through the network (BatchNorm batch statistics) while the weights learn from Cityscapes alone.
for s in 0 1 2 3 4; do
  run "mix_nolabel_s$s" --weather fog night rain snow fda --pseudo ~/datasets/pseudo/weather_fda_s$s --pseudo-unseen       --pseudo-weight 0 --seed "$s"
done
# 14. weather_fda with the mean colour only (FDA beta 0, as fda_mean): at full size fda_mean beats fda by +3.3.
for s in 0 1 2 3 4; do
  run "weather_mean_s$s" --weather fog night rain snow fda --fda-targets acdc:train --fda-beta 0 0 --seed "$s"
done
# 15. Examiner feedback (12-16): weight night more in self-training. As st_unseen, with night drawn twice as
#     often on the target side (pseudo-labelled ACDC night images) or on the source side (synthetic night
#     and night FDA targets).
for s in 0 1 2 3 4; do
  labels=~/datasets/pseudo/weather_fda_s$s
  run "st_night_tgt_s$s" --weather fog night rain snow fda --pseudo "$labels" --pseudo-unseen \
    --night-weight-target 2 --seed "$s"
  run "st_night_src_s$s" --weather fog night rain snow fda --pseudo "$labels" --pseudo-unseen \
    --night-weight-source 2 --seed "$s"
done
# 16. Examiner feedback (12-16): a Transformer of similar size through the same ladder. SegFormer-B0 from
#     NVIDIA's Cityscapes weights, with its own optimizer recipe (AdamW 6e-5, decoder 10x).
SEG="--model segformer_b0 --optim adamw --lr 6e-5 --weight-decay 0.01 --head-lr-mult 10"
for s in 0 1 2 3 4; do
  run "segb0_plain_s$s" $SEG --weather none --seed "$s"
  run "segb0_weather_fda_s$s" $SEG --weather fog night rain snow fda --seed "$s"
done
for s in 0 1 2 3 4; do
  labels=~/datasets/pseudo/segb0_weather_fda_s$s
  [ -f "$labels/meta.json" ] || python -u pseudo_labels.py --run "runs/segb0_weather_fda_s$s" --out "$labels" || exit 1
  run "segb0_st_unseen_s$s" $SEG --weather fog night rain snow fda --pseudo "$labels" --pseudo-unseen --seed "$s"
done
# 17. Second ACDC test-server submission (12-16, after the defense; EXPERIMENT_LOG): the SegFormer-B0
#     counterpart of st_all_s0, with the pseudo-labels of segb0_weather_fda_s0 on all 1600 ACDC train
#     images. Like st_all it trains on drives that ACDC val shares; run_submission_segb0.sh uses it.
run "segb0_st_all_s0" $SEG --weather fog night rain snow fda --pseudo ~/datasets/pseudo/segb0_weather_fda_s0 --seed 0
echo "== batch finished $(date '+%F %T')"

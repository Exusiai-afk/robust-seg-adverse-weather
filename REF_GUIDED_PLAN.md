# Draft log entry — Reference-guided pseudo-labels

Draft by Qingyuan for `EXPERIMENT_LOG.md`. Nothing here has been run on real data yet: the
code passes `check_ref_guided.py` on generated images only. Move this into the log, with the
date of the run, once Minghao agrees with the setup.

Scripts: `ref_guided.py`, `check_ref_guided.py`, then `score_pseudo.py` and `train.py --pseudo` unchanged.

**Question.** Self-training gained +2.1 overall but only +0.4 at night, where the pseudo-labels are
the least accurate (83.1% against 94–97%). The teacher is better on ACDC's clear-weather photo of
the same place. Does filling ignored night pixels from that photo help the student at night?

**Setup, to fix before running.**

- Teacher and base pseudo-labels: `weather_fda_s{0..4}` and `~/datasets/pseudo/weather_fda_s{0..4}`,
  exactly those of `st_unseen`. Pixels that already have a pseudo-label are never changed.
- Alignment: one homography per image pair (SIFT, ratio test 0.75, RANSAC at 3 px, at least 20
  inliers, no keypoints in the bottom 15% of the image). A pair that fails keeps its base labels.
- Filling: only road, building, vegetation and sky; the reference confidence must pass the same
  per-class threshold as the base labels (from their `meta.json`), so no new threshold exists.
- Mode `guard`: no filling where the teacher's own class for the adverse pixel is a moving class.
  **The mode is fixed here, not chosen from `score_pseudo.py`**: that script reads ACDC train
  labels, so choosing with it would be tuning on target labels. `fill` and `agree` are reported
  as descriptive variants on pseudo-label quality only, unless we agree to train them too.
- Student: as `st_unseen` (same steps, batches, augmentation, seeds 0–4), with `--pseudo` pointing
  at the filled labels. Name: `st_ref_unseen_s{0..4}`.

Open points to check on the real data before fixing the above:

- [ ] Do image and reference have the same size in `~/datasets/prepared`? (`ref_guided.py` asserts it.)
- [ ] Is 15% the right height for the bonnet in ACDC frames? Look at a few images.
- [ ] How many night pairs reach 20 inliers? If very few do, the method cannot matter at night,
      and that is itself the result. `meta.json` reports it per condition.

**Step 1, no training (minutes).** Run `ref_guided.py` with `--filled-out` for each seed, then
`score_pseudo.py` on the base, filled and filled-only folders. Report per condition: pairs aligned,
coverage before and after, accuracy of the filled pixels alone.

**Step 2, training.** Five students, about the cost of `st_unseen`.

**How we will read it, to fix before training.** Primary test: `st_ref_unseen` − `st_unseen` on ACDC
val night, half size, paired over the 5 seeds, α = 0.05. Night is primary because it is what the idea
is aimed at; all conditions together is reported next to it.

| Result | Reading |
| --- | --- |
| Night gain with p < 0.05 | Reference guidance helps where pseudo-labels are weakest |
| p ≥ 0.05 | No measurable gain from homography-level reference guidance |
| Night loss with p < 0.05 | Misaligned reference labels hurt |

Everything else is descriptive: the other conditions, full size, Foggy Driving, BDD100K night
(no reference photos exist there, so a gain would have to come through the student), Cityscapes val.

**Known limits, for the report.**

- A homography is exact only for a flat scene or a camera that turns without moving. The two photos
  were taken from nearby but different positions, so close objects are misaligned.
- Sky and road are the classes the teacher already labels best; the filled pixels may be easy ones.
- Vegetation changes between seasons, and snow covers road and terrain.

```bash
for s in 0 1 2 3 4; do
  python ref_guided.py --run runs/weather_fda_s$s --base ~/datasets/pseudo/weather_fda_s$s \
      --out ~/datasets/pseudo/weather_fda_s${s}_ref --filled-out ~/datasets/pseudo/weather_fda_s${s}_ref_filled
done
python score_pseudo.py ~/datasets/pseudo/weather_fda_s*_ref --out results/pseudo_quality_ref.json
python score_pseudo.py ~/datasets/pseudo/weather_fda_s*_ref_filled --out results/pseudo_quality_ref_filled.json
# then, in run_experiments.sh:
#   run "st_ref_unseen_s$s" --weather fog night rain snow fda --pseudo ~/datasets/pseudo/weather_fda_s${s}_ref --pseudo-unseen --seed "$s"
```

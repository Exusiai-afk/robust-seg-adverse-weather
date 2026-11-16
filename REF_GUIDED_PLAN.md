# Draft log entry — Reference-guided pseudo-labels

Draft by Qingyuan for `EXPERIMENT_LOG.md`. Nothing here has been run on real data yet: the
code passes `check_ref_guided.py` on generated images only. Move this into the log, with the
date of the run, once Minghao agrees with the setup.

Scripts: `ref_guided.py`, `align_report.py`, `ref_report.py`, `compare_runs.py`, with `score_pseudo.py` and
`train.py --pseudo` unchanged. Runners: `run_ref_guided.sh` (step 1), section 12 of `run_experiments.sh` (step 2).
Checks on generated data: `check_ref_guided.py`, `check_ref_tools.py`.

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

Open points to check on the real data before fixing the above. `align_report.py` answers all three
from the images alone (CPU, no teacher, no label), so it runs first:

- [ ] Do image and reference have the same size in `~/datasets/prepared`? (`ref_guided.py` asserts it.)
      Column "same size".
- [ ] Is 15% the right height for the bonnet in ACDC frames? The yellow line in
      `results/ref_alignment.jpg` must sit above the bonnet in every row.
- [ ] How many night pairs reach 20 inliers? If very few do, the method cannot matter at night,
      and that is itself the result. Column "aligned"; "unseen drives" counts the images
      `st_ref_unseen` trains on.

The report also gives the spread of the inliers (share of the frame inside their convex hull). It is
descriptive only: a low spread means the homography was fitted to one part of the scene.

**Step 1, no training (minutes).** `bash run_ref_guided.sh`: the alignment report, `ref_guided.py` with
`--filled-out` for each seed, `score_pseudo.py` on the filled and filled-only folders, and
`ref_report.py`, which writes the table for the log to `results/ref_guided_step1.md`: per condition,
pairs aligned, coverage before and after, accuracy of the filled pixels alone.

**Step 2, training.** Five students, about the cost of `st_unseen`: `bash run_experiments.sh` (section 12
skips every seed whose filled labels do not exist yet). Then the test below:
`python compare_runs.py st_ref_unseen st_unseen --primary "ACDC night"`. On the finished runs this script
reproduces the paired p-values of the self-training entry (`st_unseen weather_fda`: +2.1, p 0.0012).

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
python check_ref_guided.py && python check_ref_tools.py
bash run_ref_guided.sh           # step 1: results/ref_alignment.jpg, results/ref_guided_step1.md
bash run_experiments.sh          # step 2: st_ref_unseen_s{0..4}
python compare_runs.py st_ref_unseen st_unseen --primary "ACDC night" --out results/ref_guided_test.md
python summarize_runs.py --out results/summary.md
```

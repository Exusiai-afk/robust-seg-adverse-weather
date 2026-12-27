# Experiment log

Running record of the setup, experiments and raw results for our Deep Learning project
(robust segmentation, Cityscapes → ACDC). Newest entry first; copy the template at the
bottom for each new entry. Numbers here are the source for the poster and the report.

## Environment

| Item | Value |
| --- | --- |
| Host | Windows 11 Pro 10.0.26200, WSL 2, Ubuntu 22.04.5 LTS (kernel 6.18.54.1-microsoft-standard-WSL2) |
| GPU | AMD Radeon RX 9070, 15.8 GiB (gfx1201) |
| ROCm | 7.2.1 (HIP 7.2.53211) |
| Python packages | Python 3.10.12, torch 2.9.1+rocm7.2.1, torchvision 0.24.0+rocm7.2.1, OpenCV 5.0.0 |
| venv | `~/venvs/rocm72`, shared with the master thesis: install nothing new into it |
| WSL resources | 15 GiB RAM visible (no `.wslconfig`), 20 CPU threads, 823 GB free on `/` |
| Cluster | VSC (wICE / Mindwell), 30 min per person per day |

Setup notes:

- Run `export HSA_ENABLE_DXG_DETECTION=1` before Python; without it
  `torch.cuda.is_available()` is `False` under WSL.
- Keep datasets on the WSL file system (`~/datasets`), not on `/mnt/e`: reads across the
  Windows boundary are slow.
- MIOpen tunes kernels the first time it sees an input shape (13 s to 28 min observed below)
  and caches the result in `~/.config/miopen/`. Keep batch size and crop size fixed.

---

## 2026-12-27 — Review of the report against the raw logs: corrections

Scripts: `leaderboard_rank.py` (fixed), `evaluate_sliding.py` and `prediction_figure.py` (new). No training.

Every number, reference and claim of the report of 12-21 was checked again. All training and validation values
in its four tables are right. These points were wrong and are corrected in the report and here:

- **Leaderboard rank.** The page's "unsupervised" filter also shows entries whose training data is blank. There
  are four (59.19, 59.14, 53.24, 53.24), all above us, and `leaderboard_rank.py` had left them out. Correct:
  40.17 is **60th of 72** (not 56th of 68) and 42.10 is **59th of 72** (not 55th of 68). The overall ranks,
  156th and 155th of 169, do not change.
- **ACDC baselines.** The ACDC paper tests 18 models without ACDC labels, not twelve; six were uploaded in March
  2021 (DANet, SFSU, CMAda, DMAda, MGCDA, GCMA). 40.17 is above ten of them and below eight.
- **Night weighting.** "Only the source side helps" compared a significant with a non-significant result. Source
  minus target side, night, full size: +0.25, paired p 0.44 (+0.02, p 0.95 at half size). The two arms do not
  differ measurably.
- **Colour jitter** had been left out of the report. Full size: 31.27 (3 seeds) against 31.48 for synthetic
  weather (5 seeds), Welch p 0.82; half size 36.97 against 37.12, p 0.81. At full size only night differs
  measurably (11.52 against 14.67, p 0.005).
- **SegFormer.** "Untrained weights" are the Cityscapes checkpoint. The optimiser settings are SegFormer's, but
  its released configuration also has a 1500-step warm-up, decay power 1.0 and no weight decay on normalisation
  layers; ours has no warm-up, decay power 0.9 and weight decay on all layers. Seconds per step: 0.31 against 0.21 for the CNN in plain fine-tuning, 0.33
  against 0.23 in self-training.
- **Alignment gate** (entry of 11-16 below). 20 inliers alone pass 699 pairs, 83 at night. The 684 and 79
  come from the full gate, which also asks for a plausible homography (`_sane` in `ref_guided.py`).
- **Night mIoU and "bus".** ACDC val night has no bus pixels, so false bus predictions give an IoU of 0 that
  counts. Without this class the student's night score is 20.98 instead of 19.88. The ranking of the arms is
  the same.

**New file for an old number.** 76.19 for SegFormer-B0 with sliding windows (entry of 12-16) had no script or
result file. `evaluate_sliding.py` gives 76.1903 on 500 images:
`results/segformer_b0_source_cityscapes_val_sliding.json`.

---

## 2026-12-16 — A second ACDC test-server submission: SegFormer-B0 `segb0_st_all_s0` scores 42.10 (CNN 40.17)

Run on: local RX 9070, fp32. Scripts: `run_experiments.sh` section 17, `run_submission_segb0.sh`,
`evaluate_runs.py`, `predict_test.py` (now reads the model from the run's `args.json`), `export_weights.py`.
Files: `~/datasets/submission/segb0_st_all_s0_full.{zip,json}`, `segb0_st_all_s0_last_weights.pth`, copied
to `LAB/final/submission/`.

**Why.** The Transformer control (entry below) is measured on ACDC val. Decided by the team on 12-16, after
the defense: submit its self-trained model to the test server as well, so that both architectures have one
score on the only labels nobody has looked at. On 11-18 the coach answered "one submission is enough" to a
question about the drives shared by ACDC train and test (entry of 11-18), before the Transformer was asked
for. The server allows one semantic-segmentation submission per 48 h and six per 30 days; ours was 11-19.

**What is submitted, fixed before any full-size SegFormer score and before the run exists.**
`segb0_st_all_s0`, `last.pth`: the SegFormer counterpart of the submitted `st_all_s0`. Same seed (0), same
rule as `st_all`: the pseudo-labels of its own teacher (`segb0_weather_fda_s0`, already written for all 1600
ACDC train images) without the unseen-drive filter, the SegFormer recipe of section 16, 2000 steps. Input
full-size ACDC test images, the same copy as on 11-19; form settings as on 11-19 (Semantic Segmentation,
task "all adverse", none of the "Data used for training" boxes ticked). It is not chosen among seeds, and it
is submitted whatever its val score.

**Checks before uploading,** as on 11-19: `predict_test.py --split val --score` must reproduce the full-size
val scores of `segb0_st_all_s0` exactly; the zip holds 2000 PNGs named as the raw test files, 1080×1920,
classes 0–18, under 200 MB; the weights file equals `last.pth`'s `model_state` tensor by tensor.

**How we will read it, fixed before the score.** One pair, one seed each: 40.17 (CNN) and the SegFormer
score, both "all adverse". Descriptive only; no test. The evidence for the Transformer stays the 5-seed
comparison on ACDC val at full size. The rank is counted as in the entry below, against the same 12-16
snapshot of the leaderboard. A difference between the two test scores is read as "Transformer with its own
Cityscapes weights and recipe" against "CNN", not as an effect of the architecture alone.

**Files ready, 12-16 23:54** (`runs/submission_segb0_2026-12-16.log`). `segb0_st_all_s0` trained 23:15–23:38
with 2975 Cityscapes crops plus 1600 pseudo-labelled ACDC crops, as `st_all_s0`. Checks:

- `predict_test.py --split val --score` reproduces the full-size val scores of `evaluate_runs.py` to the
  second decimal: all 42.48, fog 56.73, night 18.89, rain 48.48, snow 45.72 (`st_all_s0`: 38.49).
- `check_submission.py`: 2000 PNGs inside `labelTrainIds/`, names identical to the raw test files, each
  1080×1920 uint8 with classes 0–18, every class predicted somewhere, 55.7 MB (limit 200 MB). 73.3% of test
  pixels equal those of the 11-19 CNN submission.
- `export_weights.py`: `segb0_st_all_s0_last_weights.pth`, 208 tensors (3,719,539 weights), 15.0 MB, equal to
  `last.pth`'s `model_state` tensor by tensor; loads strictly into `segformer_b0`.
- sha256: zip `73476679…6dc517530`, weights `1ef9fb8d…b15f15e49`.

**First upload, 2026-12-17 00:17 (by the user): not a SegFormer score.** The server lists it as
"SegFormer-B0 self-training", task All Adverse Conditions, supervision unsupervised, model file
`segb0_st_all_s0_last_weights.pth` (correct). Its result is 40.17, and all 19 class IoUs equal those of the
11-19 CNN submission to the second decimal (road 76.69 … rider 18.47, read from both result pages 12-17). The
two prediction sets agree on only 73.3% of test pixels, so identical scores mean the results zip uploaded was
almost certainly the CNN's `st_all_s0_full.zip` (same folder, similar name), not `segb0_st_all_s0_full.zip`.
This entry is therefore not a test score of SegFormer, and it is not to be submitted to the public benchmark.
To avoid the mix-up, the two SegFormer files are also in `LAB/final/submission/segformer_upload/` alone.
The server allows one upload per 48 h: the next is possible from 2026-12-19 00:17.

**Second upload, 2026-12-21 11:36: the SegFormer score.** Uploaded by Claude in the user's logged-in browser, at
the user's request. The browser tool takes at most 10 MB per call, so both files went into the page in 7 MB
pieces and were joined there; their sha256 in the page equalled the values above before the form was sent.
Form as planned; name "SegFormer-B0 self-training (correct zip)". The server lists it as unsupervised, private.

**Test score (read from the server on 2026-12-21): 42.10 mIoU on all adverse conditions** (2000 images),
against 40.17 for the CNN's `st_all_s0`: +1.93. On ACDC val the same two models score 42.48 and 38.49.

| Class | CNN | SegFormer | Difference |
| --- | --- | --- | --- |
| sky | 39.51 | 61.62 | +22.11 |
| building | 46.98 | 69.08 | +22.10 |
| motorcycle | 19.98 | 25.83 | +5.85 |
| traffic sign | 40.63 | 45.68 | +5.05 |
| bicycle | 34.48 | 39.47 | +4.99 |
| traffic light | 41.19 | 45.78 | +4.59 |
| pole | 35.12 | 38.01 | +2.89 |
| rider | 18.47 | 20.42 | +1.95 |
| wall | 20.65 | 21.39 | +0.74 |
| train | 44.91 | 44.79 | −0.12 |
| car | 69.47 | 68.39 | −1.08 |
| person | 46.21 | 44.70 | −1.51 |
| bus | 24.06 | 22.49 | −1.57 |
| fence | 22.56 | 20.70 | −1.86 |
| terrain | 43.74 | 41.35 | −2.39 |
| sidewalk | 36.63 | 33.32 | −3.31 |
| truck | 30.84 | 26.73 | −4.11 |
| vegetation | 71.06 | 65.96 | −5.10 |
| road | 76.69 | 64.19 | −12.50 |

**Rank** against the 12-16 snapshot (`results/acdc_leaderboard_segformer.md`): 59th of 72 unsupervised entries
(corrected 12-27, first written as 55th of 68), 155th of 169 overall, one place above 40.17 in both groups.

**Reading, descriptive (one pair, one seed each).** SegFormer is ahead on test, as on val. The lead comes from two
classes, building and sky; over the other 17 classes it is 0.44 lower on average, and it trails on 10 of 19, most on
road. The per-class table was looked at after the score and was not planned. The server gives no score per condition.

---

## 2026-12-16 — Where the test score 40.17 ranks on the public ACDC leaderboard

Scripts: `leaderboard_rank.py`. Files: `results/acdc_leaderboard_semseg_2026-12-16.json` (snapshot),
`results/acdc_leaderboard.md`.

**Why.** At the poster defense (12-16) an examiner asked us to put the rank of the test score in the report.

**How.** The benchmark page draws its tables from `GET /api/submissions/semSeg` on acdc.vision.ee.ethz.ch
(public, no login), read 12-16; newest entry 2026-11-24. It lists 555 public submissions, 168 of them
evaluated under task "all adverse" with an overall mIoU. Our submission is private, so it is not in the list:
the rank is where 40.17 would enter, counting entries strictly above it. Our submission is stored as training
data "unsupervised" (entry of 11-19), so the fair group is what the page's "unsupervised" filter shows: 67
entries with exactly that training data and 4 that left it blank (corrected 12-27; the 4 were missing at first).
Entries are submissions, not methods: some methods appear several times.

**Result.**

| Group | Entries | Above 40.17 | Rank |
| --- | --- | --- | --- |
| All "all adverse" entries | 168 | 155 | 156 of 169 |
| Unsupervised only (our category) | 71 | 59 | 60 of 72 |

Neighbours among the unsupervised entries: DeepLabV3+ Xception-71, Cityscapes only, 41.65 (above); CLAN 39.04
and DeepLabv2 Cityscapes only 37.97 (below). Of the 18 models that the ACDC paper tests without ACDC labels
(uploaded 2021-02-10, 03-05 and 03-16; corrected 12-27, the six of March were missing at first), 40.17 is above
ten: ADVENT 32.68, AdaptSegNet 33.35, CRST 32.75, BDL 37.71, CLAN 39.04, among others. It is below eight, among
them GCMA (53.43), FDA with self-training and ensembling (45.74), RefineNet (43.67) and DeepLabV3+ Xception-71
(41.65). Published Transformer methods score far higher: DAFormer 55.36,
HRDA 67.96, and Rein or VLTSeg (foundation-model backbones) about 77–78. For the report: our model has 5.2 M
parameters and trains in minutes; the comparison shows where a compact CNN with this recipe stands, not a
competitive entry.

---

## 2026-12-16 — Transformer baseline: SegFormer-B0 through the same ladder, +5.0 at full size, level with its untrained weights

Run on: local RX 9070, fp32. Scripts: `segformer.py`, `convert_segformer_checkpoint.py`, `models.py`,
`train.py --model segformer_b0 --optim adamw --head-lr-mult`, `pseudo_labels.py`, `evaluate_runs.py`,
`compare_sizes.py`, `run_experiments.sh` section 16. Results: `runs/segb0_*`.

**Question.** At the poster defense (12-16) an examiner asked for a simple Transformer control. Does the
ladder (plain fine-tuning → synthetic weather + FDA → self-training) carry over to a Transformer of the same
size, and where does it end compared with the CNN?

**Model, checked before any run.**

- SegFormer-B0 (Xie et al., NeurIPS 2021): MiT-B0 encoder (four stages of self-attention with reduced keys
  and values, Mix-FFN) and an all-MLP decoder. 3.72 M parameters, against 5.23 M for VainF's DeepLabV3+.
- Weights: NVIDIA's Cityscapes checkpoint `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (Hugging Face,
  `pytorch_model.bin`, 14,957,601 bytes, sha256 `027ed78d…3194c`, downloaded 12-16 with the user's approval).
  Same 19 classes in the same order (checked from its `config.json`).
- Written in plain PyTorch (`segformer.py`, about 150 lines, computation as in Hugging Face's
  `modeling_segformer.py`), because the shared venv gets no new packages. Parameter names are those of the
  checkpoint, which loads strictly (208 tensors). The decoder's 1/4-size output is upsampled bilinearly to
  the input size, as VainF's is.
- Attention is written out (matmul, softmax, matmul), with queries in chunks at large inputs (exact; equal to
  `F.scaled_dot_product_attention` within 2e-15 in float64). The first 200-step check used
  `F.scaled_dot_product_attention`, which on the RX 9070 picks AOTriton's efficient attention: the loss was
  NaN at step 6, in the backward pass. Written out, the same check trains normally: loss 0.33 → 0.22, 0.31 s
  per step (CNN self-training 0.22 s), Cityscapes val 69.4 after 200 steps (69.9 before). The Cityscapes
  scores below are the same with either attention.
- Check against the published score, Cityscapes val, full 2048×1024 input, sliding 1024×1024 windows with
  stride 768 (the SegFormer test setting): **76.19**, published 76.2. Whole image: 74.4 at full size
  (`results/segformer_b0_source_cityscapes_val_fullres.json`), 69.9 at half size
  (`results/segformer_b0_source_cityscapes_val.json`). VainF: 72.1 and 66.0.

**Setup, fixed before training.**

- Everything as for the CNN: prepared data at half size, 512 px crops, batch 8 (4 + 4 in self-training),
  2000 steps, the same augmentations, pseudo-label rule and seeds 0–4. Starts from the Cityscapes weights
  above; the student restarts from them too.
- Optimizer: SegFormer's own recipe, not ours: AdamW, lr 6e-5, betas (0.9, 0.999), weight decay 0.01, decoder
  at 10× the learning rate, our poly decay (power 0.9), no warm-up. SGD at 0.002 was chosen for the CNN.
  Not tuned: one 200-step check on Cityscapes val only (`runs/sanity_segb0`), to see that it trains.
- Runs: `segb0_source` (no training, evaluation only), `segb0_plain_s{0..4}` (`--weather none`),
  `segb0_weather_fda_s{0..4}` (fog, night, rain, snow, FDA), pseudo-labels from each of these teachers in
  `~/datasets/pseudo/segb0_weather_fda_s{0..4}`, `segb0_st_unseen_s{0..4}` (`--pseudo-unseen`).
- Evaluation as for every run: final checkpoint; ACDC val at half size during training, at full size
  afterwards.

**How we will read it, fixed before training.** One planned test: ACDC val, all conditions, full size,
`segb0_st_unseen` − `segb0_plain`, Welch over 5 seeds, α = 0.05.

| Result | Reading |
| --- | --- |
| > 0 with p < 0.05 | The adaptation recipe also helps a Transformer of the same size. |
| p ≥ 0.05 | No measurable gain for the Transformer: the recipe's gain may be specific to the CNN. |
| < 0 with p < 0.05 | The recipe hurts the Transformer. |

Everything else is descriptive: each rung against the rung below, per condition and at half size, and each
rung against the CNN's. The CNN–Transformer comparison is not a controlled test of the architecture: the two
also differ in their Cityscapes training and optimizer. We report it as "a Transformer of similar size with
its own standard recipe", together with the time per step.

**Result (batch `runs/batch_2026-12-16_feedback.log`, read 12-16).** The recipe helps the Transformer too:
**`segb0_st_unseen` − `segb0_plain` = +5.04 at full size (Welch, p 0.00079)**, the first row of the table.
Two descriptive findings qualify it. First, at full size the adapted SegFormer (40.9) only gets back to the
untrained Cityscapes weights (41.1): fine-tuning on our half-size data first costs 5.3. Second, SegFormer is
ahead of the CNN at every rung, by less at each step: +6.1, +2.1, +1.7 (p 0.062), and not at all at night.

ACDC val all, full size, per seed:

| Run | s0 | s1 | s2 | s3 | s4 | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| `segb0_plain` | 35.7 | 36.1 | 36.2 | 35.9 | 35.4 | 35.8 |
| `segb0_weather_fda` | 38.7 | 38.2 | 37.0 | 37.2 | 37.0 | 37.6 |
| `segb0_st_unseen` | 43.1 | 40.9 | 39.5 | 40.5 | 40.4 | 40.9 |

Means (5 seeds; `source` rows are one model without training), full size unless the column says half:

| Run | ACDC all | fog | night | rain | snow | ACDC all, half | Cityscapes val | Foggy Driving | BDD night |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `source` (CNN) | 30.3 | 42.9 | 11.5 | 36.8 | 28.7 | 33.4 | 66.0 | 37.7 | 6.5 |
| `plain` | 29.7 | 41.0 | 10.8 | 37.2 | 29.1 | 35.6 | 68.9 | 35.2 | 10.4 |
| `weather_fda` | 35.6 | 46.3 | 19.0 | 41.0 | 37.2 | 42.4 | 66.8 | 40.1 | 18.2 |
| `st_unseen` | 39.2 | 51.2 | 19.9 | 45.2 | 41.8 | 44.5 | 66.7 | 42.1 | 18.6 |
| `segb0_source` | 41.1 | 57.7 | 15.7 | 47.6 | 44.5 | 44.6 | 69.9 | 43.0 | 13.7 |
| `segb0_plain` | 35.8 | 47.3 | 13.8 | 42.8 | 40.7 | 42.9 | 70.5 | 39.6 | 12.9 |
| `segb0_weather_fda` | 37.6 | 47.6 | 19.0 | 42.9 | 39.7 | 46.6 | 69.8 | 40.4 | 17.4 |
| `segb0_st_unseen` | 40.9 | 52.6 | 19.5 | 47.1 | 43.9 | 47.3 | 69.5 | 42.4 | 17.0 |

Each rung, full size (`results/half_vs_full.md`, per condition there):

| Step | SegFormer-B0 | CNN |
| --- | --- | --- |
| weather + FDA − plain | +1.80 (Welch, p 0.0046); night +5.16, fog/rain/snow +0.3/+0.1/−1.0 | +5.9 |
| self-training − weather + FDA | +3.25 (paired, p 0.00065, 5/5); night +0.59 (p 0.11) | +3.61 (p 0.00039, 5/5); night +0.89 |
| whole recipe: self-training − plain | +5.04 (p 0.00079) | +9.5 |
| half size, whole recipe | +4.33 (p 0.00015) | +8.9 |

SegFormer − CNN, Welch: plain +6.11 (p < 0.0001), weather + FDA +2.06 (p 0.0019), self-training +1.69
(p 0.062). At night: +3.03, −0.03, −0.34 (p 0.49).

- **Size.** Fine-tuning on half-size data moves both models toward half size: against their untrained
  weights, `plain` is +2.2 at half size and −0.6 at full size for the CNN, −1.7 and −5.3 for SegFormer. Why
  SegFormer loses more is not tested; candidates are the half-size training data (its weights were trained on
  1024 px crops of full-size images), its untuned optimizer recipe, or forgetting its longer Cityscapes
  training. At half size the whole recipe ends 2.7 above the untrained weights (47.3 against 44.6).
- **Night.** The synthetic weather and FDA give SegFormer the same night gain as the CNN (+5.2 against
  +8.2 from a lower start), then both stop near 19.5–19.9. The untrained SegFormer is better at night than
  the untrained CNN (15.7 against 11.5), but after adaptation the two are level.
- **Cost.** 0.31 s per step (0.33 in self-training) against 0.22 for the CNN; with the evaluation every 500
  steps (about 3 min each against 45 s) a SegFormer run took 22.6 min against 10.8 min.

**Reading.** As planned: the adaptation recipe also helps a Transformer of the same size (+5.0, p < 0.001).
Descriptively, the stronger starting point matters more than the adaptation for the Transformer at full
size: its untrained weights (41.1) already beat our best adapted CNN (39.2), and our half-size recipe first
loses ground before it wins it back. The comparison is not a controlled test of the architecture (different
Cityscapes training and optimizer, see above). The test-server score of `segb0_st_all_s0` is in the entry
above.

---

## 2026-12-16 — Night weighted more in self-training: +0.6 at night from the source side, no gain from the target side

Run on: local RX 9070, fp32. Scripts: `train.py --night-weight-target / --night-weight-source`,
`weather.py` (weighted draws), `evaluate_runs.py`, `compare_sizes.py`, `run_experiments.sh` section 15.
Results: `runs/st_night_{tgt,src}_s{0..4}`.

**Question.** At the poster defense (12-16) an examiner suggested weighting night more, as the poster's
future work implied: night is the weakest condition (`st_unseen` 19.9 at full size, against 41.8–51.2 for
the others). Does night gain if the student sees more of it, and from which side?

What we know already: the pseudo-labels are worst at night (83.1% correct against 94–97%; entry of 11-06),
and the pseudo-label loss adds only +0.4 at night (`st_unseen` − `mix_nolabel`, p 0.37). So more night
pseudo-labels could also mean more wrong labels. Source crops styled as night keep exact labels.

**Setup, fixed before training.** Exactly `st_unseen` (VainF's weights, 2000 steps, the same teachers'
pseudo-labels `~/datasets/pseudo/weather_fda_s{0..4}`, recordings of ACDC val left out, seeds 0–4), plus one
change each:

| Run | Change | Night share |
| --- | --- | --- |
| `st_night_tgt` | `--night-weight-target 2`: each ACDC night image is listed twice per pass over the 936 pseudo-labelled images | target crops: 307/936 = 32.8% → 614/1243 = 49.4% |
| `st_night_src` | `--night-weight-source 2`: synthetic night has weight 2 among the five effects, and ACDC night images weight 2 among the FDA targets | synthetic night 10% → 16.7% of source crops (the other effects 10% → 8.3% each); night FDA targets 25% → 40%; night-styled source crops 12.5% → 20% |

With weights, effects and FDA targets are drawn with `rng.choice` instead of `rng.integers`, so the random
stream differs from `st_unseen` even at the same seed. Pairing by seed pairs the teacher (its labels), not
the random stream. Checked in `check_train.py`: night drawn 40% of the time at weight 2 of 5; the target list
holds night k times. A 100-step check with both weights at 2, Cityscapes val only (`runs/sanity_night`):
night drawn 37 and 38 times per 50 steps against 15–23 for each other effect, 0.22 s per step as `st_unseen`.

**How we will read it, fixed before training.** ACDC night, full size. Two tests, each arm − `st_unseen`,
paired over the 5 seeds, α = 0.025 each.

| Result | Reading |
| --- | --- |
| > 0 with p < 0.025 | Weighting night on that side helps night. Report the cost on the other conditions and overall. |
| p ≥ 0.025 | No measurable night gain from that weighting at this scale. |
| < 0 with p < 0.025 | It hurts night. |

Descriptive only: all conditions at full size, the other three conditions, half size, BDD100K night,
Cityscapes val, and `st_night_tgt` against `st_night_src`.

**Result (batch `runs/batch_2026-12-16_feedback.log`, read 12-16).** Source side: a small night gain,
**+0.62 at full size (paired, p 0.010, 5/5 seeds)**, the first row of the table. Target side: no measurable
gain, +0.37 (p 0.30, 3/5 seeds). Neither arm costs anything measurable on the other conditions.

ACDC val night, full size, per seed:

| Run | s0 | s1 | s2 | s3 | s4 | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| `st_unseen` | 19.6 | 19.7 | 20.8 | 19.9 | 19.4 | 19.9 |
| `st_night_tgt` | 19.9 | 21.0 | 20.4 | 19.7 | 20.2 | 20.2 |
| `st_night_src` | 20.2 | 20.2 | 21.3 | 20.2 | 20.5 | 20.5 |

Descriptive, means over 5 seeds (`results/summary.md`, `results/half_vs_full.md`):

| Run | ACDC all | fog | night | rain | snow | ACDC all, half | night, half | BDD night | Cityscapes val | Foggy Driving |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `st_unseen` | 39.2 | 51.2 | 19.9 | 45.2 | 41.8 | 44.5 | 23.5 | 18.6 | 66.7 | 42.1 |
| `st_night_tgt` | 39.3 | 50.8 | 20.2 | 45.4 | 42.2 | 44.7 | 23.8 | 18.3 | 66.7 | 41.8 |
| `st_night_src` | 39.4 | 51.1 | 20.5 | 45.4 | 41.5 | 44.3 | 23.8 | 18.6 | 66.6 | 42.4 |

- Against `st_unseen` at full size, paired: all +0.13 (p 0.69) and +0.21 (p 0.35); fog −0.39 and −0.12; rain
  +0.20 and +0.23; snow +0.43 and −0.33 (target and source side; every p ≥ 0.31).
- At half size the night gain is +0.25 (p 0.37) and +0.27 (p 0.17). BDD100K night and Cityscapes val do not
  move. Target against source side, night at full size: −0.25 (p 0.44).

**Reading.** Showing the student more night helps a little when the extra night is styled source crops,
whose labels are exact, and not measurably when it is more ACDC night images with their pseudo-labels.
That fits with what was known (night pseudo-labels 83.1% correct, pseudo-label loss +0.4 at night) but this
run does not test it. The gain is small: 0.6 of the 9.1 points that the whole ladder adds at night
(10.8 → 19.9), and night stays far behind the other conditions (20.5 against 41.5–51.1). Weighting decides
how often night is seen; at this scale what limits night is the quality of its pseudo-labels.

---

## 2026-11-22 — Synthetic weather with the mean colour instead of the full FDA swap

Run on: local RX 9070, fp32. Scripts: `run_experiments.sh` section 14, `train.py --fda-beta 0 0`,
`evaluate_runs.py`, `compare_sizes.py`. Results: `runs/weather_mean_s{0..4}`, console output in
`runs/batch_2026-11-22_weather_mean.log`. The half-size Foggy Driving evaluation after training also
filled that one column for `mix_nolabel` and `st_ref_unseen`, which lacked it (one line appended to each
log; nothing else in them changed).

**Question.** At full size the mean colour alone (`fda_mean`, 35.2) beats the full FDA swap (`fda`, 31.9)
by +3.3, and synthetic weather adds +3.7 on top of the full swap (`weather_fda`, 35.6; entry of 11-19).
Does the mean colour also beat the full swap when synthetic weather is there? This is the open item of
11-06 ("check whether synthetic weather plus mean colour matches `weather_fda`, which is simpler to
explain"), and the last experiment before the numbers are frozen for the poster.

**Setup, fixed before training.**

- `weather_mean_s{0..4}`: exactly `weather_fda` (VainF's weights, 2000 steps, fog, night, rain, snow and
  FDA with p = 0.5, ACDC train images as targets, the same seeds), with `--fda-beta 0 0`: FDA copies only
  the mean colour of the target image (the 1×1 low-frequency block), as in `fda_mean`.
- No self-training on top. The self-training rung of the ladder stays on the `weather_fda` teacher,
  whatever this shows.
- Evaluation as for every run: final checkpoint; ACDC val at half size during training, at full size
  afterwards (`evaluate_runs.py --sets acdc:val --data ~/datasets/prepared_acdc_full --suffix @full`).

**How we will read it, fixed before training.** ACDC val, all conditions, full size (the headline since
11-18): `weather_mean` − `weather_fda`, paired over the 5 seeds, α = 0.05.

| Result | Reading |
| --- | --- |
| > 0 with p < 0.05 | With synthetic weather too, the mean colour beats the full swap: the simplest version is the best one. A self-training teacher with the mean colour is untested. |
| < 0 with p < 0.05 | Once synthetic weather is there, the full swap is better; the advantage of the mean colour holds only on its own. |
| p ≥ 0.05 | No measurable difference: the mean colour does as well and is simpler to explain. |

Everything else is descriptive: the same difference at half size and per condition, and
`weather_mean` − `fda_mean` (Welch, 5 against 3 seeds), i.e. what synthetic weather adds on top of the
mean colour.

**Result.** With synthetic weather, the mean colour scores 34.5 at full size, 1.05 below the full swap
(paired p = 0.0043, lower on all 5 seeds). This is the second row: once synthetic weather is there, the
full swap is better; the advantage of the mean colour holds only on its own. The ladder and the self-training
teacher stay as they are (`weather_fda`).

mIoU (%), mean ± std over seeds, final checkpoint. Only the first row is a planned test; the rest is
descriptive. Paired tests over seeds 0–4; `fda_mean` has 3 seeds (Welch).

| Test set | `weather_fda` | `weather_mean` | `fda_mean` | `weather_mean` − `weather_fda` (p, seeds where `weather_mean` wins) | `weather_mean` − `fda_mean` (p) |
| --- | --- | --- | --- | --- | --- |
| **ACDC all, full size (primary)** | 35.6 ± 0.5 | 34.5 ± 0.4 | 35.2 ± 0.5 | −1.05 (0.0043, 0/5) | −0.65 (0.13) |
| ACDC fog, full | 46.3 ± 1.4 | 46.7 ± 0.9 | 47.9 ± 0.7 | +0.34 (0.28, 3/5) | −1.19 (0.10) |
| ACDC night, full | 19.0 ± 0.7 | 17.5 ± 0.6 | 16.4 ± 0.4 | −1.51 (0.00025, 0/5) | +1.07 (0.027) |
| ACDC rain, full | 41.0 ± 0.8 | 39.7 ± 0.7 | 42.7 ± 0.5 | −1.29 (0.035, 1/5) | −3.00 (0.0006) |
| ACDC snow, full | 37.2 ± 0.4 | 36.5 ± 0.7 | 34.9 ± 0.6 | −0.63 (0.041, 1/5) | +1.64 (0.013) |
| ACDC all, half size | 42.4 ± 0.7 | 41.4 ± 0.9 | 42.3 ± 0.2 | −0.96 (0.013, 0/5) | −0.84 (0.11) |
| Foggy Driving | 40.1 ± 0.8 | 39.3 ± 1.0 | 39.4 ± 0.4 | −0.81 (0.0068, 0/5) | −0.13 (0.81) |
| BDD100K night | 18.2 ± 0.4 | 17.2 ± 0.9 | 13.1 ± 1.3 | −1.07 (0.025, 0/5) | +4.08 (0.015) |
| BDD100K rain | 31.9 ± 0.6 | 30.8 ± 0.8 | 26.9 ± 0.8 | −1.11 (0.0003, 0/5) | +3.88 (0.0024) |
| BDD100K snow | 32.5 ± 0.6 | 32.0 ± 0.4 | 29.8 ± 0.3 | −0.51 (0.0061, 0/5) | +2.18 (0.0003) |
| Cityscapes val | 66.8 ± 0.3 | 66.9 ± 0.2 | 68.4 ± 0.1 | +0.05 (0.53, 3/5) | −1.47 (<0.0001) |

Per seed, ACDC all at full size: `weather_mean` 33.90, 34.47, 34.58, 34.68, 35.00; `weather_fda` 35.02,
35.79, 35.82, 35.03, 36.25.

What this shows, descriptively:

- The full swap is ahead of the mean colour by 0.5 to 1.5 points on every adverse test set once synthetic
  weather is in the mix, at both sizes. Fog is the only exception (a tie).
- On ACDC, full size, the three runs end close together: `weather_fda` 35.6, `fda_mean` 35.2,
  `weather_mean` 34.5. The +3.3 of the mean colour over the full swap and the +3.7 of synthetic weather
  over the full swap do not add up. Synthetic weather adds nothing measurable to the mean colour on ACDC
  (−0.65, p 0.13) or on Foggy Driving.
- On BDD100K, whose images are never FDA targets, synthetic weather adds +2 to +4 to the mean colour.
  The weather effects help where the colour of the target set is not copied.
- So the FDA paragraph of the report keeps its claim for FDA alone ("the simplest version is the best one at
  full size"), and adds: not once synthetic weather is used. Why the two do not add up is not tested.
- The open item of 11-06 (synthetic weather plus mean colour against `weather_fda`) is answered: it does not
  match it.

---

## 2026-11-19 — The one ACDC test-server submission, prepared at full size

Run on: local RX 9070, fp32. Scripts: `prepare_data.py`, `predict_test.py` (now records the input scale).
Files: `~/datasets/submission/st_all_s0_full.{zip,json}`, copied to `LAB/final/submission/`.

**What is submitted.** `st_all_s0`, `last.pth`, as planned on 11-06 ("one ACDC test-server submission with
`st_all`"). Input: full-size ACDC test images (`prepare_data.py --acdc ~/datasets/acdc --scale 1.0
--splits test --out ~/datasets/prepared_acdc_full`, JPEG 95 as for the full-size val numbers), so the test
score compares with the headline size. The half-size zip of 11-17 (`st_all_s0.zip`) was never uploaded and
is not to be uploaded: the coach allowed one submission.

**Checks before uploading.**

- The same script on ACDC val at full size reproduces the logged scores of `st_all_s0` exactly: all 38.49,
  fog 49.61, night 19.96, rain 43.62, snow 41.84. So names, encoding and input match the evaluation.
- The zip: 2000 PNGs inside `labelTrainIds/`, names identical to the 2000 raw test files
  (`<name>_rgb_anon.png`), each 1080×1920 uint8 with classes 0–18, 58 MB (limit 200 MB).
- 78% of pixels agree with the half-size predictions of the same model (100 images sampled).

**How we will read it, fixed before the score.** The test score is reported next to `st_all_s0` on ACDC
val at full size (38.49; 5-seed mean 39.5). It is the only number in the project that nobody looked at
before. A gap between the two is not attributed to the shared drives alone: val and test also differ in
drives and scenes, and 604 of the 2000 test images come from recordings in ACDC train (entry of 11-18).

**Uploaded 2026-11-19, 22:15 (21:15 UTC)**, through `acdc.vision.ee.ethz.ch/submit`, logged in as the user.
Form: challenge Semantic Segmentation, task "all adverse", none of the three "Data used for training" boxes
ticked (the page's rule for Cityscapes → ACDC adaptation; "Labels" is ticked by default and was unticked).
The server stores this as training data "unsupervised"; these three fields cannot be edited later. The
form also requires a model file: `st_all_s0_last_weights.pth` (21 MB), the `model_state` of `last.pth`
without the optimizer state, checked equal tensor by tensor. The server listed the submission as private,
not yet evaluated. The site allows one semantic-segmentation submission per 48 h and six per 30 days.

**Test score (read from the server on 2026-11-19): 40.17 mIoU on all adverse conditions** (2000 images).
The server marks the submission as evaluated, and its result holds only this overall score and the IoU
per class. A submission under task "all adverse" gives no score per condition: the fog, night, rain and
snow tables on the page are for submissions made under those tasks.

| | mIoU |
| --- | --- |
| ACDC test, server, `st_all_s0` | **40.17** |
| ACDC val, full size, `st_all_s0` | 38.49 |
| ACDC val, full size, `st_all`, 5 seeds | 39.5 ± 1.2 |
| ACDC val, half size, `st_all_s0` | 43.75 |

Reading, by the rule fixed above: the test score is 1.7 above the val score of the same model and 0.7
above the 5-seed val mean, inside one standard deviation of the seeds. So the val numbers at full size
were not optimistic. The gap is too small to need explaining, and it is not attributed to the shared drives.

IoU per class (val at both sizes from `runs/st_all_s0/log.jsonl`):

| Class | val half | val full | test | test − val full |
| --- | --- | --- | --- | --- |
| road | 80.1 | 77.0 | 76.7 | −0.3 |
| sidewalk | 39.4 | 36.8 | 36.6 | −0.1 |
| building | 67.4 | 44.0 | 47.0 | +2.9 |
| wall | 26.2 | 24.0 | 20.6 | −3.4 |
| fence | 24.5 | 17.2 | 22.6 | +5.3 |
| pole | 37.9 | 36.8 | 35.1 | −1.7 |
| traffic light | 57.2 | 49.2 | 41.2 | −8.0 |
| traffic sign | 42.2 | 41.0 | 40.6 | −0.4 |
| vegetation | 71.3 | 72.3 | 71.1 | −1.3 |
| terrain | 30.3 | 31.8 | 43.7 | +11.9 |
| sky | 78.9 | 48.0 | 39.5 | −8.5 |
| person | 41.3 | 45.0 | 46.2 | +1.2 |
| rider | 16.0 | 18.0 | 18.5 | +0.4 |
| car | 70.5 | 69.8 | 69.5 | −0.3 |
| truck | 46.3 | 25.3 | 30.8 | +5.5 |
| bus | 21.1 | 19.1 | 24.1 | +4.9 |
| train | 30.4 | 35.4 | 44.9 | +9.5 |
| motorcycle | 24.0 | 20.8 | 20.0 | −0.8 |
| bicycle | 26.3 | 19.8 | 34.5 | +14.7 |

What this shows, descriptively (one model, one submission):

- The frequent classes (road, sidewalk, vegetation, car, traffic sign) agree within 1.3 between val and
  test. The large differences are in rare classes (bicycle, terrain, train, truck), where 406 val images
  hold few pixels.
- Sky and building lose most from half to full size on val (−30.9 and −23.4). On test they are as low as
  on val at full size (sky 39.5, building 47.0). So that loss is not a quirk of the val images.
- Not shown: per-condition test scores; any comparison between methods on test (only one model was
  submitted).

---

## 2026-11-19 — Full size as the headline: the ladder holds, the FDA explanation changes

Run on: no training and no new evaluation. Script: `compare_sizes.py` (new). Results: `results/half_vs_full.md`.

**Question.** The coach asked for full-size ACDC as the headline number (entry below). Every test in this log
was fixed at half size. Do the conclusions hold at full size?

**Method.** Each planned comparison is repeated with the same test (Welch, or paired by seed) on the full-size
evaluations that every run already logged. The script reproduces the half-size values of this log (p 0.0071,
0.0012, 0.022, ...) and the full-size ones already reported (+6.29, p 0.0002; night −0.50, p 0.006). No test
was fixed at full size, so the full-size p-values are descriptive; the planned tests stay at half size and
are reported as such.

**Result: the ladder holds, and every planned test points the same way at full size.**

mIoU (%) on ACDC val, all conditions, mean of 5 seeds, final checkpoint. Brackets: gain over the row above.

| Step | Half size | Full size |
| --- | --- | --- |
| `plain` | 35.6 | 29.7 |
| + synthetic weather (`weather_fixed`, Welch) | 37.1 (+1.5, p 0.007) | 31.5 (+1.8, p 0.026) |
| + FDA (`weather_fda`, Welch) | 42.4 (+5.3, p < 0.0001) | 35.6 (+4.1, p 0.0003) |
| + self-training (`st_unseen`, paired) | 44.5 (+2.1, p 0.0012) | 39.2 (+3.6, p 0.0004) |
| Night only, `plain` → `st_unseen` | 15.9 → 23.5 | 10.8 → 19.9 |

The other planned tests at full size:

- `fda` − `plain`: +2.2 (p 0.004). It still passes α = 0.025, but it is a third of the half-size gain (+6.3).
- `st_unseen` − `mix_nolabel`: +6.3 (p 0.0002, 5 of 5 seeds). At night +0.4 (p 0.37), as at half size.
- `bn_mix` − `weather_fda`: −3.2 (p 0.0003): BatchNorm statistics give none of the gain.
- `st_ref_unseen` − `st_unseen` at night: −0.50 (p 0.006, all 5 seeds lose); all conditions −0.31 (p 0.15).

**What changes: the FDA explanation.**

| Run | Half size, gain over `plain` | Full size, gain over `plain` |
| --- | --- | --- |
| `fda` (low-frequency band of adverse ACDC images) | +6.3 | +2.2 |
| `fda_ref` (the same band from the clear-weather references) | +5.9 | +1.6 |
| `fda_mean` (one mean colour per adverse image) | +6.7 | +5.4 |
| `jitter` | +1.4 (p 0.07) | +1.5 (p 0.17) |
| `plain`, mean colour matched at test time (11-06, paired) | +2.8 | +2.2 |

- At full size the mean colour alone beats the full FDA swap by +3.3 (p 0.0004; 3 against 5 seeds). At half
  size they tie (+0.3, p 0.28). Copying the low-frequency band costs accuracy on full-size images; we have not
  tested why.
- So "much of the FDA gain is a correction of colour statistics" holds more strongly at full size: the
  simplest version is the best one. "Weather in the targets is not needed" holds for the band version
  (`fda_ref` 31.4 against `fda` 31.9). We have no mean-colour run with the references as targets.
- The reading rules of 11-06 (`jitter`, `fda_mean`, `fda_ref`, the test-time shift) are anchored to the FDA
  gain, which at full size shrinks to +2.2. Applied as written, all four land in the top row at full size.
  That reflects the smaller anchor, not a larger effect of jitter: the mean colour beats jitter by +3.9
  (p 0.024), and the test-time shift gives 40% of the mean-colour gain (42% at half size). In the report the
  rules keep their half-size reading, and the full-size results are given as these direct comparisons.
- Synthetic weather adds +3.7 on top of FDA at full size (`weather_fda` − `fda`, p < 0.0001), against +0.4 at
  half size. On its own it still ties jitter (−0.2, p 0.82) and beats it only at night (+3.2, p 0.005). At
  full size it costs 2.1 points on rain (p 0.065), descriptive.
- `st_all` − `st_unseen`: +0.3 (p 0.051, 4 of 5 seeds), against 0.0 at half size. Descriptive.

**For the poster and the report.**

- Headline: the full-size ladder 29.7 → 31.5 → 35.6 → 39.2, and night 10.8 → 19.9. Half size next to it,
  labelled as the size the tests were fixed at.
- The FDA paragraph changes: at full size the mean colour is clearly better than the full FDA swap.
- All models train on half-resolution crops, so at full size objects look twice as large as in training.
  That is our guess for why every score is lower at full size; it is not tested.

---

## 2026-11-18 — Coach feedback at the intermediate discussion; no test data in training

**Decisions (coach, 18/11).**

| Question | Answer | What changes |
| --- | --- | --- |
| Headline ACDC size, half or full? | Full resolution | Poster and report lead with full size (29.7 / 31.5 / 35.6 / 39.2, see README); half size becomes secondary |
| Colour jitter in every run? | Not for now | The main comparison stays as it is; `jitter` stays a control (37.0 against 37.1 for synthetic weather, half size) |
| Unseen-drive split plus one test-server submission, enough for the shared drives? | Yes, one submission is enough | No further submissions |
| Reference guidance: report the negative result, or keep working on it? | Report it as it is | No stricter alignment and no new variant |

The coach also stressed that training must not contain any test-set data. Checked on 19/11 against the
code, every run's `args.json` and the real `index.json`:

- **Labelled training data:** Cityscapes train only (2975 images).
- **Unlabelled training data:** the 1600 ACDC train images, as FDA targets (`--fda-targets acdc:train`,
  or `acdc:train:ref` in `fda_ref`) and as the images that get pseudo-labels. Every run's `fda_targets` is
  one of these two. The pseudo-label folders (`weather_fda_s0`, `weather_fda_s0_ref`) hold 1600 files, all
  ACDC train, none from val or test. ACDC train shares no image file with val or test.
- **Never in training:** ACDC val, ACDC test, Cityscapes val, Foggy Driving, BDD100K.
- **ACDC train labels:** read only by `score_pseudo.py`, as a diagnostic; no loss uses them.

Grey areas to state in the report, none of which puts test data into training:

1. **Drives shared with ACDC test.** 604 of the 2000 ACDC test images come from 14 recordings that also
   appear in ACDC train (val: 328 of 406 from 15). This is ACDC's official split, so every method trained
   on ACDC train has the same overlap. The prepared submission `st_all_s0` uses pseudo-labels from all
   1600 train images.
2. **ACDC val is used, but not for selection.** Every reported number and the submission use `last.pth`;
   no checkpoint and no hyperparameter was chosen on ACDC val. Which experiment to run next was decided after
   seeing ACDC val results, so ACDC val is no longer a fresh test set (noted on 11-05). The test-server
   score is the only number that has not been looked at before.
3. **Starting weights.** VainF's `best_` checkpoint was kept by its Cityscapes val mIoU in VainF's own
   training. This concerns only our clear-weather check on Cityscapes val, not ACDC.

---

## 2026-11-16 — Control: the same mixed batches without the pseudo-label loss

Run on: local RX 9070, fp32. Scripts: `train.py --pseudo-weight 0`, `run_experiments.sh` section 13,
`evaluate_runs.py`. Results: `runs/mix_nolabel_s{0..4}`, console output in
`runs/batch_2026-11-16_mix_nolabel.log`.

**Question.** `st_unseen` gains +2.1 on ACDC over its teacher `weather_fda`. `bn_mix` showed that new
BatchNorm statistics on fixed weights do not explain it, but left one thing open: does a student that
only *sees* the ACDC crops during training, with no loss on them, get the gain as well?

**Setup, fixed before training.**

- `mix_nolabel_s{0..4}`: exactly `st_unseen` (VainF's weights, 2000 steps, 4 Cityscapes + 4 ACDC crops per
  batch, the same 936 images, augmentation and seeds), with `--pseudo-weight 0`. The loss is
  (source + 0 × target) / 2, so the Cityscapes gradient is the same as in `st_unseen`, and the ACDC crops
  act only through the BatchNorm batch statistics.
- Check before the runs: with weight 0, two 3-step runs given the pseudo-labels of different teachers end
  with identical weights (max difference 0); weight 1 differs. `check_train.py` passes.

**How we will read it, fixed before training.** All on ACDC val, all conditions, half size, paired over
the 5 seeds, α = 0.05. G is the gain of `st_unseen` over `weather_fda` (+2.1), C the gain of `mix_nolabel`
over `weather_fda`.

| Result | Reading |
| --- | --- |
| `st_unseen` − `mix_nolabel` > 0 with p < 0.05, and C under half of G | The gain needs the pseudo-label loss |
| `st_unseen` − `mix_nolabel` > 0 with p < 0.05, and C at least half of G | Mixed batches give most of it; pseudo-labels add the rest |
| p ≥ 0.05 | No measurable effect of the pseudo-label loss beyond mixed batches |

Everything else is descriptive.

**Result.** Without the pseudo-label loss the student scores 39.96 on ACDC, 4.52 below `st_unseen`
(paired p = 0.0003, all 5 seeds) and 2.42 below the teacher. C is negative, so this is the first row: the
gain needs the pseudo-label loss. Night is the exception: there the control equals `st_unseen`.

mIoU (%), mean ± std over 5 seeds, final checkpoint, paired t-tests. Only the first row is a planned test.

| Test set | `weather_fda` | `mix_nolabel` | `st_unseen` | C = `mix_nolabel` − `weather_fda` (p) | `st_unseen` − `mix_nolabel` (p) | Seeds where `st_unseen` wins |
| --- | --- | --- | --- | --- | --- | --- |
| **ACDC all, half size (primary)** | 42.39 ± 0.69 | 39.96 ± 0.70 | 44.48 ± 0.23 | −2.42 (0.011) | +4.52 (0.0003) | 5 |
| ACDC fog | 57.55 ± 1.05 | 53.32 ± 1.00 | 59.86 ± 0.54 | −4.23 (0.007) | +6.54 (0.0001) | 5 |
| ACDC night | 23.13 ± 0.54 | 23.65 ± 0.63 | 23.54 ± 0.71 | +0.52 (0.083) | −0.10 (0.72) | 3 |
| ACDC rain | 45.76 ± 0.93 | 41.46 ± 1.06 | 46.51 ± 0.35 | −4.31 (0.004) | +5.05 (0.0007) | 5 |
| ACDC snow | 43.25 ± 0.68 | 39.89 ± 1.56 | 46.79 ± 0.66 | −3.36 (0.022) | +6.89 (0.0005) | 5 |
| ACDC all, full size | 35.58 ± 0.54 | 32.90 ± 0.10 | 39.19 ± 1.10 | −2.68 (<0.001) | +6.29 (0.0002) | 5 |
| Foggy Driving | 40.13 ± 0.75 | 37.56 ± 0.59 | 42.08 ± 1.10 | −2.57 (0.005) | +4.51 (0.0007) | 5 |
| BDD100K night | 18.22 ± 0.41 | 17.72 ± 0.73 | 18.65 ± 0.37 | −0.50 (0.34) | +0.93 (0.068) | 4 |
| BDD100K rain | 31.86 ± 0.59 | 30.98 ± 0.36 | 32.92 ± 0.35 | −0.88 (0.024) | +1.94 (<0.001) | 5 |
| BDD100K snow | 32.47 ± 0.56 | 32.36 ± 0.41 | 33.42 ± 0.28 | −0.11 (0.63) | +1.06 (0.003) | 5 |
| Cityscapes val | 66.85 ± 0.27 | 66.61 ± 0.23 | 66.70 ± 0.16 | −0.24 (0.28) | +0.09 (0.56) | 3 |

**Conclusion.**

- Seeing the ACDC crops is not enough. The self-training gain comes from the loss on the pseudo-labels,
  on ACDC and on the two data sets that share nothing with it.
- C does not isolate mixed batches. Against the teacher, the control also has 4 Cityscapes crops per step
  instead of 8 and its loss halved, so it learns less from Cityscapes in the same 2000 steps. The −2.4 may
  be that, the mixed BatchNorm statistics, or both. The comparison with `st_unseen` is clean: the two
  differ only in the pseudo-label loss.
- Night: the control matches `st_unseen` (23.65 against 23.54) and both sit about 0.5 above the teacher.
  So at night the pseudo-label loss adds nothing measurable, which fits the 83% accuracy of the night
  pseudo-labels. The +0.5 is within noise (p = 0.083) and is descriptive only.
- This closes the "Open control" of the intermediate update.

---

## 2026-11-16 — Reference-guided pseudo-labels: a small loss at night, not a gain

Run on: local RX 9070, fp32. Scripts: `ref_guided.py`, `score_pseudo.py`, `run_experiments.sh` section 12,
`evaluate_runs.py`. Results: `runs/st_ref_unseen_s{0..4}`, `results/pseudo_quality_ref.json`,
`results/pseudo_quality_ref_filled.json`, console output in `runs/batch_2026-11-16_ref_guided.log`.

**Result.** Filling ignored pseudo-label pixels from the clear-weather reference photo lowers ACDC night
from 23.54 to 23.25 (−0.29, paired p = 0.022, all 5 seeds lose). By the reading rule fixed in
`REF_GUIDED_PLAN.md` before training, this is the third row: misaligned reference labels hurt. The loss is
small, and no test set shows a gain.

**Question, setup and reading rule.** As written in `REF_GUIDED_PLAN.md` (Qingyuan, 2026-11-13), run
unchanged: mode `guard`, SIFT + RANSAC homography with at least 20 inliers, static classes only, the
per-class thresholds of the base labels, student as `st_unseen`. Primary test: `st_ref_unseen` −
`st_unseen` on ACDC val night at half size, paired over 5 seeds, α = 0.05.

**Open points of the plan, checked on the real data before training.**

- Image and reference have the same size (960×540) in `~/datasets/prepared`.
- The bonnet is a thin strip at the very bottom of ACDC frames; masking 15% is conservative. Kept.
- Pairs that pass the gate (at least 20 inliers and a plausible homography): 684 of 1600; night 79 of 400. The count does not depend on the seed.

**Step 1, no training.** Mean of the 5 teachers. Accuracy is measured with ACDC train labels, a diagnostic
only: nothing was chosen from it.

| Condition | Pairs aligned | Coverage, base → filled (%) | Accuracy of filled pixels (%) | Accuracy of base labels (%) |
| --- | --- | --- | --- | --- |
| Night | 79 / 400 | 66.0 → 68.8 | 87.7 | 83.1 |
| Fog | 160 / 400 | 63.3 → 67.8 | 80.7 | 95.1 |
| Rain | 294 / 400 | 75.0 → 82.0 | 77.5 | 97.3 |
| Snow | 151 / 400 | 68.2 → 72.5 | 77.7 | 94.1 |
| All | 684 / 1600 | 68.1 → 72.8 | 79.8 | 92.6 |

Filled pixels by class (seed 0): sky 37%, vegetation 23%, building 21%, road 19%. Sky is the most
accurate filled class in every condition; road in fog is the least.

**Step 2, training.** mIoU (%), mean ± std over 5 seeds, final checkpoint. Difference is `st_ref_unseen` −
`st_unseen`, paired t-test. Only the first row is a planned test; the others are descriptive.

| Test set | `st_unseen` | `st_ref_unseen` | Difference | p | Seeds that lose |
| --- | --- | --- | --- | --- | --- |
| **ACDC night, half size (primary)** | 23.54 ± 0.71 | 23.25 ± 0.61 | −0.29 | 0.022 | 5 |
| ACDC all | 44.48 ± 0.23 | 44.16 ± 0.29 | −0.33 | 0.055 | 5 |
| ACDC fog | 59.86 ± 0.54 | 59.72 ± 0.51 | −0.14 | 0.60 | 2 |
| ACDC rain | 46.51 ± 0.35 | 45.91 ± 0.54 | −0.60 | 0.10 | 5 |
| ACDC snow | 46.79 ± 0.66 | 46.36 ± 0.59 | −0.43 | 0.002 | 5 |
| ACDC all, full size | 39.19 ± 1.10 | 38.88 ± 1.19 | −0.31 | 0.15 | 5 |
| ACDC night, full size | 19.88 ± 0.56 | 19.38 ± 0.55 | −0.50 | 0.006 | 5 |
| Foggy Driving | 42.08 ± 1.10 | 42.06 ± 1.13 | −0.02 | 0.92 | 3 |
| BDD100K night | 18.65 ± 0.37 | 18.81 ± 0.40 | +0.17 | 0.37 | 1 |
| BDD100K rain | 32.92 ± 0.35 | 32.80 ± 0.56 | −0.12 | 0.51 | 4 |
| BDD100K snow | 33.42 ± 0.28 | 33.19 ± 0.28 | −0.23 | 0.29 | 3 |
| Cityscapes val | 66.70 ± 0.16 | 66.50 ± 0.26 | −0.19 | 0.12 | 4 |

**Conclusion.**

- Homography-level reference guidance does not help, at night or elsewhere. The effect is a consistent
  loss of 0.1–0.6 on ACDC and nothing measurable outside it.
- Step 1 is consistent with this. At night only a fifth of the pairs align and coverage rises by 2.8
  points. In fog, rain and snow the filled pixels are 14–20 points less accurate than the base labels,
  so filling adds label noise. What does not fit: the night fill is more accurate than the night base
  labels (87.7 against 83.1), yet night still loses. The student trains on all four conditions at once,
  so the noisier fog, rain and snow fill may be what costs night; this run cannot separate the two.
- For the report: a negative result for our own idea, with the cause measured before training
  (alignment rate and filled-pixel accuracy).

### Open

- [ ] Not run: modes `fill` and `agree`, and a night-only fill. Any of these would be a new experiment
  with its own reading rule, not a rescue of this one.
- [ ] Decide with Qingyuan whether to stop here or try a stricter alignment (more inliers, a
  per-pixel consistency check), given the poster date.

---

## 2026-11-06 — Self-training on unlabeled ACDC images

Run on: local RX 9070, fp32. Scripts: `pseudo_labels.py`, `train.py --pseudo`, `score_pseudo.py`.

**Question.** `weather_fda` takes only colours from ACDC. Does training on its own predictions for ACDC
images add to that, on drives the student never saw?

**Setup, fixed before training.**

- Teacher: `weather_fda`, the top row at both ACDC sizes and on Foggy Driving and BDD100K. Each seed makes
  its own pseudo-labels, so seeds stay independent. The FDA authors average three models; averaging our
  five would tie the seeds together.
- Pseudo-labels: whole ACDC train images at half size, no test-time augmentation. Per class, the threshold
  is the 66th percentile of the confidence (max softmax) of all pixels predicted as that class over all
  1600 images, capped at 0.9, as in the official FDA code (`getSudoLabel_multi.py`). Pixels below it are
  ignored. No ACDC label is read.
- Student: starts from VainF's Cityscapes weights like its teacher, with the same 2000 steps, learning rate
  and Cityscapes augmentation. So teacher and student differ only in the pseudo-labelled data, not in the
  number of steps. The command in the FDA README also restarts from its initial weights.
- Each batch is 4 Cityscapes crops plus 4 pseudo-labelled ACDC crops (random crop and flip only). The loss
  is the mean of the two cross-entropies. One round.

| Run | Seeds | ACDC images | Why |
| --- | --- | --- | --- |
| `st_unseen` | 5 | 936, from recordings absent from ACDC val | Primary |
| `st_all` | 5 | All 1600 | The usual protocol, and the model for the test server |
| `bn_mix` | 5 | 936 | Control: the teacher through the same mixed batches for 200 steps at learning rate 0, so only BatchNorm statistics move |

`st_unseen` is the primary run because 328 of the 406 val images come from recordings that also appear in
train, and a student trained on those drives could score well by remembering places. Dropping them leaves
fog 321, night 307, snow 168, rain 140. The teacher's FDA still took colours from all 1600 images.

**How we will read it, fixed before training.** Primary test: `st_unseen` − `weather_fda` on ACDC val, all
conditions, half size. Student and teacher share a seed, so the test is paired, α = 0.05. We stop at 5 seeds
whatever the result, and we do not tune the threshold.

| Result | Reading |
| --- | --- |
| Gain with p < 0.05, `bn_mix` gives under half of it | Pseudo-labels help on unseen drives |
| Gain with p < 0.05, `bn_mix` gives at least half of it | Mostly BatchNorm; pseudo-labels add little |
| p ≥ 0.05 | No measurable gain from one round of self-training |
| Loss with p < 0.05 | Self-training hurts here |

Everything else is descriptive. `st_all` − `st_unseen` mixes remembered drives with 664 more images, so it
cannot separate the two. Foggy Driving and BDD100K share nothing with ACDC train: a gain on ACDC with a
loss on both would mean adapting to ACDC rather than to bad weather. ACDC train labels are opened once,
after the pseudo-labels exist, to report their accuracy (`score_pseudo.py`). They change nothing above.

### Result

It lands in the first row of the table fixed before training:

| Models | ACDC half, all | Change from `weather_fda` (42.4) | Reading |
| --- | --- | --- | --- |
| `st_unseen` | 44.5 ± 0.2 | +2.1 (paired p 0.0012) | Pseudo-labels help on unseen drives |
| `bn_mix` | 41.6 ± 0.2 | −0.8 (paired p 0.051) | Gives none of the gain |

All five students improve: +3.0, +2.1, +1.4, +1.9, +2.1 for seeds 0–4.

All numbers, mean ± std of 5 seeds. Change and p are `st_unseen` against `weather_fda`, paired and descriptive:

| Test set | `weather_fda` | `bn_mix` | `st_unseen` | Change | Paired p | `st_all` |
| --- | --- | --- | --- | --- | --- | --- |
| ACDC half, all | 42.4 ± 0.7 | 41.6 ± 0.2 | 44.5 ± 0.2 | +2.1 | 0.0012 | 44.5 ± 0.7 |
| ACDC half, fog | 57.5 ± 1.1 | 55.0 ± 0.7 | 59.9 ± 0.5 | +2.3 | 0.0212 | 60.1 ± 1.0 |
| ACDC half, night | 23.1 ± 0.5 | 24.1 ± 0.4 | 23.5 ± 0.7 | +0.4 | 0.0562 | 22.7 ± 0.6 |
| ACDC half, rain | 45.8 ± 0.9 | 43.8 ± 0.6 | 46.5 ± 0.3 | +0.7 | 0.1689 | 46.6 ± 0.9 |
| ACDC half, snow | 43.3 ± 0.7 | 42.1 ± 0.4 | 46.8 ± 0.7 | +3.5 | 0.0002 | 47.2 ± 0.9 |
| ACDC half, safety | 44.1 ± 0.9 | 43.0 ± 0.3 | 46.3 ± 0.6 | +2.2 | 0.0004 | 46.2 ± 0.4 |
| ACDC full, all | 35.6 ± 0.5 | 32.4 ± 0.1 | 39.2 ± 1.1 | +3.6 | 0.0004 | 39.5 ± 1.2 |
| ACDC full, fog | 46.3 ± 1.4 | 41.7 ± 0.8 | 51.2 ± 1.8 | +4.9 | 0.0036 | 52.1 ± 2.4 |
| ACDC full, night | 19.0 ± 0.7 | 19.7 ± 0.2 | 19.9 ± 0.6 | +0.9 | 0.0254 | 19.8 ± 0.3 |
| ACDC full, rain | 41.0 ± 0.8 | 37.0 ± 0.4 | 45.2 ± 1.9 | +4.2 | 0.0019 | 45.5 ± 1.6 |
| ACDC full, snow | 37.2 ± 0.4 | 32.2 ± 0.6 | 41.8 ± 1.2 | +4.6 | 0.0008 | 42.3 ± 1.1 |
| Foggy Driving, all | 40.1 ± 0.8 | 36.8 ± 0.6 | 42.1 ± 1.1 | +1.9 | 0.0058 | 41.7 ± 0.9 |
| Foggy Driving half, all | 40.8 ± 0.4 | 40.0 ± 0.6 | 41.7 ± 0.6 | +1.0 | 0.0808 | 41.5 ± 0.3 |
| Foggy Driving, fine | 41.7 ± 0.9 | 38.9 ± 1.0 | 43.5 ± 1.0 | +1.8 | 0.0695 | 43.0 ± 0.4 |
| Foggy Driving, coarse | 35.4 ± 2.0 | 31.1 ± 0.4 | 37.3 ± 1.7 | +1.8 | 0.0034 | 37.1 ± 2.2 |
| Foggy Driving, safety | 53.4 ± 0.5 | 53.2 ± 0.7 | 54.0 ± 0.7 | +0.6 | 0.1303 | 54.4 ± 1.1 |
| BDD100K night | 18.2 ± 0.4 | 18.2 ± 0.2 | 18.6 ± 0.4 | +0.4 | 0.2178 | 18.3 ± 0.6 |
| BDD100K rain | 31.9 ± 0.6 | 30.8 ± 0.5 | 32.9 ± 0.3 | +1.1 | 0.0041 | 33.0 ± 0.8 |
| BDD100K snow | 32.5 ± 0.6 | 31.9 ± 0.3 | 33.4 ± 0.3 | +1.0 | 0.0075 | 33.8 ± 0.7 |
| BDD100K clear | 37.8 ± 0.5 | 37.4 ± 0.4 | 38.5 ± 0.2 | +0.7 | 0.0361 | 38.7 ± 0.5 |
| Cityscapes val | 66.8 ± 0.3 | 65.8 ± 0.5 | 66.7 ± 0.2 | −0.1 | 0.3413 | 66.5 ± 0.4 |

**Per class, `weather_fda` / `bn_mix` / `st_unseen`.**

| Class | ACDC half | ACDC full |
| --- | --- | --- |
| sky | 77.0 / 60.7 / 79.8 | 40.3 / 16.2 / 60.0 |
| building | 67.1 / 58.7 / 70.9 | 42.8 / 36.6 / 52.4 |
| person | 38.1 / 37.8 / 43.6 | 40.6 / 37.8 / 45.1 |
| truck | 38.3 / 39.9 / 45.3 | 22.4 / 20.9 / 25.1 |
| car | 70.8 / 66.3 / 72.3 | 69.9 / 61.9 / 70.8 |
| road | 80.7 / 77.4 / 80.4 | 74.9 / 66.5 / 76.1 |
| sidewalk | 40.2 / 38.4 / 39.0 | 35.0 / 31.5 / 36.7 |

**Pseudo-labels, mean of 5 seeds, measured afterwards with the ACDC train labels** (`results/pseudo_quality.json`).
Coverage is the share of really labelled pixels that have a pseudo-label; accuracy and IoU are on those pixels.

| Condition | Coverage | Accuracy | mIoU |
| --- | --- | --- | --- |
| fog | 63.3 | 95.1 | 77.1 |
| night | 66.0 | 83.1 | 45.9 |
| rain | 75.0 | 97.3 | 70.1 |
| snow | 68.2 | 94.1 | 61.0 |
| all | 68.1 | 92.6 | 67.0 |

**Checks.**

- In all five `bn_mix` runs, the 177 tensors that differ from the teacher (of 356) are all BatchNorm
  statistics. The weights are identical.
- `check_train.py` hides a real label file and the dataset still loads, so training reads no ACDC label.
- The target loss falls from about 0.12 to about 0.026 in all ten students.
- `st_unseen` printed 936 target images, as planned.

**Observations.**

1. Self-training adds to FDA on drives the student never saw. Against `plain`, `st_unseen` is +8.9 at half size
   and +9.5 at full size.
2. There is no sign that remembered drives inflate the score: `st_all` and `st_unseen` both reach 44.5.
3. The gain carries to sets that share nothing with ACDC train: Foggy Driving +1.9, BDD100K rain +1.1,
   snow +1.0, clear +0.7, while Cityscapes holds (−0.1). So it is not only adaptation to ACDC.
4. Full size gains more than half size (+3.6 against +2.1), led by sky (+19.7) and building (+9.6). The gap
   between the two sizes narrows from 6.8 to 5.3. Sky at full size (60.0) is still below `fda_mean` (66.2).
5. Night barely moves: +0.4 at half size, +0.9 at full size, +0.4 on BDD100K. It also has the weakest
   pseudo-labels, 83.1% correct against 94–97% for the other conditions. Coverage is not the problem there.
6. BatchNorm statistics alone do not help. They cost 0.8 at half size, 3.2 at full size and 3.3 on Foggy Driving,
   and take sky at full size from 40.3 to 16.2. Night is the exception, at +1.0.

**What this does not show.**

- `bn_mix` keeps the teacher's weights. A student trained on the same mixed batches without the pseudo-label
  loss is untested, so an effect of mixed batches during training is not ruled out.
- `st_all` matching `st_unseen` shows no inflation, but remembered drives and 664 extra images could cancel out.
- The teacher's FDA took colours from all 1600 images, including recordings in ACDC val.
- We do not know why full size gains more, or why sky moves so much.
- This is one round with one threshold rule, and pseudo-labels from one model per seed.

### Next

- [ ] Reference-guided pseudo-labels, aimed at night.
- [ ] One ACDC test-server submission with `st_all`.
- [ ] Optional control: the same mixed batches with no pseudo-label loss.

---

## 2026-11-06 — Can the offset be removed at test time?

Run on: local RX 9070, fp32. Script: `evaluate_matched.py`. Results: `results/matched_mean.json`.

**Question.** `fda_mean` shifts training crops towards ACDC's colours and gains +6.7, while colour jitter
centred on no change gains +1.4. Is the cause a plain offset between the datasets? If so, removing it
from the test images should give the same gain, with no training at all.

**Setup, fixed before evaluation.**

- Models: the five `plain` runs, unchanged (`last.pth`). No new training.
- Each test image is shifted by one constant per channel so that its mean colour equals the mean of
  Cityscapes train, the exact inverse of what `fda_mean` does to a crop. It uses that image alone: no
  labels, no other target images. Pixels clip at 0 and 255.
- Same test sets and sizes as the training logs. Results stay out of the run logs and `summary.md`.

**How we will read it, fixed before evaluation.** We compare the 5-seed mean on ACDC val, all conditions,
half size, with `plain` (35.6). These are the same five models, so the p-values are paired, and descriptive.

| Gain over `plain` | Reading |
| --- | --- |
| At least +4.2 (2/3 of the FDA gain) | A global offset explains the gain, and it can be removed at test time |
| Between +2.1 and +4.2 | The offset is part of it; training on shifted crops adds the rest |
| At most +2.1 (1/3 of the FDA gain) | Removing the offset is not enough; training on shifted crops does more |

This also moves real scene differences: a night image is brightened and a snow scene darkened. So a low
gain would not rule out an offset between cameras, only a per-image correction for it.

### Result

It lands in the middle row of the table fixed before evaluation:

| Models | ACDC half, all | Gain over `plain` (35.6) | Reading |
| --- | --- | --- | --- |
| `plain`, matched | 38.4 ± 0.5 | +2.8 (paired p 0.0005) | The offset is part of it; training on shifted crops adds the rest |

All five models improve: +3.1, +2.6, +3.4, +1.8, +2.9 for seeds 0–4.

All numbers, mean ± std of the same five models. p-values are paired and descriptive:

| Test set | `plain` | `plain`, matched | Change | Paired p | `fda_mean` |
| --- | --- | --- | --- | --- | --- |
| ACDC half, all | 35.6 ± 0.7 | 38.4 ± 0.5 | +2.8 | 0.0005 | 42.3 |
| ACDC half, fog | 50.5 ± 0.9 | 53.6 ± 0.5 | +3.1 | 0.0012 | 58.8 |
| ACDC half, night | 15.9 ± 0.4 | 16.9 ± 0.3 | +1.0 | 0.0087 | 22.7 |
| ACDC half, rain | 38.9 ± 0.6 | 40.3 ± 0.7 | +1.4 | 0.0081 | 43.9 |
| ACDC half, snow | 36.2 ± 1.0 | 43.2 ± 0.5 | +7.0 | < 0.0001 | 43.3 |
| ACDC half, safety | 35.8 ± 0.4 | 37.7 ± 0.5 | +1.9 | 0.0024 | 43.7 |
| ACDC full, all | 29.7 ± 1.0 | 32.0 ± 0.6 | +2.2 | 0.0056 | 35.2 |
| ACDC full, fog | 41.0 ± 1.4 | 44.1 ± 0.8 | +3.2 | 0.0091 | 47.9 |
| ACDC full, night | 10.8 ± 0.3 | 11.4 ± 0.4 | +0.7 | 0.0541 | 16.4 |
| ACDC full, rain | 37.2 ± 1.7 | 38.2 ± 0.8 | +0.9 | 0.1734 | 42.7 |
| ACDC full, snow | 29.1 ± 0.9 | 34.5 ± 0.8 | +5.4 | 0.0001 | 34.9 |
| Foggy Driving, all | 35.2 ± 0.4 | 34.1 ± 0.7 | −1.1 | 0.0388 | 39.4 |
| Foggy Driving half, all | 36.5 ± 0.2 | 36.8 ± 0.6 | +0.3 | 0.2931 | 39.4 |
| Foggy Driving, fine | 33.1 ± 0.6 | 34.7 ± 0.8 | +1.6 | 0.0202 | 39.1 |
| Foggy Driving, coarse | 33.8 ± 0.6 | 29.9 ± 0.7 | −3.9 | < 0.0001 | 35.4 |
| Foggy Driving, safety | 45.9 ± 0.6 | 43.1 ± 0.7 | −2.8 | 0.0007 | 49.7 |
| BDD100K night | 10.4 ± 0.7 | 12.2 ± 0.9 | +1.9 | 0.0001 | 13.1 |
| BDD100K rain | 25.1 ± 0.7 | 25.7 ± 0.7 | +0.6 | 0.0362 | 26.9 |
| BDD100K snow | 28.3 ± 0.5 | 27.6 ± 0.5 | −0.7 | 0.0575 | 29.8 |
| BDD100K clear | 33.6 ± 0.5 | 33.8 ± 0.6 | +0.2 | 0.3124 | 34.6 |
| Cityscapes val | 68.9 ± 0.2 | 68.2 ± 0.2 | −0.7 | < 0.0001 | 68.4 |

**Checks.**

- With `--no-match`, `evaluate_matched.py` reproduced all 23 logged keys of `plain_s0` exactly, so the
  script itself changes nothing but the images.
- The target, over all 2975 Cityscapes train images, is 73.25, 83.02, 72.58. The 400-image sample of the
  previous entries gave 73.4, 83.1, 72.7.
- `check_weather.py` confirms one constant per channel, and that the mean reaches the target.

**Per class, `plain` / matched / `fda_mean`.**

| Class | ACDC half | ACDC full |
| --- | --- | --- |
| sky | 76.2 / 79.5 / 79.8 | 59.7 / 66.2 / 66.2 |
| building | 60.7 / 64.1 / 69.0 | 46.8 / 52.9 / 52.8 |
| person | 22.2 / 25.3 / 36.5 | 28.9 / 26.5 / 33.3 |
| car | 61.0 / 64.2 / 71.9 | 59.9 / 62.9 / 66.6 |
| wall | 13.6 / 14.6 / 23.7 | 10.5 / 12.8 / 17.5 |
| vegetation | 70.3 / 67.0 / 69.0 | 69.2 / 64.2 / 66.5 |
| terrain | 25.9 / 21.4 / 28.7 | 24.3 / 17.9 / 25.8 |

**Observations.**

1. Unlike FDA's gain, this one depends on the condition. Snow gains +7.0, all of the `fda_mean` gain
   (43.2 against 43.3). Fog keeps 37% of it, rain 28% and night 15%.
2. At full size, sky and building reach exactly the `fda_mean` scores (66.2 and 52.9 against 66.2 and 52.8).
   So those gains look like offset. Person, car and wall do not get there, so those need the training.
3. The correction has a price. It costs 0.7 on Cityscapes and 1.1 on Foggy Driving at native size (coarse
   labels −3.9), and it lowers vegetation and terrain on ACDC. It therefore removes real scene colour along
   with any offset, and is no general fix.
4. With no training it beats colour jitter on ACDC at half size (38.4 against 37.0). Jitter does better on
   Foggy Driving (37.1 against 34.1) and Cityscapes (68.9 against 68.2).

**What this does not show.**

- We do not know why training on shifted crops adds the rest. BatchNorm statistics, or robustness learned
  from seeing many brightness levels, are both possible. Neither is tested.
- Per-image matching is one crude form of correction. One shift for a whole dataset might score differently.
- A fixed brighter shift during training is still untested.

We stop the FDA diagnostics here. They have settled what we needed for the plan: the gain is global colour,
weather in the targets is not needed, and neither a generic augmentation nor a test-time shift replaces it.

### Next

- [x] Self-training on unlabeled ACDC train images (entry above). Reference-guided pseudo-labels are next.
- [ ] One ACDC test-server submission, since ACDC val shares drives with the targets.
- [ ] Ask the coach whether colour jitter should join every run.

---

## 2026-11-06 — Does the FDA gain need ACDC at all?

Run on: local RX 9070, fp32. Scripts: `run_experiments.sh` section 9, `train.py`, `evaluate_runs.py`.
Results: `runs/jitter_s{0..2}`, `runs/batch_2026-11-06_jitter.log`.

**Question.** One mean colour per image gives the whole FDA gain, and `plain` has no colour augmentation.
Is that gain something any colour augmentation gives, with no ACDC images?

**Setup, fixed before training.** Everything as in `plain`, plus one effect:

- `jitter`: with p = 0.5, as for every other effect, a crop gets brightness, contrast and saturation
  changes, each by a factor in 0.5–1.5, in random order. There is no hue change.
- The strength is the recipe VainF used for the weights we start from:
  `ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)` in `main.py` at commit 4e1087d. Our
  fine-tuning dropped it. We did not tune it, and we did not look at ACDC to set it.
- No ACDC image is read during training.
- 3 seeds (0–2), and no more whatever the result.

On 200 Cityscapes crops, one jitter shifts mean brightness by −35 to +33 (5–95%), centred on +0.7. The
`fda_mean` shift runs from −42 to +72, centred on +26. So jitter is nearly as wide on the dark side but
has no bias towards ACDC's brighter look.

**How we will read it, fixed before training.** We compare the 3-seed mean on ACDC val, all conditions,
half size, final step, with the 5-seed `plain` (35.6). p-values are descriptive.

| Gain over `plain` | Reading |
| --- | --- |
| At least +4.2 (2/3 of the FDA gain) | The gain does not need ACDC images |
| Between +2.1 and +4.2 | ACDC's colours add to what generic colour augmentation gives |
| At most +2.1 (1/3 of the FDA gain) | Generic colour augmentation does not explain the gain |

The bottom row would not show that ACDC images are needed: a plain brighter shift could do the same.

### Result

`jitter` lands in the bottom row of the table fixed before training:

| Run | ACDC half, all | Gain over `plain` (35.6) | Reading |
| --- | --- | --- | --- |
| `jitter` | 37.0 ± 0.8 | +1.4 (p 0.07) | Generic colour augmentation does not explain the gain |

Per seed: 36.1, 37.6, 37.2. It is 5.3 below `fda_mean` (p 0.005) and 5.0 below `fda` (p 0.002). Our
suggestion in the previous entry, that FDA might only fill a gap in the baseline, explains at most a
small part of the gain.

All numbers, final step, mean ± std (seeds in brackets):

| Test set | `plain` (5) | `jitter` (3) | `fda_mean` (3) | `fda` (5) | `weather_fda` (5) |
| --- | --- | --- | --- | --- | --- |
| ACDC half, all | 35.6 ± 0.7 | 37.0 ± 0.8 | 42.3 ± 0.2 | 41.9 ± 0.6 | 42.4 ± 0.7 |
| ACDC half, fog | 50.5 ± 0.9 | 52.6 ± 1.5 | 58.8 ± 0.7 | 58.6 ± 0.7 | 57.5 ± 1.1 |
| ACDC half, night | 15.9 ± 0.4 | 16.6 ± 0.9 | 22.7 ± 0.5 | 23.1 ± 0.6 | 23.1 ± 0.5 |
| ACDC half, rain | 38.9 ± 0.6 | 39.6 ± 0.9 | 43.9 ± 0.4 | 43.6 ± 0.3 | 45.8 ± 0.9 |
| ACDC half, snow | 36.2 ± 1.0 | 37.9 ± 1.0 | 43.3 ± 0.7 | 43.1 ± 0.7 | 43.3 ± 0.7 |
| ACDC half, safety | 35.8 ± 0.4 | 37.8 ± 1.3 | 43.7 ± 0.3 | 44.7 ± 0.3 | 44.1 ± 0.9 |
| ACDC full, all | 29.7 ± 1.0 | 31.3 ± 1.3 | 35.2 ± 0.5 | 31.9 ± 0.8 | 35.6 ± 0.5 |
| ACDC full, fog | 41.0 ± 1.4 | 43.2 ± 2.4 | 47.9 ± 0.7 | 41.9 ± 1.3 | 46.3 ± 1.4 |
| ACDC full, night | 10.8 ± 0.3 | 11.5 ± 0.7 | 16.4 ± 0.4 | 15.4 ± 0.7 | 19.0 ± 0.7 |
| ACDC full, rain | 37.2 ± 1.7 | 38.2 ± 2.2 | 42.7 ± 0.5 | 38.2 ± 0.9 | 41.0 ± 0.8 |
| ACDC full, snow | 29.1 ± 0.9 | 30.7 ± 1.3 | 34.9 ± 0.6 | 32.7 ± 1.1 | 37.2 ± 0.4 |
| Foggy Driving, all | 35.2 ± 0.4 | 37.1 ± 0.5 | 39.4 ± 0.4 | 37.6 ± 0.9 | 40.1 ± 0.8 |
| Foggy Driving half, all | 36.5 ± 0.2 | 38.1 ± 0.7 | 39.4 ± 0.5 | 40.0 ± 0.3 | 40.8 ± 0.4 |
| Foggy Driving, fine | 33.1 ± 0.6 | 35.8 ± 0.9 | 39.1 ± 0.2 | 38.8 ± 1.0 | 41.7 ± 0.9 |
| Foggy Driving, coarse | 33.8 ± 0.6 | 35.1 ± 0.7 | 35.4 ± 0.8 | 33.1 ± 0.6 | 35.4 ± 2.0 |
| Foggy Driving, safety | 45.9 ± 0.6 | 47.7 ± 1.0 | 49.7 ± 0.8 | 49.4 ± 0.9 | 53.4 ± 0.5 |
| BDD100K night | 10.4 ± 0.7 | 8.6 ± 1.0 | 13.1 ± 1.3 | 11.4 ± 0.7 | 18.2 ± 0.4 |
| BDD100K rain | 25.1 ± 0.7 | 24.3 ± 1.2 | 26.9 ± 0.8 | 25.4 ± 0.7 | 31.9 ± 0.6 |
| BDD100K snow | 28.3 ± 0.5 | 27.9 ± 0.7 | 29.8 ± 0.3 | 29.6 ± 0.6 | 32.5 ± 0.6 |
| BDD100K clear | 33.6 ± 0.5 | 33.0 ± 0.7 | 34.6 ± 0.8 | 34.2 ± 0.6 | 37.8 ± 0.5 |
| Cityscapes val | 68.9 ± 0.2 | 68.9 ± 0.1 | 68.4 ± 0.1 | 67.8 ± 0.1 | 66.8 ± 0.3 |

**Checks.**

- `check_weather.py` compares each operation with torchvision's `adjust_brightness`, `adjust_contrast` and
  `adjust_saturation` at four factors: at most 2 grey levels apart.
- Each run applied jitter to 7942–8036 of its 16000 crops, the same splits as `fda_mean` at the same seeds.
- Re-evaluating `jitter_s1` from `last.pth`, at half and full size, reproduced all 10 logged ACDC keys exactly.
- No early peak: 35.6–36.6 on ACDC at step 500, 36.1–37.6 at step 2000.

**Observations.** p-values are descriptive.

1. The gain is small and even. On ACDC half, 17 of 19 classes gain +0.4 to +3.8 and two lose (vegetation
   −0.6, bus −1.2). `fda_mean` gains +10 or more on six classes, with person at +14.3 against +2.8 here.
2. Jitter costs nothing on Cityscapes val (68.9 against 68.9, p 0.75). Every other effect here does.
3. Jitter ties `weather_fixed` on ACDC: 37.0 against 37.1 at half size (p 0.81), 31.3 against 31.5 at full
   size. So the +1.5 on ACDC overall, our first primary result, is no more than a standard augmentation
   gives, and it comes without the 2.5 lost on Cityscapes. The four effects still lead at night (ACDC half
   18.3 against 16.6, p 0.08; ACDC full 14.7 against 11.5, p 0.005; BDD100K 16.0 against 8.6, p 0.0009), on
   every BDD100K row, and on Foggy Driving fine (39.3 against 35.8, p 0.009).
4. Jitter is below `plain` on all four BDD100K rows (−0.4 to −1.8, none under p 0.05), so it does not carry
   over to that set. It gains on Foggy Driving (+1.9, p 0.007).

**What this does not show.**

- It does not show that ACDC images are needed. Jitter differs from `fda_mean` in three ways at once: it is
  centred on no change while the ACDC shift averages +26, it scales pixels while the mean colour adds to
  them (lifting blacks too), and it has no tint. We cannot say which of these matters.
- We tried one recipe at one strength, so other colour augmentation may do better.

### Next

- [x] Evaluate `plain` unchanged, with each ACDC val image shifted to the Cityscapes mean colour. It takes
      no training. If it recovers the gain, the cause is an offset between the datasets.
- [ ] Self-training on unlabeled ACDC train images, then reference-guided pseudo-labels.
- [ ] One ACDC test-server submission, since ACDC val shares drives with the targets.
- [ ] Ask the coach whether colour jitter should join every run, given observation 3.

---

## 2026-11-06 — What does FDA fix?

Run on: local RX 9070, fp32. Scripts: `run_experiments.sh` section 8, `train.py`, `evaluate_runs.py`.
Results: `runs/{fda_mean,fda_ref}_s{0..2}`, `runs/batch_2026-11-06_fda_diagnostics.log`.

**Question.** FDA gained +6.3 on ACDC, but that gain barely depends on the condition, and Cityscapes
is darker and greener than even ACDC's clear-weather photos. Does FDA fix the weather or the camera?

**Setup, fixed before training.** Everything as in `fda`, with one change per run:

- `fda_ref`: the targets are the 1600 clear-weather references of ACDC train, so they show ACDC's
  recording setup without adverse weather.
- `fda_mean`: β = 0, so only the target's mean colour is copied, as one constant shift per channel.
- 3 seeds each (0–2), and no more whatever the result: these are diagnostics, not headline numbers.

**How we will read it, fixed before training.** We compare the 3-seed mean on ACDC val, all conditions,
half size, final step, with the 5-seed `plain` (35.6) and `fda` (41.9). p-values are descriptive.

| Gain over `plain` | Reading for `fda_ref` | Reading for `fda_mean` |
| --- | --- | --- |
| At least +4.2 (2/3 of the FDA gain) | Weather in the targets is not needed | Global colour is enough |
| Between +2.1 and +4.2 | Both matter | Global colour is part of it |
| At most +2.1 (1/3 of the FDA gain) | The adverse look is what helps | The low-frequency structure is what helps |

### Result

Both diagnostics land in the top row of the table fixed before training:

| Run | ACDC half, all | Gain over `plain` (35.6) | Reading |
| --- | --- | --- | --- |
| `fda_ref` | 41.5 ± 0.7 | +5.9 | Weather in the targets is not needed |
| `fda_mean` | 42.3 ± 0.2 | +6.7 | Global colour is enough |

So the FDA gain on ACDC needs neither adverse weather in the targets nor anything finer than one
mean colour per image. The primary FDA tests of the previous entry stand; what changes is the explanation.
Per seed on ACDC half: `fda_mean` 42.1, 42.5, 42.2; `fda_ref` 41.5, 42.2, 40.9.

All numbers, final step, mean ± std (seeds in brackets):

| Test set | `plain` (5) | `fda` (5) | `fda_mean` (3) | `fda_ref` (3) | `weather_fda` (5) |
| --- | --- | --- | --- | --- | --- |
| ACDC half, all | 35.6 ± 0.7 | 41.9 ± 0.6 | 42.3 ± 0.2 | 41.5 ± 0.7 | 42.4 ± 0.7 |
| ACDC half, fog | 50.5 ± 0.9 | 58.6 ± 0.7 | 58.8 ± 0.7 | 58.5 ± 1.0 | 57.5 ± 1.1 |
| ACDC half, night | 15.9 ± 0.4 | 23.1 ± 0.6 | 22.7 ± 0.5 | 22.6 ± 0.9 | 23.1 ± 0.5 |
| ACDC half, rain | 38.9 ± 0.6 | 43.6 ± 0.3 | 43.9 ± 0.4 | 43.0 ± 0.3 | 45.8 ± 0.9 |
| ACDC half, snow | 36.2 ± 1.0 | 43.1 ± 0.7 | 43.3 ± 0.7 | 42.9 ± 0.9 | 43.3 ± 0.7 |
| ACDC half, safety | 35.8 ± 0.4 | 44.7 ± 0.3 | 43.7 ± 0.3 | 44.1 ± 0.2 | 44.1 ± 0.9 |
| ACDC full, all | 29.7 ± 1.0 | 31.9 ± 0.8 | 35.2 ± 0.5 | 31.4 ± 0.3 | 35.6 ± 0.5 |
| ACDC full, fog | 41.0 ± 1.4 | 41.9 ± 1.3 | 47.9 ± 0.7 | 41.3 ± 0.3 | 46.3 ± 1.4 |
| ACDC full, night | 10.8 ± 0.3 | 15.4 ± 0.7 | 16.4 ± 0.4 | 15.5 ± 1.1 | 19.0 ± 0.7 |
| ACDC full, rain | 37.2 ± 1.7 | 38.2 ± 0.9 | 42.7 ± 0.5 | 37.3 ± 0.2 | 41.0 ± 0.8 |
| ACDC full, snow | 29.1 ± 0.9 | 32.7 ± 1.1 | 34.9 ± 0.6 | 32.2 ± 1.0 | 37.2 ± 0.4 |
| Foggy Driving, all | 35.2 ± 0.4 | 37.6 ± 0.9 | 39.4 ± 0.4 | 37.8 ± 1.0 | 40.1 ± 0.8 |
| Foggy Driving half, all | 36.5 ± 0.2 | 40.0 ± 0.3 | 39.4 ± 0.5 | 40.1 ± 0.5 | 40.8 ± 0.4 |
| Foggy Driving, fine | 33.1 ± 0.6 | 38.8 ± 1.0 | 39.1 ± 0.2 | 39.2 ± 0.5 | 41.7 ± 0.9 |
| Foggy Driving, coarse | 33.8 ± 0.6 | 33.1 ± 0.6 | 35.4 ± 0.8 | 32.8 ± 0.7 | 35.4 ± 2.0 |
| Foggy Driving, safety | 45.9 ± 0.6 | 49.4 ± 0.9 | 49.7 ± 0.8 | 48.9 ± 1.1 | 53.4 ± 0.5 |
| BDD100K night | 10.4 ± 0.7 | 11.4 ± 0.7 | 13.1 ± 1.3 | 11.2 ± 0.9 | 18.2 ± 0.4 |
| BDD100K rain | 25.1 ± 0.7 | 25.4 ± 0.7 | 26.9 ± 0.8 | 25.0 ± 0.9 | 31.9 ± 0.6 |
| BDD100K snow | 28.3 ± 0.5 | 29.6 ± 0.6 | 29.8 ± 0.3 | 29.1 ± 0.5 | 32.5 ± 0.6 |
| BDD100K clear | 33.6 ± 0.5 | 34.2 ± 0.6 | 34.6 ± 0.8 | 33.7 ± 0.8 | 37.8 ± 0.5 |
| Cityscapes val | 68.9 ± 0.2 | 67.8 ± 0.1 | 68.4 ± 0.1 | 67.7 ± 0.0 | 66.8 ± 0.3 |

**Checks.**

- Saved settings: `fda_mean` has β [0, 0] and `acdc:train`; `fda_ref` has β [0.005, 0.02] and
  `acdc:train:ref`. Each run applied the effect to 7942–8036 of its 16000 crops.
- Re-evaluating `fda_mean_s1` and `fda_ref_s0` from `last.pth`, at half and full size, reproduced all
  20 logged ACDC keys exactly. That includes the large gap in full-size sky (70.5 against 46.0).
- On four real image pairs, β = 0 gave exactly one constant per channel on unclipped pixels, equal to
  the rounded difference of the means. 0–4% of pixels clipped.
- No early peak: `fda_mean` scored 41.4–42.5 on ACDC at step 500 and 42.1–42.5 at step 2000;
  `fda_ref` 41.0–41.6 and 40.9–42.2.

**What `fda_mean` actually does to a crop.** Per-image mean colour, 400 evenly spaced images, sRGB 0–255:

| Set | Mean R, G, B | Std across images | Brightness 5–95% |
| --- | --- | --- | --- |
| Cityscapes train | 73, 83, 73 | 12, 11, 10 | 57–92 |
| ACDC train, adverse | 106, 101, 99 | 32, 35, 41 | 39–143 |
| ACDC train, clear references | 109, 109, 110 | 19, 19, 21 | 74–137 |

The shift (ACDC adverse minus Cityscapes, over random pairs of whole images) averages +33, +18, +27.
Its brightness part runs from −42 to +72 (5–95%). What remains per channel after removing brightness
has a std of only 7, 2 and 8. So `fda_mean` is mostly a random brightness shift centred on about +26,
with a small tint away from green.

**Per class, `plain` / `fda` / `fda_mean` / `fda_ref`.**

| Class | ACDC half | ACDC full |
| --- | --- | --- |
| sky | 76.2 / 77.8 / 79.8 / 77.6 | 59.7 / 46.7 / 66.2 / 48.4 |
| building | 60.7 / 64.9 / 69.0 / 65.2 | 46.8 / 41.6 / 52.8 / 43.9 |
| road | 73.5 / 76.6 / 79.9 / 76.4 | 65.2 / 68.0 / 74.0 / 64.3 |
| bus | 19.2 / 18.1 / 17.7 / 16.9 | 11.9 / 7.3 / 12.2 / 6.2 |
| person | 22.2 / 39.0 / 36.5 / 38.1 | 28.9 / 33.6 / 33.3 / 33.0 |
| rider | 12.1 / 17.1 / 13.5 / 16.4 | 17.4 / 17.3 / 18.9 / 16.2 |

**Observations.**

1. `fda_ref` stays within 0.9 of `fda` on all 21 rows. Replacing adverse targets by clear ones changes
   nothing we can measure, on any test set.
2. `fda_mean` is the better of the two at full size: 35.2 against 31.9 on ACDC (+3.3, p 0.0003), a tie with
   `weather_fda` (35.6) using far less machinery. It also beats `fda` on Foggy Driving at native size
   (+1.9, p 0.009) and on Cityscapes val (+0.6, p 0.0002).
3. The full-size losses of FDA (sky −13.0, building −5.3, bus −4.5 against `plain`) appear in `fda_ref` too
   and are gone in `fda_mean`. They therefore come with the bands above the mean, whatever the target.
   Half size shows no such loss. The cause is untested. Those bands add nothing on ACDC half either
   (`fda_mean` − `fda` +0.3, p 0.28).
4. Mean colour may lose something on small safety classes at half size: safety mIoU 43.7 against 44.7
   (p 0.01), person 36.5 against 39.0, rider 13.5 against 17.1. At full size it does not (person 33.3
   against 33.6, rider 18.9 against 17.3), so we claim nothing either way.
5. Synthetic weather adds what neither diagnostic has. `weather_fda` still leads on every BDD100K row
   (night 18.2 against 13.1, rain 31.9 against 26.9), Foggy Driving fine and safety, and ACDC full night
   and snow. Its target-specific half is the part that turns out to be simple.
6. The rule was fixed for half size only, and we read it only there. At full size `fda` itself gains just
   +2.2, so its thresholds do not transfer.

**What this does not show.**

- It does not prove "camera, not weather". `fda_ref` rules out weather in the targets, but `fda_mean` copies
  means of adverse images, so its shifts include what weather does to brightness. Each run suffices alone;
  neither isolates the camera.
- `plain` has no photometric augmentation at all, only crops and flips. The gain may be what any
  brightness or colour augmentation gives, with no ACDC images. We have not tested this. If it holds, FDA
  was filling a gap in our baseline rather than adapting to ACDC, and every model here that lacks
  such augmentation is a weak reference.
- We do not know how the shift helps. BatchNorm statistics update during training, so shifted crops
  change them as well as the weights. `--freeze-bn` could separate the two; not run.

### Next

- [x] Control with ordinary random brightness and colour jitter, no ACDC images, 3 seeds. It decides
      whether FDA's gain depends on the target at all, and what the fair baseline for self-training is.
- [ ] Check whether synthetic weather plus mean colour matches `weather_fda`, which is simpler to explain.
- [ ] Self-training on unlabeled ACDC train images, then reference-guided pseudo-labels.
- [ ] One ACDC test-server submission, since ACDC val shares drives with the targets.

---

## 2026-11-05 — FDA with real ACDC images as targets

Run on: local RX 9070, fp32. Scripts: `run_experiments.sh` section 7, `weather.py`, `train.py
--fda-targets`, `show_fda.py`, `evaluate_runs.py`. Results: `runs/{fda,weather_fda}_s{0..4}`,
`runs/batch_2026-11-05_fda.log`. Figure: `results/fda_examples.jpg`.

**Question.** Does copying the look of real ACDC images help, alone or next to the synthetic
weather? Unlike the synthetic effects, this uses real target images, but no target labels.

**Setup, fixed before training.**

- FDA here is the image swap only (Yang & Soatto 2020): the low-frequency amplitude of a target
  replaces the source's, and the phase stays. No entropy loss and no multi-band ensemble.
- Targets: the 1600 ACDC train images, all four conditions. No labels. ACDC val is never a target.
- A random 512×512 window of the target is used, not a resized image, so both have the same pixel
  scale. The old code squeezed 960×540 into a square.
- β is uniform in 0.005–0.02, a half-width of 2–10 px on a 512 crop. The 10-24 range went up to 0.05
  and had not been checked on real targets. In `show_fda.py`, flat regions turn blotchy from about
  0.03, so we narrowed it from the images alone. β is not tuned on any score.
- p = 0.5 and one effect per crop; everything else as before. `fda` uses FDA alone. `weather_fda`
  uses fog, night, rain, snow and FDA, 10% of crops each. Seeds 0–4, compared with the existing
  `plain` and `weather_fixed` runs.

**Analysis fixed before training.**

- Two primary tests on ACDC val, all conditions, half size, final step, Welch 5 against 5 seeds,
  each at α = 0.025 (Bonferroni for two tests):
  1. `fda` − `plain`: does FDA help on its own?
  2. `weather_fda` − `weather_fixed`: does FDA add to the synthetic weather?
- `fda` − `weather_fixed` and everything else are secondary, descriptive and uncorrected.
- We stop at 5 seeds whatever the result.
- ACDC val has already been used for every earlier comparison, so it is no longer a fresh test set.

**Known limits.**

- ACDC train and val share no images, but they do share drives: 15 of the 21 per-condition val
  recordings also appear in train. An FDA gain on ACDC val may therefore flatter new drives.
  Foggy Driving and BDD100K are not targets, so gains there would be generalisation.
- A 60-step timing run with the old β range printed one ACDC fog score. It decided nothing.

### Result

**Both primary tests pass, by far more than any earlier method.** `fda` beats `plain` by +6.3 on ACDC
val (41.9 ± 0.6 against 35.6 ± 0.7, p = 3 × 10⁻⁷). `weather_fda` beats `weather_fixed` by +5.3
(42.4 ± 0.7 against 37.1 ± 0.7, p = 2 × 10⁻⁶). `weather_fda` also beats `weather_fixed` on all 21
rows below and is the best model on 18 of them. The batch took 1 h 47 min (18:39–20:26).

The cause is still open: the gain may come more from the camera than from the weather (see below).

Mean ± std over 5 seeds, final step. Only the first row holds the two primary tests. All other
p-values are uncorrected and descriptive.

| Set | source | `plain` | `weather_fixed` | `fda` | `weather_fda` | `fda` − `plain` | p | `weather_fda` − `weather_fixed` | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **ACDC all, half size (primary)** | 33.4 | 35.6 ± 0.7 | 37.1 ± 0.7 | 41.9 ± 0.6 | **42.4** ± 0.7 | +6.3 | < 0.001 | +5.3 | < 0.001 |
| ACDC fog, half | 48.2 | 50.5 ± 0.9 | 52.0 ± 1.5 | **58.6** ± 0.7 | 57.5 ± 1.1 | +8.1 | < 0.001 | +5.6 | < 0.001 |
| ACDC night, half | 15.6 | 15.9 ± 0.4 | 18.3 ± 0.2 | 23.1 ± 0.6 | **23.1** ± 0.5 | +7.2 | < 0.001 | +4.9 | < 0.001 |
| ACDC rain, half | 38.2 | 38.9 ± 0.6 | 41.2 ± 1.4 | 43.6 ± 0.3 | **45.8** ± 0.9 | +4.7 | < 0.001 | +4.6 | < 0.001 |
| ACDC snow, half | 31.9 | 36.2 ± 1.0 | 36.6 ± 0.6 | 43.1 ± 0.7 | **43.3** ± 0.7 | +6.9 | < 0.001 | +6.6 | < 0.001 |
| ACDC safety, half | 35.6 | 35.8 ± 0.4 | 39.3 ± 1.9 | **44.7** ± 0.3 | 44.1 ± 0.9 | +8.9 | < 0.001 | +4.8 | 0.002 |
| ACDC all, full size | 30.3 | 29.7 ± 1.0 | 31.5 ± 1.1 | 31.9 ± 0.8 | **35.6** ± 0.5 | +2.2 | 0.004 | +4.1 | < 0.001 |
| ACDC fog, full | 42.9 | 41.0 ± 1.4 | 43.2 ± 2.1 | 41.9 ± 1.3 | **46.3** ± 1.4 | +1.0 | 0.31 | +3.2 | 0.03 |
| ACDC night, full | 11.5 | 10.8 ± 0.3 | 14.7 ± 0.6 | 15.4 ± 0.7 | **19.0** ± 0.7 | +4.7 | < 0.001 | +4.3 | < 0.001 |
| ACDC rain, full | 36.8 | 37.2 ± 1.7 | 35.2 ± 1.3 | 38.2 ± 0.9 | **41.0** ± 0.8 | +0.9 | 0.33 | +5.8 | < 0.001 |
| ACDC snow, full | 28.7 | 29.1 ± 0.9 | 32.6 ± 1.5 | 32.7 ± 1.1 | **37.2** ± 0.4 | +3.6 | < 0.001 | +4.6 | 0.002 |
| Foggy Driving all | 37.7 | 35.2 ± 0.4 | 37.6 ± 0.5 | 37.6 ± 0.9 | **40.1** ± 0.8 | +2.4 | 0.003 | +2.5 | < 0.001 |
| Foggy Driving all, half size | 34.9 | 36.5 ± 0.2 | 37.6 ± 0.4 | 40.0 ± 0.3 | **40.8** ± 0.4 | +3.5 | < 0.001 | +3.2 | < 0.001 |
| Foggy Driving fine | 37.5 | 33.1 ± 0.6 | 39.3 ± 0.7 | 38.8 ± 1.0 | **41.7** ± 0.9 | +5.7 | < 0.001 | +2.4 | 0.002 |
| Foggy Driving coarse | 33.4 | 33.8 ± 0.6 | 33.0 ± 1.2 | 33.1 ± 0.6 | **35.4** ± 2.0 | −0.7 | 0.12 | +2.4 | 0.06 |
| Foggy Driving safety | 49.6 | 45.9 ± 0.6 | 50.5 ± 1.2 | 49.4 ± 0.9 | **53.4** ± 0.5 | +3.5 | < 0.001 | +2.9 | 0.004 |
| BDD100K night | 6.5 | 10.4 ± 0.7 | 16.0 ± 0.7 | 11.4 ± 0.7 | **18.2** ± 0.4 | +1.1 | 0.04 | +2.2 | < 0.001 |
| BDD100K rain | 22.2 | 25.1 ± 0.7 | 29.3 ± 0.5 | 25.4 ± 0.7 | **31.9** ± 0.6 | +0.3 | 0.49 | +2.5 | < 0.001 |
| BDD100K snow | 24.2 | 28.3 ± 0.5 | 30.1 ± 0.4 | 29.6 ± 0.6 | **32.5** ± 0.6 | +1.3 | 0.005 | +2.3 | < 0.001 |
| BDD100K clear | 29.0 | 33.6 ± 0.5 | 35.8 ± 0.4 | 34.2 ± 0.6 | **37.8** ± 0.5 | +0.5 | 0.18 | +2.0 | < 0.001 |
| Cityscapes val | 66.0 | **68.9** ± 0.2 | 66.4 ± 0.1 | 67.8 ± 0.1 | 66.8 ± 0.3 | −1.1 | < 0.001 | +0.4 | 0.02 |

### Checks

The gain is much larger than anything before it, so we checked for mistakes first.

- **No leak:** on the real index the targets are 1600 files, all ACDC train, and none shares a file
  name with val. FDA also copies no labels and no phase, so a target carries no scene content.
- **Right runs:** the logs show 401 FDA crops of 800 in the last `fda_s0` block and 81 of 800 in
  `weather_fda_s0`. The saved arguments are right too.
- **Same scores again:** re-evaluating `plain_s0`, `fda_s1` and `weather_fda_s2` from `last.pth`
  reproduced all five ACDC keys exactly.

### Per-class IoU (5 seeds)

- **`fda` − `plain`, half size:**
  - Gains: person +16.8, car +11.4, sidewalk +10.6, wall +10.6.
  - The only loss: bus −1.1.
- **`fda` − `plain`, full size:**
  - Gains: sidewalk +9.6, pole +8.1, traffic sign +7.6.
  - Losses: sky −13.0, building −5.3, bus −4.5.
- **`weather_fda` − `weather_fixed`:**
  - Half size: train +14.5, car +11.4, building +9.4, person +9.0. The worst class is sky −1.0.
  - Full size: car +16.9, person +12.5. The worst class is sky −3.0.

### Observations

1. **The gain barely depends on the condition.** `fda` − `plain` is +8.1 on fog, +7.2 on night, +4.7
   on rain and +6.9 on snow, though only a quarter of targets show each condition.
2. **More FDA does not mean more gain.** `weather_fda` applies FDA to 10% of crops and `fda` to 50%,
   yet they tie on ACDC at half size (42.4 against 41.9, p = 0.30).
3. **FDA alone stays close to its targets.** It adds only +0.3 to +1.3 on BDD100K, which it never saw.
   On Foggy Driving it adds +2.4 at native size and +3.5 at half size.
4. **The two methods add up.** At half size on ACDC they tie, but at full size `weather_fda` is +3.7
   above `fda` (p < 0.001). On BDD100K night it is +6.8 above (p < 0.001).
5. **FDA shrinks at full size.** `fda` gains +6.3 at half size but only +2.2 at full size, where sky
   loses 13.0. The combination holds up better (+5.3 and +4.1 against `weather_fixed`).
6. **There is no early peak.** `fda` and `weather_fda` already score 40.4–42.6 at step 500 and stay
   there (41.4–43.2 at step 2000). `weather_fixed` fell from 38–40 to 37 in seeds 3–4.
7. **The clear-weather cost falls.** Against `plain`, Cityscapes val loses 1.1 with `fda` and 2.0 with
   `weather_fda`, against 2.5 with `weather_fixed`.

### Is this weather or camera?

Pixel statistics, computed image by image on 150 images per set. Brightness and contrast are the
mean and within-image std of luma (0–255); green excess is G − (R + B) / 2.

| Set | Brightness | Contrast | Green excess |
| --- | --- | --- | --- |
| Cityscapes train | 79.5 | 46.0 | +10.2 |
| ACDC clear-weather references, per condition | 95.5–124.5 | 58.4–64.5 | −2.2 to +0.7 |
| ACDC train fog / rain / snow | 126.6 / 106.5 / 127.0 | 61.9 / 74.8 / 59.1 | −2.0 / −1.0 / −2.4 |
| ACDC train night | 48.3 | 37.2 | −0.8 |
| Foggy Driving | 134.6 | 56.3 | +1.2 |
| BDD100K clear | 103.6 | 60.4 | +6.9 |

Cityscapes is dark, green and low in contrast, even compared with ACDC's clear-weather photos.
**Hypothesis, untested:** much of the FDA gain corrects that camera difference, not the weather. It
fits observations 1 and 2. It would also mean part of the Cityscapes → ACDC gap has nothing to do
with weather. Two runs would test it, and only the second needs new code:

- FDA with `--fda-beta 0 0`: only the mean colour of the target is copied.
- FDA with ACDC's clear-weather references as targets: the same camera, without the weather.

### Next

- [x] FDA with the mean colour only, and with clear-weather references as targets.
- [ ] Self-training on unlabeled ACDC train images, then reference-guided pseudo-labels.
- [ ] One ACDC test-server submission, since ACDC val shares drives with the targets.

---

## 2026-11-05 — Two more seeds on the main comparison

Run on: local RX 9070, fp32. Scripts: `run_experiments.sh` section 6, `evaluate_runs.py`.
Results: `runs/{plain,weather_fixed}_s{3,4}`, `runs/batch_2026-11-05_seeds.log`.

**Analysis fixed before these runs finished.**

- Same settings as seeds 0–2. Only the seed changes.
- Primary comparison: ACDC val, all conditions, half size, `weather_fixed` − `plain`, final step,
  Welch t-test on 5 against 5 seeds.
- Everything else (conditions, full size, safety mIoU, other datasets) is secondary and
  descriptive, with uncorrected p-values.
- We chose to add seeds after seeing p = 0.09 at 3 seeds, which slightly raises the chance of a
  false positive. So we report the 3-seed and 5-seed results together, and stop at 5 seeds
  whatever the result.

**Result.** The primary comparison is now significant: +1.5 mIoU on ACDC val, p = 0.007 (35.6 ± 0.7
against 37.1 ± 0.7). The gain itself did not move (+1.54 at 3 seeds, +1.52 at 5). The p-value fell
because the estimate got tighter. It also passes a Bonferroni limit for the two looks (0.025).
Use these numbers from now on; they replace the 3-seed tables in the 11-01 and 11-05 entries.

### Main comparison (mean ± std over 5 seeds, final step)

Differences come from unrounded means, so a few differ by 0.1 from the rounded columns. p3 and p5
are Welch t-tests at 3 and 5 seeds. Only the first ACDC row is the primary test; the rest are
uncorrected and descriptive.

| Set | source | `plain` | `weather_fixed` | Difference | p3 | p5 |
| --- | --- | --- | --- | --- | --- | --- |
| **ACDC all, half size (primary)** | 33.4 | 35.6 ± 0.7 | **37.1** ± 0.7 | **+1.5** | 0.09 | **0.007** |
| ACDC fog, half | 48.2 | 50.5 ± 0.9 | **52.0** ± 1.5 | +1.5 | 0.39 | 0.11 |
| ACDC night, half | 15.6 | 15.9 ± 0.4 | **18.3** ± 0.2 | +2.4 | < 0.001 | < 0.001 |
| ACDC rain, half | 38.2 | 38.9 ± 0.6 | **41.2** ± 1.4 | +2.3 | 0.13 | 0.02 |
| ACDC snow, half | 31.9 | 36.2 ± 1.0 | **36.6** ± 0.6 | +0.5 | 0.41 | 0.40 |
| ACDC safety, half | 35.6 | 35.8 ± 0.4 | **39.3** ± 1.9 | +3.4 | 0.07 | 0.01 |
| ACDC all, full size | 30.3 | 29.7 ± 1.0 | **31.5** ± 1.1 | +1.7 | 0.15 | 0.03 |
| ACDC fog, full | 42.9 | 41.0 ± 1.4 | **43.2** ± 2.1 | +2.2 | 0.34 | 0.10 |
| ACDC night, full | 11.5 | 10.8 ± 0.3 | **14.7** ± 0.6 | +3.9 | 0.003 | < 0.001 |
| ACDC rain, full | 36.8 | **37.2** ± 1.7 | 35.2 ± 1.3 | −2.1 | 0.26 | 0.06 |
| ACDC snow, full | 28.7 | 29.1 ± 0.9 | **32.6** ± 1.5 | +3.4 | 0.07 | 0.004 |
| Foggy Driving all | **37.7** | 35.2 ± 0.4 | 37.6 ± 0.5 | +2.4 | 0.005 | < 0.001 |
| Foggy Driving all, half size | 34.9 | 36.5 ± 0.2 | **37.6** ± 0.4 | +1.1 | 0.01 | 0.001 |
| Foggy Driving fine | 37.5 | 33.1 ± 0.6 | **39.3** ± 0.7 | +6.2 | < 0.001 | < 0.001 |
| Foggy Driving coarse | 33.4 | **33.8** ± 0.6 | 33.0 ± 1.2 | −0.8 | 0.13 | 0.25 |
| Foggy Driving safety | 49.6 | 45.9 ± 0.6 | **50.5** ± 1.2 | +4.6 | 0.007 | < 0.001 |
| BDD100K night | 6.5 | 10.4 ± 0.7 | **16.0** ± 0.7 | +5.6 | < 0.001 | < 0.001 |
| BDD100K rain | 22.2 | 25.1 ± 0.7 | **29.3** ± 0.5 | +4.2 | 0.002 | < 0.001 |
| BDD100K snow | 24.2 | 28.3 ± 0.5 | **30.1** ± 0.4 | +1.8 | 0.008 | < 0.001 |
| BDD100K clear | 29.0 | 33.6 ± 0.5 | **35.8** ± 0.4 | +2.2 | 0.01 | < 0.001 |
| Cityscapes val | 66.0 | **68.9** ± 0.2 | 66.4 ± 0.1 | −2.5 | 0.001 | < 0.001 |

### Per-class IoU, weather_fixed − plain (5 seeds)

- **Half size:**
  - Gains: pole +7.1, person +6.9, traffic light +6.0.
  - Losses: train −14.1, building −3.0, vegetation −2.5.
- **Full size:**
  - Gains: traffic light +12.2, pole +10.1, traffic sign +10.0.
  - Losses: sky −16.3, car −6.9, building −6.5.

### Observations

1. **The 3-seed night p-value was too optimistic, as we suspected.** The plain seed std on ACDC
   night went from 0.05 to 0.4, and t from 71 to 13. The gain stayed at +2.4 and is still clear.
2. **Rain and snow depend on image size, in opposite directions.** Rain is +2.3 at half size and
   −2.1 at full size. Snow is +0.5 at half size and +3.4 at full size.
3. **Night is the most reliable gain.** All five weather seeds beat all five plain seeds on ACDC
   night and BDD100K night, at both ACDC sizes.
4. **The two evaluation paths agree.** Seeds 3–4 were evaluated during training, seeds 0–2 by
   `evaluate_runs.py`. Re-evaluating two of the new runs the second way gave identical scores
   (difference below 0.00005 on all five ACDC keys).
5. **Single effects are still seed 0 only.** On the mean of 5 seeds, the all-four model on ACDC half
   size (37.1) is close to rain alone (37.3), but that compares a mean with one run.

### Next

- [x] Update the intermediate update doc with the 5-seed numbers.
- [x] FDA with ACDC train images as targets.
- [ ] Self-training on unlabeled ACDC train images, then reference-guided pseudo-labels.

---

## 2026-11-05 — ACDC arrived: weather helps most at night; the overall gain is not yet significant

Run on: local RX 9070, fp32. Scripts: `prepare_data.py --acdc`, `evaluate_runs.py`, `summarize_runs.py`.
Results: `runs/*/log.jsonl`, table in `results/summary.md`. No new training: the existing final
checkpoints were evaluated on ACDC val (406 images).

**Result.** On ACDC val, `weather_fixed` beats `plain` by 1.5 mIoU at half size and 1.9 at full
size, but neither is significant with 3 seeds (p = 0.09 and 0.15). Night is the clear win: +2.4
at half size and +4.1 at full size (p < 0.01 at both). Rain alone does as well as all four effects.

### Data

| Item | Value |
| --- | --- |
| Source | `https://acdc.vision.ee.ethz.ch/download`, downloaded in the browser pane after the user logged in |
| Files (MD5 matches the site) | `LAB/final/gt_trainval.zip`: 133,426,176 bytes, `54cf06e3f2d8a8c5d297dc55aa107cee`. `LAB/final/rgb_anon_trainvaltest.zip`: 16,742,344,108 bytes, `3350587a08502b4dfee47750bfd2a052` |
| Unzipped | `~/datasets/acdc/{gt,rgb_anon}`: 4006 adverse images and 4006 clear-weather references |
| Half size | `prepare_data.py --acdc ~/datasets/acdc --out ~/datasets/prepared`: 960×540, train 1600, val 406, test 2000, all with references |
| Full size | `--scale 1.0 --splits val` into `~/datasets/prepared_acdc_full`: 1920×1080, val 406 |

Download note: the browser pane saves to `C:\Users\cmh68\Downloads` and gives a file its final
name about 2 minutes after the start, even while it is still writing. Our first watcher moved
the images zip at that moment and got a 7.05 GB fragment, now
`LAB/final/rgb_anon_trainvaltest.zip.partial` (useless, can go to the Recycle Bin). The second
attempt waited for a stable size and checked the MD5 before moving.

### Main comparison (mean ± std over 3 seeds, final step)

| Size | Model | All | Fog (100) | Night (106) | Rain (100) | Snow (100) |
| --- | --- | --- | --- | --- | --- | --- |
| half | source | 33.4 | 48.2 | 15.6 | 38.2 | 31.9 |
| half | `plain` | 35.6 ± 0.3 | 50.6 ± 0.4 | 16.0 ± 0.0 | 39.0 ± 0.3 | 36.0 ± 0.9 |
| half | `weather_fixed` | **37.2** ± 0.9 | **51.7** ± 1.7 | **18.4** ± 0.0 | **41.4** ± 1.7 | **36.7** ± 0.8 |
| half | weather − plain (p) | +1.5 (0.09) | +1.1 (0.39) | +2.4 (< 0.001) | +2.4 (0.13) | +0.6 (0.41) |
| full | source | 30.3 | 42.9 | 11.5 | 36.8 | 28.7 |
| full | `plain` | 29.7 ± 1.1 | 40.8 ± 1.6 | 10.8 ± 0.2 | **37.4** ± 1.9 | 28.9 ± 1.1 |
| full | `weather_fixed` | **31.6** ± 1.4 | **42.9** ± 2.7 | **14.9** ± 0.6 | 35.5 ± 1.6 | **32.6** ± 2.1 |
| full | weather − plain (p) | +1.9 (0.15) | +2.1 (0.34) | +4.1 (0.003) | −1.9 (0.26) | +3.7 (0.07) |

Safety mIoU at half size: source 35.6, plain 36.0 ± 0.6, weather_fixed 39.9 ± 2.1 (+4.0, p = 0.07).
The p-values are Welch t-tests on 3 against 3 seeds, without correction for testing 11 columns.
ACDC night has almost no seed variance, so its p-values are probably too optimistic.

### Single effects (seed 0; plain and all four are 3-seed means)

| Effects in training | All, half | Fog | Night | Rain | Snow | All, full |
| --- | --- | --- | --- | --- | --- | --- |
| none (`plain`) | 35.6 | 50.6 | 16.0 | 39.0 | 36.0 | 29.7 |
| fog (fixed depth) | 32.3 | 46.6 | 14.3 | 35.2 | 32.1 | 24.4 |
| fog, β ≤ 0.02 (fixed depth) | 32.9 | 48.0 | 14.2 | 36.1 | 32.4 | 24.6 |
| night (v2) | 32.4 | 47.6 | 13.8 | 37.0 | 33.5 | 28.1 |
| night_simple | 30.9 | 45.7 | 12.6 | 36.2 | 32.0 | 26.1 |
| rain | **37.3** | **53.5** | 18.1 | 38.6 | **37.4** | **34.0** |
| snow | 36.4 | 49.9 | 15.8 | 39.0 | 38.6 | 30.4 |
| all four (`weather_fixed`) | 37.2 | 51.7 | **18.4** | **41.4** | 36.7 | 31.6 |

### Per-class IoU, weather_fixed − plain

- **Half size:**
  - Gains: person +8.6, pole +7.5, traffic light +6.1.
  - Losses: train −14.0, vegetation −2.8, building −2.6.
- **Full size:**
  - Gains: traffic light +13.0, traffic sign +10.7, pole +10.6.
  - Losses: sky −16.4, building −6.2, rider −5.9.

### Observations

1. **Rain alone matches the combination on ACDC** (37.3 against 37.2 at half size, 34.0 against
   31.6 at full size, one seed). The 11-01 claim that no single effect matches the combination
   holds on BDD100K night and rain, not on ACDC.
2. **Condition-matched effects do not help their own condition.**
   - Fog alone is below plain on ACDC fog (46.6–48.0 against 50.6).
   - Night alone is below plain on ACDC night (13.8 against 16.0 at half size, 10.7 against 10.8 at
     full size), although it helped on BDD100K night (+2.7).
3. **ACDC scores higher at half size than at full size, for every model.**
   - That is the opposite of Cityscapes val (source 66.0 at half size, 72.1 at full size). It also
     contradicts the 11-01 explanation that the source model is best at native size because it was
     trained at full resolution. That explanation does not generalise.
   - For the source model, sky is about half of the drop in mIoU (74.9 at half size, 45.9 at full
     size). Building (54.5 against 41.8) is about a fifth.
   - The dilated-conv patch is not the cause: on real ACDC images, patched and native outputs agree
     at both sizes (max difference 8e-6, 100% same labels).
   - The cause is not tested. Large flat regions exceeding the receptive field is a guess.

### Next

- [x] Update the intermediate update doc: ACDC is no longer pending, and the claims on single
  effects and resolution changed.
- [x] More seeds for the ACDC main comparison (5 instead of 3), to settle the +1.5. See the entry
  above: +1.5, p = 0.007.
- [ ] Self-training on unlabeled ACDC train images; reference-guided pseudo-labels are now possible.
- [x] FDA with ACDC train images as targets.

---

## 2026-11-01 — Main comparison rerun on the fixed depth: same result (use these numbers)

Run on: local RX 9070, fp32. Script: `run_experiments.sh` section 5 (`weather_fixed_s0–s2`,
14:49–15:19). The settings are those of `weather_s*`; only the depth maps differ (entry below).

**Result.** The fixed depth changes nothing beyond noise. `weather_fixed` differs from
`weather` by at most 1.0 on any column, within the seed std of the old runs. **From now on
the report uses `weather_fixed` against `plain`.** Plain does not use depth, so it needs no
rerun.

| Model (3 seeds, final step) | Cityscapes val | FD all | FD fine | FD coarse | FD safety | FD all, half size | BDD night | BDD rain | BDD snow | BDD clear |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| source (no fine-tuning) | 66.0 | 37.7 | 37.5 | 33.4 | 49.6 | 34.9 | 6.5 | 22.2 | 24.2 | 29.0 |
| `plain` | **68.8** ± 0.2 | 35.0 ± 0.5 | 33.0 ± 0.8 | **33.6** ± 0.8 | 46.0 ± 0.7 | 36.6 ± 0.3 | 10.1 ± 0.8 | 24.9 ± 0.8 | 28.1 ± 0.4 | 33.6 ± 0.7 |
| `weather` (old depth) | 66.5 ± 0.1 | 38.2 ± 0.8 | 39.9 ± 0.7 | 33.5 ± 0.9 | 50.9 ± 0.9 | 37.8 ± 0.3 | 16.4 ± 0.2 | 29.6 ± 0.9 | 30.2 ± 0.4 | 35.9 ± 0.3 |
| **`weather_fixed`** | 66.5 ± 0.0 | **37.6** ± 0.2 | **39.7** ± 0.5 | 32.5 ± 0.2 | **51.1** ± 1.2 | **37.6** ± 0.3 | **16.3** ± 0.5 | **29.4** ± 0.7 | **30.1** ± 0.5 | **35.8** ± 0.4 |
| weather_fixed − plain | −2.3 | +2.6 | +6.7 | −1.1 | +5.1 | +1.0 | +6.2 | +4.5 | +2.0 | +2.2 |

- **Significance:** Welch's t-test with 3 against 3 seeds on the rounded means and stds.
  - Foggy Driving all: t ≈ 8.
  - BDD night: t ≈ 11.
  - Half-size Foggy Driving: t ≈ 4 (about 4 degrees of freedom, p ≈ 0.02).
- **Early peak again:** the Foggy Driving peak is at step 500 in all three runs (40.2, 38.7, 40.2), as in the old runs. Not used for reporting.
- **Single-effect runs still use the old depth.** Only fog and night (v2, for the headlight falloff) use depth. Fog-only was rerun (entry below); night-only was not.

---

## 2026-11-01 — Why does synthetic fog alone hurt? Not the density, not a depth bug we found and fixed

Run on: local RX 9070, fp32. Scripts: `run_experiments.sh` sections 3–4, `evaluate_runs.py`,
`summarize_runs.py`. New option: `train.py --fog-beta MIN MAX` (`WeatherAugment(fog_beta=...)`).
Figures: `results/fog_training_crops.jpg` (old depth) and `results/fog_training_crops_fixed.jpg`.
Each figure has three rows: clear, fog with β 0.005–0.02, fog with β 0.005–0.04.

**Result.** Synthetic fog alone still makes every real adverse set worse. That holds with
lighter fog (β ≤ 0.02, the Foggy Cityscapes range) and after fixing a real bug in our depth
maps. All four fog-only runs land within 0.8 points of each other on Foggy Driving, and all
are 1.9–2.7 below plain. What the fog-only models get wrong is the same in every run: they
call flat, low-contrast regions "building".

| Run (seed 0) | Depth | β | Cityscapes val | FD all | FD all, half size | BDD night | BDD rain | BDD snow | BDD clear |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `plain` (3 seeds) | — | — | 68.8 | 35.0 | 36.6 | 10.1 | 24.9 | 28.1 | 33.6 |
| `only_fog` | old | 0.005–0.04 | 67.2 | 33.1 | 35.5 | 5.2 | 15.5 | 21.6 | 27.0 |
| `only_fog_light` | old | 0.005–0.02 | 67.4 | 32.7 | 35.8 | 4.7 | 15.5 | 22.0 | 27.2 |
| `only_fog_fixed` | fixed | 0.005–0.04 | 67.3 | 32.3 | 35.0 | 4.4 | 14.9 | 20.4 | 25.7 |
| `only_fog_light_fixed` | fixed | 0.005–0.02 | 67.5 | 32.7 | 35.6 | 4.8 | 16.3 | 22.7 | 28.0 |

### Depth bug (found and fixed, but not the cause)

- **The bug:** `weather._fill_rows` set rows without any disparity measurement to MAX_DEPTH (1000 m).
  - Cityscapes disparity maps have no measurement in about the top 3% and the bottom 5% of rows.
  - In fogged crops, these rows became pure airlight while keeping their labels.
  - At β = 0.005, 3.2% of all labelled non-sky pixels were completely hidden: 3.9% of building, 4.9% of vegetation, 3.3% of road.
  - Every 512×512 crop of a 1024×512 image contains both bands.
  - It shows as the white strip at the bottom of `fog_training_crops.jpg`.
- **The fix:** rows without a measurement now copy the nearest measured row. There is a new test in `check_weather.py`.
  - Hidden labelled non-sky pixels at β = 0.005 drop from 3.2% to 0.0%.
  - At β = 0.02 they drop from 5.2% to 2.1%; at β = 0.04, from 12.2% to 9.2%.
  - Road stays visible even at β = 0.04 (0.5%).
  - The remaining hidden pixels are real far buildings and trees.
- **Data:** Cityscapes train and val depth were regenerated in `~/datasets/prepared`. The old maps are kept in `cityscapes/{train,val}/depth_rowbug`, and `results/weather_examples.jpg` was re-rendered.
- **Effect on accuracy:** none beyond noise (table above).
  - All earlier runs (plain, weather, single effects) used the old depth. Plain does not use depth at all.
  - Since fixing the depth does not move fog-only results, the weather runs are most likely unaffected too. That is not verified.

### What goes wrong (confusion rows, final checkpoints)

| Model | FD: ground-truth sky predicted as | BDD clear: ground-truth road predicted as |
| --- | --- | --- |
| `plain_s0` | sky 76%, building 15% | road 90%, building 4% |
| `only_fog_s0` (old depth) | building 49%, sky 36% | road 71%, building 22% |
| `only_fog_fixed_s0` | building 40%, sky 32%, vegetation 26% | road 65%, building 27% |
| `only_fog_light_fixed_s0` | building 50%, sky 37% | road 72%, building 21% |
| `weather_s0` (all four effects) | sky 62%, building 33% | road 91% |

- The fog-only models call real foggy sky "building". This explains the sky IoU drop on Foggy Driving: 75.5 for plain against 36 for fog-only, and −8.5 even for the combined model.
- On clear BDD images they call smooth road "building".
- The combined model shares the sky error, more weakly, but not the road error.

### Hypotheses not tested yet

1. **Hidden labels:** even with correct depth, synthetic fog fades distant buildings and trees to
   flat airlight grey, yet keeps their labels. The model learns "flat grey = building". Fully
   hidden pixels are only about 5% of building pixels at β ≤ 0.02. Partly hidden ones are not
   counted yet.
   - Test: ignore labels where the transmission t is below about 0.1–0.2.
2. **BatchNorm statistics** are shifted by 50% low-contrast crops. Night also changes them
   strongly and helps, so this is less likely.
   - Test: `--freeze-bn`.
3. **The model is too uniform:** one grey airlight and homogeneous fog on every fogged crop.
   - Real fog has sky gradients and non-uniform density.

### Conclusion for the report

The physically based fog effect (Koschmieder with stereo depth) does not transfer on its own in
our setup. Its gain inside the combination comes from the other effects. That is an honest
negative result worth one sentence and the confusion table. The fix of the depth bug belongs in
the method section ("rows without stereo measurement are filled from the nearest measured row").

---

## 2026-11-01 — Experiment batch: synthetic weather beats plain fine-tuning on real fog, night, rain and snow (3 seeds)

Run on: local RX 9070, fp32. Scripts: `run_experiments.sh` (11 runs, 12:07–13:37),
`evaluate_runs.py` (BDD100K and half-size Foggy Driving afterwards), `summarize_runs.py`.
Results: `runs/<name>/log.jsonl`; table in `results/summary.md`.

**Result.** Fine-tuning with all four synthetic effects beats the same fine-tune without
weather on every real adverse set (3 seeds each, seed std ≤ 0.9). Foggy Driving improves by
3.2 mIoU (38.2 against 35.0) and BDD100K night by 6.3 (16.4 against 10.1). Rain improves by
4.7 and snow by 2.1. The cost is 2.3 points on Cityscapes val (66.5 against 68.8). No single
effect matches the combination. Synthetic fog on its own makes every adverse set worse.

### Setup

- **Model and training:** VainF DeepLabV3+ MobileNetV2, starting from its Cityscapes weights.
  - SGD (momentum 0.9, weight decay 1e-4), learning rate 0.002 with poly decay.
  - Batch 8, 512×512 crops of half-resolution Cityscapes train with flips.
  - 2000 steps, about 5.4 epochs over the 2975 images.
  - About 8 minutes per run, or 11 minutes when BDD100K is also evaluated during training.
- **Runs:**
  - `plain`: no weather.
  - `weather`: with p = 0.5 a crop gets one of fog, night (v2), rain or snow, chosen uniformly, so each effect lands on 12.5% of crops.
  - `only_<effect>`: that one effect on 50% of crops, seed 0 only.
- **Reported step:** the evaluation at the final step (2000), not `best.pth`. `best.pth` is chosen on Foggy Driving, so its score there is biased.
- **Evaluation sets:**
  - Cityscapes val at 1024×512.
  - Foggy Driving at native size.
  - BDD100K `weather` split at 1280×720 (entry below). BDD fog has only 2 images and is not reported.

### Main comparison (mean ± std over 3 seeds)

| Model | Cityscapes val | FD all 101 | FD fine 33 | FD coarse 68 | FD safety | BDD night 137 | BDD rain 242 | BDD snow 263 | BDD clear 956 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| source (no fine-tuning) | 66.0 | 37.7 | 37.5 | 33.4 | 49.6 | 6.5 | 22.2 | 24.2 | 29.0 |
| `plain` | **68.8** ± 0.2 | 35.0 ± 0.5 | 33.0 ± 0.8 | **33.6** ± 0.8 | 46.0 ± 0.7 | 10.1 ± 0.8 | 24.9 ± 0.8 | 28.1 ± 0.4 | 33.6 ± 0.7 |
| `weather` | 66.5 ± 0.1 | **38.2** ± 0.8 | **39.9** ± 0.7 | 33.5 ± 0.9 | **50.9** ± 0.9 | **16.4** ± 0.2 | **29.6** ± 0.9 | **30.2** ± 0.4 | **35.9** ± 0.3 |
| weather − plain | −2.3 | +3.2 | +6.9 | −0.1 | +4.9 | +6.3 | +4.7 | +2.1 | +2.3 |

### Single effects (seed 0 only; plain and weather are 3-seed means)

| Effects in training | Cityscapes val | FD all | FD safety | BDD night | BDD rain | BDD snow | BDD clear |
| --- | --- | --- | --- | --- | --- | --- | --- |
| none (`plain`) | 68.8 | 35.0 | 46.0 | 10.1 | 24.9 | 28.1 | 33.6 |
| fog | 67.2 | 33.1 | 47.0 | 5.2 | 15.5 | 21.6 | 27.0 |
| night (v2) | 66.0 | 36.0 | 46.0 | 12.8 | 27.5 | 29.0 | 34.6 |
| night_simple | 66.4 | 35.1 | 44.8 | 13.9 | 28.7 | 28.9 | 34.3 |
| rain | 66.8 | 37.7 | 47.6 | 14.6 | 27.8 | 28.5 | 34.0 |
| snow | 68.1 | 35.8 | 47.2 | 10.0 | 25.2 | 28.3 | 33.0 |
| all four (`weather`) | 66.5 | **38.2** | **50.9** | **16.4** | **29.6** | **30.2** | **35.9** |

### Per-class IoU, weather − plain (3-seed means)

- **Foggy Driving:**
  - Gains: pole +11.2, train +10.2, person +8.9, traffic light +6.6, rider +6.5.
  - Losses: sky −8.5 (75.5 → 67.1), building −3.3, truck −2.6.
- **BDD night:**
  - Gains: road +18.6 (47.4 → 66.0), truck +18.3, car +14.0 (32.8 → 46.9), sky, vegetation, sidewalk and building +11 each.
  - Pixel accuracy is 36.5% for the source model, 50.6% for plain and 64.0% for weather.
- **Cityscapes val:**
  - Losses on large, rare classes: wall −11.5, truck −8.8, motorcycle −5.3, traffic light −4.7.
  - The only gain is train +4.7.

### Observations

1. **The combination beats every single effect** on every adverse column, although each effect is
   seen on only 12.5% of crops in it (50% when alone).
2. **The gains do not match the condition.**
   - Among single effects, rain helps most on real fog (FD +2.7 over plain).
   - Rain also helps more on real night than the night effect does (BDD night +4.5 against +2.7).
   - The rain effect includes a uniform haze (5–25%) and darkening, so it partly acts as a mild, depth-independent fog and contrast loss.
   - The benefit looks like general photometric robustness more than modelling the exact condition.
3. **Synthetic fog alone hurts** everywhere, real fog included. Against plain: FD −1.9, BDD
   night −4.9, rain −9.4, snow −6.5, clear −6.6. Possible causes, none of them checked yet:
   - β reaches 0.04 (visibility about 75 m), denser than most real fog; Foggy Cityscapes uses β ≤ 0.02.
   - Fog lands on half of all crops.
   - The fog uses the same depth and grey airlight on every crop.
4. **Night v2 is not better than the simple night on real night images** (12.8 against 13.9,
   one seed each; the seed std of plain is 0.8). The more realistic look of v2 does not show up
   as accuracy here.
5. **The source model fails at night on BDD** (6.5 mIoU, 36.5% pixel accuracy). Plain fine-tuning
   alone also beats the source model on every BDD condition, clear included (33.6 against 29.0).
   Part of the source → weather gap therefore comes from fine-tuning itself. The fair
   comparison is weather against plain.
6. **Weather peaks early on Foggy Driving.**
   - Weather runs at steps 500 / 1000 / 1500 / 2000:
     - seed 0: 40.5 / 37.4 / 38.1 / 37.5;
     - seed 1: 38.6 / 39.5 / 38.8 / 39.0;
     - seed 2: 40.3 / 39.9 / 37.9 / 38.1.
   - Plain stays at 34.5–36.2.
   - Shorter training may be enough, but choosing the step on the test set would be cheating.

### Resolution check (open caveat from the first Foggy Driving entry)

The `@half` columns use Foggy Driving prepared at half size (`~/datasets/prepared_fd_half`).

| Model | FD all, native size | FD all, half size |
| --- | --- | --- |
| source | **37.7** | 34.9 |
| `plain` (3 seeds) | 35.0 ± 0.5 | 36.6 ± 0.3 |
| `weather` (3 seeds) | **38.2** ± 0.8 | **37.8** ± 0.3 |
| single effects (seed 0) | fog 33.1, night 36.0, night_simple 35.1, rain 37.7, snow 35.8 | fog 35.5, night 36.7, night_simple 36.1, rain 37.6, snow 36.9 |

- **The hypothesis is confirmed:**
  - The source model, trained on full-resolution Cityscapes, is best at native size.
  - Both fine-tuned models are trained on half-resolution crops. At half size, plain beats the source model (36.6 against 34.9).
  - Plain falls below the source model at native size because it adapted to the half-resolution scale.
- **Weather still wins at half size,** but by 1.2 instead of 3.2.
  - Weather loses almost nothing at native size, so part of its native-size gain is robustness to scale.
  - Report both resolutions.

### Caveats

- **Single-effect runs use one seed.** A difference under about 1.5 between two single runs is
  within noise (seed std up to 0.9).
- **BDD tags are image-level annotations.** A rainy night counts as night.
- **BDD differs from Cityscapes** in cameras and cities (US dashcams, hood often visible), so
  absolute scores are low even on clear images (29–36).
- **ACDC is still missing.**

### Next

- [x] **Fog effect:** reran `only_fog` with β ≤ 0.02. Lighter fog does not help, and a depth bug
  was found and fixed (entry above).
- [ ] **Augmentation strength:** rerun `weather` with p = 0.25 / 0.75.
- [ ] **Intermediate update (13/11):** the two tables above, the resolution check and the BDD
  night per-class gains.
- [ ] **Self-training** on unlabelled adverse images (BDD 10K images outside the `weather`
  split, or ACDC once approved).

---

## 2026-11-01 — BDD100K added as a real night, rain and snow evaluation set

**Result.** The 10K segmentation subset of BDD100K uses the 19 Cityscapes train IDs. Weather
and time-of-day tags come from the 100K label files. They cover 3430 of the 10K train images
and none of the 10K val images. The tagged images that map to a condition form an
evaluation-only split, `weather`, with 137 night, 242 rain, 263 snow, 956 clear and 2 fog
images. We evaluate on BDD100K but never train on it.

| Item | Value |
| --- | --- |
| Source | official download page `http://bdd-data.berkeley.edu/download.html`, downloaded by the user in Chrome (the server gave about 0.7 MB/s per connection) |
| Files (SHA-256 computed after download; no official checksums) | `LAB/final/bdd100k_images_10k.zip`: 1,103,797,977 bytes, `fd95e3ba04afeb89f724e080ea738185decaefe0250471a3a340c19f1f79a118`. `bdd100k_seg_maps.zip`: 167,867,229 bytes, `d6642e9efeeb30b4eac351a06f83753b87a6f8bd4def1baf940908159c322efe`. `bdd100k_labels.zip`: 189,638,612 bytes, `7f1f9043c70a6ff0788a323cfb914aeced109a37b7150740d670a347c881394a` |
| Unzipped | `~/datasets/bdd100k/{images/10k, seg_maps, labels_100k}` |
| Prepared | `prepare_data.py --bdd100k ~/datasets/bdd100k --scale 1.0` into `~/datasets/prepared`: 1280×720, labels `*_train_id.png` used as they are |

**Condition mapping** (`prepare_data.bdd_condition`): each image gets exactly one condition.

| BDD tags | Condition |
| --- | --- |
| `timeofday` night, any weather | night |
| rainy | rain |
| snowy | snow |
| foggy | fog |
| clear and daytime | clear |
| overcast, partly cloudy, dawn/dusk, undefined | left out |

10K val (1000 images) is prepared as split `val` with condition `unknown`.

**Code changes:**

- `prepare_data.py`:
  - added `find_bdd100k` and `--bdd100k`;
  - the `--splits` default now includes `weather`.
- `train.py` evaluates `bdd100k:weather` when it is prepared.
- `evaluate_runs.py` (new):
  - adds evaluations to finished runs;
  - evaluates the source model as the pseudo-run `runs/source`.
- `summarize_runs.py`:
  - merges all evaluations at the final step;
  - leaves out `sanity_*` runs.
- The fake-data tests now cover BDD.

---

## 2026-11-01 — First real-fog result: synthetic weather helps on Foggy Driving (+4.3 mIoU)

Run on: local RX 9070, fp32. Scripts: `prepare_data.py --foggy-driving`, `evaluate.py`.
Results: `results/foggy_driving_{source,sanity_plain,sanity_weather}.json`.

**Result.** On the 101 real foggy images of Foggy Driving, the 300-step fine-tune with
synthetic weather scores 39.8% mIoU. That is +4.3 over the same fine-tune without weather
(35.5%) and +2.1 over the source model (37.7%). It wins on 15 of 19 classes.

| Model (VainF DeepLabV3+ MobileNetV2) | All 101 | Fine 33 | Coarse 68 | Safety mIoU (all) | Cityscapes val |
| --- | --- | --- | --- | --- | --- |
| source (no training) | 37.7 | 37.5 | 33.4 | 49.6 | 66.0 |
| `sanity_plain`: 300 steps, no weather | 35.5 | 34.1 | 32.8 | 47.5 | 67.4 |
| `sanity_weather`: 300 steps, fog/night/rain/snow, p = 0.5 | **39.8** | **40.9** | **34.2** | **52.1** | 64.8 |

Per-class IoU on all 101 images (largest differences between weather and plain):

| Class | source | plain | weather | weather − plain |
| --- | --- | --- | --- | --- |
| sky | 78.0 | 66.8 | 80.2 | +13.4 |
| pole | 35.3 | 29.5 | 40.4 | +11.0 |
| rider | 33.4 | 29.5 | 38.7 | +9.2 |
| train | 28.9 | 26.5 | 35.0 | +8.5 |
| terrain | 5.8 | 2.8 | 11.2 | +8.4 |
| bicycle | 38.8 | 31.9 | 39.4 | +7.6 |
| truck | 5.9 | 8.4 | 4.5 | −3.9 |
| vegetation | 66.3 | 64.2 | 62.4 | −1.8 |

### Setup

- **Data:** Foggy Driving at its native resolution (`--scale 1.0`; 21 different image sizes,
  mostly 1280×960 and 640×480). Labels are its own trainId files.
- **Evaluation:** batch size 1, because image sizes differ. MIOpen tuned each new size on the
  first run (125 s), and later runs took 6–7 s.
- **Split mapping:** split `test`, with condition `fine` (33, `gtFine`) or `coarse` (68, `gtCoarse`).

### Caveats

- These are only 300-step runs with one seed, and Foggy Driving is small. Repeat with longer
  runs and several seeds before the report.
- The fair comparison is weather against plain: same steps, same learning rate, only the
  augmentation differs.
- Plain fine-tuning loses 2.2 points against the source model here while gaining 1.4 on
  Cityscapes val. A likely cause is that it adapts to half-resolution Cityscapes, while
  Foggy Driving is evaluated at native size. Not checked yet.
- The weather run may have used the first night version (the effect was being edited when it
  started). That does not matter for fog.

Code changes: `prepare_data.py --foggy-driving` with an `EXPECTED` count check (33/68), and
`scale` recorded per index item. Test-split labels now stay at full resolution.
`evaluate.make_loader` uses batch 1 for `foggy_driving`. `train.py` evaluates Foggy Driving
when it is prepared and selects `best.pth` on it if ACDC is absent. The tests cover all of this
with 4 fake images of different sizes.

---

## 2026-11-01 — Foggy Driving downloaded as a real-fog fallback while ACDC waits

**Result.** ACDC registration has been waiting for admin approval since 2026-10-21; the e-mail
step is done. As a fallback with real adverse weather we have Foggy Driving (Sakaridis et al.,
IJCV 2018): 101 real foggy road scenes labelled with the 19 Cityscapes classes, a direct
download without registration.

| Item | Value |
| --- | --- |
| Source | [SFSU page](https://people.ee.ethz.ch/~csakarid/SFSU_synthetic/), `https://data.vision.ee.ethz.ch/csakarid/shared/SFSU_synthetic/Downloads/Foggy_Driving.zip` |
| File | `LAB/final/Foggy_Driving.zip`, 100,649,749 bytes, SHA-256 `49544ff675752efef2821fd51e80d6c8d298783617698b7f87a06f9f44c3fcac` (no official checksum on the page) |
| Unzipped | `~/datasets/foggy_driving/Foggy_Driving` (98 MB) |
| Layout | `leftImg8bit/{test,test_extra}/<source>/*_leftImg8bit.png`; labels as `*_labelTrainIds.png` |
| Labels | 33 images fine (`gtFine`, split `test`: public, pedestrian), 68 coarse (`gtCoarse`, split `test_extra`: pedestrian, web); bounding boxes for 8 classes |

The authors recommend it for evaluation, not training. Image sizes vary (up to 960×1280), so
evaluation needs batch size 1.

### Open

- [x] ACDC: e-mailed request to acdc.dataset@zohomail.eu (address from the ACDC contact page). Access came through on 2026-11-05 (entry at the top).
- [x] Add Foggy Driving to `prepare_data.py` and run the source baseline on it (entry above).
- [x] BDD100K as a broader fallback for night, rain and snow (BDD100K entry above).

---

## 2026-10-24 — Training script works; night effect improved

Run on: local RX 9070. Scripts: `train.py`, `check_train.py`, `weather.py`, `check_weather.py`,
`show_weather.py`.

**Result.** `train.py` fine-tunes VainF from its Cityscapes weights. 300 steps without weather
give 67.4% on Cityscapes val (source model: 66.0%); with weather, 64.8%. The night effect now
has a dark sky, distance-dependent headlights and light sources; the old version stays
available as `night_simple` for the ablation.

### train.py

- **Optimisation:** SGD (momentum 0.9, weight decay 1e-4), poly learning rate from 0.002,
  batch 8, 512×512 crops with flips, fp32, optional `--freeze-bn`.
- **Augmentation:** `WeatherAugment` with `--weather` effects and probability `--weather-p`.
- **Evaluation:** every `--eval-every` steps on Cityscapes val, plus ACDC val once it is
  prepared, always in fp32. `best.pth` is chosen on ACDC val (all conditions) if available,
  otherwise on Cityscapes val.
- **Output:** `runs/<name>/` with `last.pth`, `best.pth`, `log.jsonl` (loss, learning rate,
  speed, weather counts, evaluations) and `args.json`.
- **Resume:** `--resume runs/<name>/last.pth` restores model, optimizer and settings, and
  `--iters` extends a finished run. `--time-limit` (minutes) saves and stops before a cluster
  job's wall time runs out.
- **Tests:** `check_train.py` runs on fake data: log steps and evaluations at the right
  iterations, checkpoints, weather counts, resume continuing exactly at the next step with the
  right learning rate, and no-weather runs.

### Sanity runs (300 steps from VainF's weights, batch 8, lr 0.002)

| Run | Weather | Cityscapes val mIoU | Final loss | Speed |
| --- | --- | --- | --- | --- |
| source (no training) | — | 66.0 | — | — |
| `sanity_plain` | none | 67.4 | 0.144 | 0.209 s/step |
| `sanity_weather` | fog, night, rain, snow, p = 0.5 | 64.8 | 0.249 | 0.210 s/step |

Fine-tuning at our resolution gains 1.4 points; weather costs 2.6 points on clear images,
the expected trade-off, which ACDC will weigh. Effects were drawn evenly (about 100 crops each
per 100 steps, 50% clear). The weather run started while `weather.py` was being edited, so
its night version is uncertain; it is a sanity check only.

### Night effect, version 2 (written by a sub-agent, reviewed)

- **Ambient light:** brightness 0.03–0.12 (log-uniform), warm or cold tint as before.
- **Headlights:** extra light = headlight / (1 + (d / d0)²) in a soft cone at the bottom
  centre (headlight 0.5–1.2, d0 8–20 m), so near road is lit and the far scene stays dark.
- **Sky:** trainId 10 becomes near-black blue, with an orange urban glow near the horizon
  (0–0.05).
- **Light sources:** traffic lights (trainId 6) emit at 3× their day colour, 0–4 street lamps
  sit on pole tops (trainId 5), and a bloom of 0.1–0.4 spreads the brightest light.
- **Sensor:** noise and blur as in `night_simple`.
- **Cost:** about 27 ms per 512×512 crop.
- **Fallbacks:** without depth, the distance comes from the image row (flat road); without a
  label, the sky comes from depth.
- **Integration:** `data.py` now passes the label to the augmentation. `needs_depth` now also
  covers night, so night-only runs use real depth.
- **Figure:** `results/weather_examples.jpg` has "night (simple)" and "night (improved)" side
  by side.
- **Tests:** in `check_weather.py`: darker than the input, sky over 2× darker than
  `night_simple`, near road brighter than far road (equal without headlights), traffic light
  stays bright, lamp glows, deterministic per seed, all four depth/label combinations.
- **Limitations:** it still reads as a darkened daytime photo with lights added. There are no
  shadows, lamps are generic glows, the far road is very dark, and the headlight cone is
  centred on the crop, not the full image. It was tuned by eye on 3 Cityscapes images, not
  against real ACDC night images.

### Open

- [ ] ACDC source baseline per condition (registration still pending).
- [ ] Experiments: fine-tune without weather, with all effects, one effect at a time, and
  `night_simple` vs `night`; compare on ACDC val per condition.

---

## 2026-10-24 — Weather augmentation ready: fog, night, rain, snow (+ FDA once ACDC arrives)

Run on: local. Scripts: `weather.py`, `prepare_data.py --depth`, `data.py` (`augment=`),
`check_weather.py`, `check_pipeline.py`, `show_weather.py`.

**Result.** `WeatherAugment` gives a training crop one random effect with probability p and a
random strength; labels never change (tested). Examples: `results/weather_examples.jpg`. With
10 workers it loads a batch of 8 in 0.033 s, far below one 0.206 s training step.

| Effect | Model | Sampled strength |
| --- | --- | --- |
| Fog | I = J t + A (1 − t), t = exp(−β d), in linear RGB, d from disparity | β 0.005–0.04 /m, log-uniform (visibility ≈ 3/β: 600–75 m); airlight A 0.70–0.92, slightly blue |
| Night | linear radiance × brightness, tint, Poisson-Gaussian noise √(s²·signal + r²), blur | brightness 0.06–0.3 (log-uniform), warm tint −0.1 to 0.35, s 0.01–0.05, r 0.003–0.015, blur 0–1 px |
| Rain | particle streaks blurred along a line kernel, screen blend; haze; darker | density 0.002–0.008 /px, length 12–40 px, angle ±20°, strength 0.3–0.7, haze 0.05–0.25, darken 0.7–0.95 |
| Snow | far and near flake layers, haze, brighter, desaturated | density 0.002–0.008 /px, flake size 0.8–1.5, haze 0.05–0.25, brighten 1.0–1.25, saturation 0.5–0.9 |
| FDA | low-frequency amplitude of a real target image, source phase kept (Yang & Soatto 2020) | β 0.005–0.05, box half-size β·min(h, w); needs ACDC images, not used yet |

### Depth maps for fog

- **Formula:** d = (p − 1) / 256, depth = baseline · fx / d. Nearest-neighbour downscaling keeps
  the full-resolution disparity values, so the full-resolution fx applies.
- **Storage:** metres × 10 in uint16 PNGs at 1024×512, 1.1 GB for train and val.

Three problems were found by looking at the example grid, and each was fixed:

1. **Holes took the sky's depth.** OpenCV inpainting pulled the sky's 1000 m into nearby holes.
   Now each hole is filled along its row from the farther valid non-sky neighbour (a stereo
   hole is usually occluded background), and the sky is set to 1000 m afterwards.
2. **The car's bonnet** (labelId 1, ego vehicle) had garbage disparity, which gave white
   spikes in fog. It is now set to 2 m.
3. **The left border.** Its stereo match would lie outside the right image, so the first
   columns are missing or noise (in one image the 90/10 percentile spread of depth there was
   over 300,000×). The first 128 full-resolution columns now take the median depth of the
   next columns, smoothed over 9 rows.

Remaining artifact: an object touching that band (e.g. a traffic sign at the left edge) is
stretched to the border over a few rows.

### Speed (512×512 crops, one process)

| Effect | none | fog | night | rain | snow |
| --- | --- | --- | --- | --- | --- |
| ms per item | 14.1 | 36.3 | 40.7 | 18.7 | 19.2 |

### Tests

`check_weather.py`: sRGB round trip, depth formula, hole and border filling (sky never leaks,
occlusions take the background), fog limits and monotonicity, night darker, every effect
deterministic per seed, FDA identity and mean colour, `WeatherAugment` draws every effect,
is reproducible under `torch.manual_seed`, and rejects bad settings. `check_pipeline.py`:
depth values end to end, and augmented items have exactly the labels of unaugmented ones.

### Limitations (for the report)

Night has no light sources (street lights, headlights, glare). Rain has no wet-road
reflections or drops on the windscreen. Snow is falling flakes only, with no snow cover. Fog
is homogeneous. The per-effect ablation will show which effects carry over to real ACDC
conditions; self-training on real images is meant to cover the rest.

### Open

- [x] Check FDA visually with ACDC target images.
- [ ] Training script: fine-tune VainF from its Cityscapes weights with `WeatherAugment`, fp32.
- [ ] Improve night (light sources) if it stays the weakest condition.

---

## 2026-10-21 — Cityscapes ready; source baseline 66.0% mIoU; fp16 is broken here, use fp32

Run on: local RX 9070. Scripts: `prepare_data.py`, `evaluate.py`, `diagnose_eval.py`,
`diagnose_fp16.py`, `check_dilated_patch.py`.

**Result.** The VainF source model scores **66.0% mIoU on Cityscapes val** at our 1024×512
input, and exactly the README's **72.1%** at full 2048×1024 resolution, which validates the
whole pipeline. fp16 autocast destroys the predictions on this GPU (a MIOpen fp16 depthwise
kernel returns NaN for one shape), so we train and evaluate in **fp32**.

### Data

| Package | Bytes | MD5 (matches the official value) |
| --- | --- | --- |
| `leftImg8bit_trainvaltest.zip` | 11,592,327,197 | `0a6e97e94b616a514066c9e2adb0c97f` |
| `gtFine_trainvaltest.zip` | 252,567,705 | `4237c19de34c8a376e9ba46b495d6f66` |
| `disparity_trainvaltest.zip` | 3,778,951,668 | `2c8272766993c983321f34c73daada5c` |
| `camera_trainvaltest.zip` | 1,947,737 | `ee0838cd24c40cf252937817ae017ed0` |

- **Where:** the zips are in `LAB/final/` and are unzipped to `~/datasets/cityscapes` in WSL.
  The WSL disk lives at `E:\WSL\Ubuntu-22.04`, so nothing is stored on C:.
- **Preprocessed:** `~/datasets/prepared` with train 2975 / val 500, all labelled and matching
  the expected counts (about 560 MB). For the resolution check, val was also prepared at full
  size: `prepare_data.py --scale 1.0 --format png --splits val`, written to
  `~/datasets/prepared_fullres`.
- **ACDC:** registration is still waiting for approval.

### Source-only baseline (VainF DeepLabV3+ MobileNetV2, Cityscapes weights, fp32)

| Cityscapes val | mIoU | Safety mIoU | Pixel acc | Results |
| --- | --- | --- | --- | --- |
| Input 1024×512 (our setting) | **66.0** | 62.6 | 93.8 | `results/vainf_source_cityscapes_val.json` |
| Input 2048×1024 (check) | **72.1** | 72.7 | 95.2 | `results/vainf_source_cityscapes_val_fullres.json` |

The full-resolution score equals VainF's published 72.1%, so the label mapping, upsampling,
metric and dilated-conv patch are all correct. The 6-point drop at half resolution hits thin
and small classes most (pole 48.3, traffic light 46.9, motorcycle 37.2 at 1024×512).

### fp16 investigation

1. **Symptom:** the first evaluation used fp16 autocast and scored 2.7% mIoU. On 20 val images
   (`diagnose_eval.py`): CPU fp32, GPU fp32 and GPU fp32 patched all give 59.4% and agree on
   100.00% of pixels. GPU fp16 gives 1.7% (native) and 2.2% (patched). So the patch and the
   data are fine; fp16 is the problem.
2. **Layer by layer** (`diagnose_fp16.py`): the error jumps 875× at the first depthwise conv,
   `backbone.low_level_features.1.conv.0.0` (32→32, 3×3, groups 32, padding 0 after VainF's
   explicit padding; its input is 257×513). Every layer before it is fine.
3. **Isolated** (fp16 vs fp32, same weights): a depthwise 3×3 conv with 32 channels on a 257×513
   input returns **NaN**. The other 17 tested shapes (32/96/144 channels, 64×64 to 257×513)
   are fine at about 8e-4, and bf16 is fine for all of them (3e-3).
4. **Ruled out:** BatchNorm with fp16 input and fp32 parameters is fine in eval and train
   (3e-4). The checkpoint's BatchNorm statistics are harmless (largest fp16 rounding error
   after BN: 0.004).
5. **Diagnostic pitfall:** a forward hook must `clone()` what it stores. Otherwise an in-place
   ReLU6 overwrites the fp32 reference (where `.float()` returns the same tensor). The first
   run therefore blamed BatchNorm wrongly.

### Precision choice (VainF patched, batch 8 at 512×512 for training)

| Precision | Cityscapes val mIoU | Train (s/step) | Inference (ms/image, 1024×512) |
| --- | --- | --- | --- |
| **fp32** | **66.0** | **0.206** | 9.1 |
| bf16 | 65.6 | 0.314 | 16.3 |
| fp16 | broken (NaN layer) | 0.083 | 3.4 |

Decision: **fp32** for training and evaluation. It is correct, and on this GPU it is faster
than bf16. 2k fine-tuning steps take about 7 min. The fp16 timings in the older entries below
are speed measurements only; that precision is not usable for VainF.

Code changes: `evaluate.py --precision` (default fp32), `check_dilated_patch.py --precision`,
`prepare_data.py --splits`, a `~` fix in `models.load_checkpoint`.

### Open

- [ ] ACDC: prepare and run the source baseline per condition once registration is approved.
- [ ] Training script (fine-tuning with augmentation), fp32.
- [ ] Optional: report the fp16 depthwise NaN to ROCm/MIOpen with the isolated reproduction.

---

## 2026-10-21 — VainF DeepLabV3+ MobileNetV2 added; the patch is exact on it and trains 8.5× faster

Run on: local RX 9070. Scripts: `models.py`, `convert_vainf_checkpoint.py`, `check_dilated_patch.py`.

**Result.** Our base model is in place: VainF DeepLabV3+ with a MobileNetV2 backbone
(output stride 16, 5.23M parameters), with its Cityscapes weights. The stored validation
score, 0.7207, matches the README's 72.1%. With the dilated-conv patch it trains at
0.083 s/step instead of 0.709 s/step, and its outputs match the unpatched model.

### Downloads

| Item | Source | Size (bytes) | Version / checksum | Location |
| --- | --- | --- | --- | --- |
| VainF code: the 9 files under `network/` + `LICENSE` (MIT) | [VainF/DeepLabV3Plus-Pytorch](https://github.com/VainF/DeepLabV3Plus-Pytorch) | 66,628 | commit `4e1087de98bc49d55b9239ae92810ef7368660db` (2022-10-11) | `third_party/vainf/` |
| `best_deeplabv3plus_mobilenet_cityscapes_os16.pth` | Dropbox link in the repo README | 42,053,522 | SHA-256 `c878c2a817f83df8e027b3245c9f474a78af9f8dc76e90450768197252c5095d` | `~/checkpoints/` (WSL) |
| `vainf_deeplabv3plus_mbv2_cityscapes_os16_state.pth` (tensors only) | made by `convert_vainf_checkpoint.py` | 21,170,589 | — | `~/checkpoints/` (WSL) |

- **Code review:** all 9 files are model definitions. Nothing runs or downloads at import.
  The default `pretrained_backbone=True` would download ImageNet weights, so `models.py`
  always passes `False`. The VainF code is unchanged; its old torchvision import already has
  a fallback.
- **Checkpoint:** it is an old-format pickle, and `weights_only=True` refused one NumPy scalar.
  A static scan with `pickletools` (nothing executed) found only 7 globals:
  `torch._utils._rebuild_tensor_v2`, `torch.FloatStorage`, `torch.LongStorage`,
  `collections.OrderedDict`, `_codecs.encode`, `numpy.core.multiarray.scalar`, `numpy.dtype`.
  It was loaded once with only `numpy.core.multiarray.scalar`, `numpy.dtype` and
  `numpy.dtypes.Float64DType` allowed. Contents: `cur_itrs` 26000, `best_score` 0.7207,
  `model_state` with 356 tensors, plus optimizer and scheduler state (dropped). The clean copy
  reloads with plain `weights_only=True`, and every tensor is identical.

### Patch verification

6 dilated convolutions are patched: 3 depthwise 3×3 layers in the last backbone stages
(dilation 2, explicit padding, conv padding 0) and the 3 ASPP branches (rates 6, 12, 18).

| Check | Max diff / max output |
| --- | --- |
| CPU float64, input 256×512, real weights | 6.3e-16 |
| GPU float32, input 512×1024, real weights | 7.9e-7 |

### Speed (same setup as the entry below: batch 8 at 512×512, fp16 AMP)

| Model | Version | First step (s) | Train (s/step) | Inference (ms/image, 1024×512) | Speed-up train / inference |
| --- | --- | --- | --- | --- | --- |
| VainF DeepLabV3+ MobileNetV2 | native | 5.8 | 0.709 | 43.0 | — |
| VainF DeepLabV3+ MobileNetV2 | patched | 161.2 | 0.083 | 3.4 | 8.5× / 12.6× |

The speed-up is smaller than for torchvision's MobileNetV3 (16.6×), probably because the
dilated layers are lighter here: ASPP works on 320 channels instead of 960. These are fp16
timings; fp16 later turned out to break VainF, and in fp32 it trains at 0.206 s/step (entry above).

### Open

- [x] Source-only baseline on Cityscapes val: 66.0% at 1024×512, 72.1% at full resolution
  (entry above). ACDC still to do.

---

## 2026-10-21 — Data pipeline and mIoU evaluation written; all checks pass on fake data

Run on: local, CPU. Scripts: `labels.py`, `metrics.py`, `prepare_data.py`, `data.py`,
`models.py`, `evaluate.py`, `check_pipeline.py`.

**Result.** Preprocessing, datasets and evaluation are ready for the real downloads.
`check_pipeline.py` builds fake Cityscapes and ACDC trees with the real layout, names and
image sizes, and every check passes. No real data has been processed yet.

Design decisions (keep these fixed so all results stay comparable):

| Decision | Choice | Why |
| --- | --- | --- |
| Working resolution | `--scale 0.5`: Cityscapes 2048×1024 → 1024×512, ACDC 1920×1080 → 960×540 | Keeps the aspect ratio; half resolution as in DAFormer |
| Image format | JPEG, quality 95 | Decodes several times faster than PNG; data loading is the expected bottleneck |
| Training labels | Resized with nearest neighbour to the working resolution | Pixel-aligned with the image crops |
| Val labels | Kept at full resolution | Logits are upsampled (bilinear) to label size before argmax, so scores use the original labels |
| Cityscapes classes | labelIds → 19 trainIds via the cityscapesScripts table, everything else 255 | Same 19 classes as ACDC (`gt_labelTrainIds.png`) |
| mIoU | Confusion matrix summed over the whole set, IoU = TP / (TP + FP + FN); NaN classes left out of the mean | Same definition as the official Cityscapes evaluation |
| Extra metrics | Safety mIoU (person, rider, car, traffic light, traffic sign), pixel accuracy | From the proposal's Evaluation section |
| Normalisation | ImageNet mean and std | What the pretrained backbones expect |

What `check_pipeline.py` verifies:

- Metrics: the worked example (80 px overlap, 100 predicted, 120 true → IoU 80/140), ignored
  pixels, a predicted-but-absent class scoring 0, random data against a per-class loop,
  rejection of invalid label values.
- `prepare_data.py`: counts, output sizes, exact labelId → trainId mapping, unchanged ACDC
  labels, reference images, a missing reference image reported, resume without rewriting, and
  merging when Cityscapes and ACDC are prepared separately. The merge test found an ordering
  bug, now fixed.
- `data.py`: crop and flip move image, label and reference image together; full-resolution
  val labels; a DataLoader with workers; normalisation round trip within 1/255.
- `evaluate.py`: a constant "road everywhere" model at 1/8 resolution gives exactly the
  expected IoU per class, so upsampling and per-condition splitting work. The command-line path
  runs end to end with a random-init torchvision network.

### Open

- [ ] Run `prepare_data.py` on the real downloads; counts must match the expected column
  (Cityscapes 2975 / 500; ACDC per condition 400 train, 100 val (night 106), 500 test).
- [x] First GPU evaluation (Cityscapes val; ACDC's 960×540 shape still to come). Cityscapes
  counts matched exactly.
- [ ] Add VainF DeepLabV3+ MobileNet to `models.py` and get the source-only baseline.

### Use on real data

```bash
python check_pipeline.py
python prepare_data.py --cityscapes ~/datasets/cityscapes --acdc ~/datasets/acdc --out ~/datasets/prepared
python evaluate.py --data ~/datasets/prepared --model tv_deeplabv3_mbv3 --checkpoint ckpt.pth \
    --sets cityscapes:val acdc:val --out results/baseline.json
```

---

## 2026-10-21 — Dilated convolutions are ~250× slower on ROCm/WSL; space-to-batch patch fixes it

Run on: local RX 9070. Scripts: `bench_ops.py`, `dilated_patch.py`, `check_dilated_patch.py`.

**Result.** The GPU itself is fast (about 100 TFLOPS fp16 matmul), but MIOpen runs dilated
convolutions about 250× slower than ordinary ones. DeepLab relies on them, so DeepLabV3 trained
at 1.5 s/step (MobileNetV3) and 27.6 s/step (ResNet-50). Rewriting each dilated convolution as
an ordinary one over interleaved sub-grids is exact and makes training 17× and 112× faster.

### 1. Full models before the patch

Setup: torchvision DeepLabV3, random init (`weights=None`), 19 classes, no aux head, random
input. Training: batch 8 at 512×512, SGD, cross-entropy, 5 warm-up + 15 timed steps (30 for
the first row). Inference: batch 4 at 1024×512 (W×H). "First step" includes MIOpen tuning.

| Model | Precision | cudnn.benchmark | First step (s) | Train (s/step) | Inference (ms/image) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- |
| DeepLabV3-MobileNetV3-L | fp16 AMP | off | 42.4 | 1.539 | 86.6 | 1.8 |
| DeepLabV3-MobileNetV3-L | fp32 | off | 41.4 | 1.603 | 78.2 | 2.9 |
| DeepLabV3-MobileNetV3-L | fp16 AMP | on | 167.0 | 1.557 | 87.6 | 1.8 |
| DeepLabV3-ResNet50 | fp16 AMP | off | 423.9 | 27.551 | 1904.7 | 4.9 |

Measured with an earlier scratch version of the speed test; `check_dilated_patch.py --native`
uses the same setup.

### 2. Raw throughput and per-layer timings (`bench_ops.py`)

Run 2 is the rerun after moving the script into this folder.

| Measurement (fp16) | Run 1 | Run 2 |
| --- | --- | --- |
| matmul 8192³ (TFLOPS) | 101.3 | 106.1 |
| conv 3×3 forward, 8×256×128×128 (TFLOPS) | 86.4 | 88.1 |

Forward + backward on an 8×256×64×64 input:

| Layer | Run 1 (ms) | Run 2 (ms) | First call (s) |
| --- | --- | --- | --- |
| conv 3×3 | 2.7 | 2.5 | 1 |
| conv 3×3, dilation 2 | 785.3 | 752.0 | 15–16 |
| conv 3×3, dilation 12 | 612.8 | 673.6 | 14 |
| conv 1×1 | 0.7 | 0.8 | 0–1 |
| depthwise 3×3 | 1.5 | 1.6 | 0 |
| BatchNorm | 0.6 | 0.6 | 0 |
| conv 3×3, stride 2 | 1.1 | 1.1 | 0–3 |

Diagnosis: only dilated convolutions are slow, 227–301× slower than the same layer without
dilation. DeepLab uses them in the ASPP head (rates 12, 24, 36) and in the last backbone stages.

### 3. Fix (`dilated_patch.py`)

A stride-1 convolution with dilation d equals an ordinary convolution applied to each of the
d×d interleaved sub-grids of its input (space-to-batch), then re-interleaved. DeepLab describes
this implementation in Section 3.1: Chen et al., "DeepLab: Semantic Image Segmentation with Deep
Convolutional Nets, Atrous Convolution, and Fully Connected CRFs", TPAMI 2018,
[arXiv:1606.00915](https://arxiv.org/abs/1606.00915). It lets atrous convolution use the fast
ordinary-convolution kernels.

`patch_dilated_convs(model)` switches every eligible `nn.Conv2d` (stride 1, zero padding,
padding a multiple of the dilation) to `SpaceToBatchConv2d`. Parameters and state_dict keys are
unchanged. Layers patched: 6 in DeepLabV3-MobileNetV3-L, 11 in DeepLabV3-ResNet50.

### 4. Verification (`check_dilated_patch.py`)

Single layers in float64 on CPU; max absolute difference over the output, input gradient,
weight gradient and bias gradient:

| Kernel | Dilation | Padding | Groups | Input (H×W) | Max abs diff |
| --- | --- | --- | --- | --- | --- |
| 3 | 2 | 2 | 1 | 33×65 | 1.4e-13 |
| 3 | 12 | 12 | 1 | 32×64 | 2.6e-13 |
| 3 | 24 | 24 | 1 | 32×64 | 3.4e-13 |
| 3 | 36 | 36 | 1 | 32×64 | 5.7e-13 |
| 5 | 2 | 4 | 16 (depthwise) | 31×30 | 5.7e-14 |
| 3 | 2 | 0 | 8 | 20×21 | 2.8e-14 |

Ordinary and stride-2 dilated convolutions are left unpatched (checked).

Whole networks in eval mode; max |patched − original| divided by max |original output|:

| Model | CPU float64, input 256×512 | GPU float32, input 512×1024 |
| --- | --- | --- |
| DeepLabV3-MobileNetV3-L | 0 (bit-identical) | 0 (bit-identical) |
| DeepLabV3-ResNet50 | 3.3e-15 | 3.5e-6 |

### 5. Speed after the patch

Same setup as section 1 (fp16 AMP, cudnn.benchmark off).

| Model | Version | First step (s) | Train (s/step) | Inference (ms/image) | Speed-up train / inference |
| --- | --- | --- | --- | --- | --- |
| DeepLabV3-MobileNetV3-L | native | 13.2 | 1.542 | 87.4 | — |
| DeepLabV3-MobileNetV3-L | patched | 643.7 | 0.093 | 4.9 | 16.6× / 17.8× |
| DeepLabV3-ResNet50 | native (section 1) | 423.9 | 27.551 | 1904.7 | — |
| DeepLabV3-ResNet50 | patched | 1678.8 | 0.246 | 16.1 | 112× / 118× |

The patched first step is long because every new sub-grid shape is tuned once. The native
MobileNetV3 first step is short because its kernels were already cached from section 1.

### Consequences

- All planned experiments fit on the local GPU: 2k MobileNetV3 steps take about 3 min of GPU time.
- Data loading will likely be the bottleneck: 0.093 s/step at batch 8 needs about 86 images/s.
  Pre-resize the data to 1024×512.
- Report: one implementation paragraph citing DeepLab Section 3.1. This is engineering, not a
  novelty claim.

### Open

- [x] Run the check on VainF DeepLabV3+ MobileNet with its Cityscapes weights (done, see the
  entry above).
- [ ] Create a separate venv for this project instead of using `~/venvs/rocm72`.
- [ ] Measure data-loading throughput with the real datasets.

### Reproduce

```bash
source ~/venvs/rocm72/bin/activate
export HSA_ENABLE_DXG_DETECTION=1
cd "/mnt/e/KUL/Master/Courses/Deep Learning/LAB/final/code"
python bench_ops.py
python check_dilated_patch.py
python check_dilated_patch.py --speed mbv3 r50 --native
```

The last command is slow: with an empty MIOpen cache the speed runs took close to an hour.
Once cached, most of the time is native ResNet-50 (20 steps at 27.6 s/step).

---

## Template

### YYYY-MM-DD — one-line result

Run on: local RX 9070 or VSC node. By: name. Scripts: file names.

**Result.** One or two sentences with the key number.

- Goal:
- Setup: model, weights, data split, resolution, batch, steps, seed
- Results: table of raw numbers
- Conclusion and next step:

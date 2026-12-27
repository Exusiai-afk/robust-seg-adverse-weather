# Robust semantic segmentation in adverse weather

KU Leuven Deep Learning final project. We fine-tune DeepLabV3+ with a MobileNetV2 backbone from public
Cityscapes weights, and test it on real adverse weather: ACDC, Foggy Driving and BDD100K. The question
is how much of the adverse-weather gap we can close without adverse-weather labels. SegFormer-B0, a
Transformer of similar size, goes through the same recipe as a control.

## Results so far

mIoU on ACDC val, mean of 5 seeds, final checkpoint. Full size is the headline (coach, 18/11); the
planned tests were fixed at half size:

| Model | ACDC, full size | ACDC, half size |
| --- | --- | --- |
| Plain fine-tuning | 29.7 | 35.6 |
| Synthetic fog, night, rain and snow | 31.5 | 37.1 |
| + FDA with unlabeled ACDC train images | 35.6 | 42.4 |
| + self-training on ACDC drives absent from val | 39.2 | 44.5 |

SegFormer-B0 as a control, ACDC val at full size, mean of 5 seeds:

| Step | DeepLabV3+ | SegFormer-B0 |
| --- | --- | --- |
| Cityscapes weights, not fine-tuned (one model) | 30.3 | 41.1 |
| Plain fine-tuning | 29.7 | 35.8 |
| Synthetic weather + FDA | 35.6 | 37.6 |
| + self-training | 39.2 | 40.9 |

The recipe gains 5.0 points on SegFormer over plain fine-tuning (Welch, p 0.00079), but at full size only
brings it back to the level of its Cityscapes weights. The two models also differ in Cityscapes training and optimizer, so this is not a
controlled test of the architecture.

ACDC test, from the test server (self-training on all ACDC train images, full size; one checkpoint per
model, seed 0, not chosen among seeds):

| Model | ACDC test | Rank among unsupervised entries | Same model on val |
| --- | --- | --- | --- |
| DeepLabV3+ MobileNetV2 | **40.17** | 60 of 72 | 38.49 |
| SegFormer-B0 | **42.10** | 59 of 72 | 42.48 |

SegFormer's lead on test comes from two classes, building and sky. Over 5 seeds the DeepLabV3+ model
averages 39.5 ± 1.2 on val. Ranks are against the public leaderboard of 2026-12-16
(`results/acdc_leaderboard.md`, `results/acdc_leaderboard_segformer.md`); our entries are private.

All test sets and every other run: `results/summary.md`. Every planned comparison at both sizes:
`results/half_vs_full.md`. How each number was obtained, and what it does not show: `EXPERIMENT_LOG.md`.

## What is where

- `EXPERIMENT_LOG.md`: every experiment, newest first. Each entry gives the setup and the reading rule
  fixed before the run, then the raw numbers. This is the source for the poster and the report.
- `report/`: the project report, Word and PDF.
- `results/`: `summary.md` (final-step mIoU of every run group), JSON results and figures.
- `runs/<name>_s<seed>/`: `args.json` and `log.jsonl` (losses and evaluations) of each run.
  `runs/batch_*.log` is the console output of each batch.
- Not in the repository: checkpoints (`*.pth`, 4.7 GB) and the datasets.

| Code | Purpose |
| --- | --- |
| `prepare_data.py` | Resizes the raw datasets, converts labels to train ids, writes `index.json` |
| `data.py`, `labels.py`, `metrics.py` | Dataset, the 19 classes, confusion matrix and mIoU |
| `weather.py` | Synthetic fog, night, rain and snow, FDA, colour jitter |
| `models.py`, `dilated_patch.py` | VainF's DeepLabV3+, and an exact rewrite of dilated convolutions that is 8.5× faster on ROCm |
| `segformer.py`, `convert_segformer_checkpoint.py` | SegFormer-B0 in plain PyTorch, and the check and conversion of NVIDIA's weights |
| `train.py` | Fine-tuning, optionally with pseudo-labelled ACDC crops in half of each batch |
| `pseudo_labels.py`, `score_pseudo.py` | Pseudo-labels by the rule of the FDA code, and their accuracy (diagnostic only) |
| `ref_guided.py`, `align_report.py`, `ref_report.py` | Reference-guided pseudo-labels (`REF_GUIDED_PLAN.md`): filling from the clear-weather photo, how many pairs align, and the accuracy of what was filled |
| `evaluate.py`, `evaluate_runs.py`, `evaluate_matched.py`, `evaluate_sliding.py` | Evaluation; the last one repeats SegFormer's published Cityscapes test |
| `run_experiments.sh`, `run_ref_guided.sh` | Every training run in order; the reference-guided labels before training. Finished work is skipped |
| `summarize_runs.py`, `compare_runs.py` | Writes `results/summary.md`; paired test between two run groups, seed by seed |
| `compare_sizes.py` | Repeats every planned comparison at half and full size: `results/half_vs_full.md` |
| `predict_test.py`, `export_weights.py`, `check_submission.py`, `leaderboard_rank.py` | Files for the ACDC test server, their checks, and the rank of a score |
| `check_*.py` (the others) | Tests on generated fake data |
| `show_*.py`, `prediction_figure.py` | Figures; the last one builds Fig. 4 of the report from `results/prediction_examples/` |
| `bench_ops.py`, `diagnose_*.py`, `convert_vainf_checkpoint.py` | One-off benchmarks, diagnostics and the weight conversion |

## Setup

- Python 3.10, torch 2.9.1 and torchvision 0.24 (ROCm 7.2 on an AMD RX 9070 under WSL 2), OpenCV,
  NumPy, SciPy. Training runs in fp32; see `EXPERIMENT_LOG.md` for the ROCm notes.
- Starting weights: `best_deeplabv3plus_mobilenet_cityscapes_os16.pth` from the
  [VainF repository](https://github.com/VainF/DeepLabV3Plus-Pytorch), converted once with
  `convert_vainf_checkpoint.py`. For SegFormer-B0: `pytorch_model.bin` and `config.json` from
  [NVIDIA's Cityscapes checkpoint](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024),
  converted with `convert_segformer_checkpoint.py`.
- Data: Cityscapes, ACDC, Foggy Driving and BDD100K each need their own registration and are not
  redistributed here. `prepare_data.py` lists the expected folder layout.

```bash
python prepare_data.py --cityscapes ~/datasets/cityscapes --acdc ~/datasets/acdc --out ~/datasets/prepared
python check_pipeline.py && python check_weather.py && python check_train.py
bash run_experiments.sh
python summarize_runs.py --out results/summary.md
```

`third_party/vainf/` is the model code of VainF/DeepLabV3Plus-Pytorch at commit 4e1087d, under its MIT
license.

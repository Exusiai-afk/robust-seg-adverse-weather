# Robust semantic segmentation in adverse weather

KU Leuven Deep Learning final project. We fine-tune DeepLabV3+ with a MobileNetV2 backbone from public
Cityscapes weights, and test it on real adverse weather: ACDC, Foggy Driving and BDD100K. The question
is how much of the adverse-weather gap we can close without adverse-weather labels.

## Results so far

mIoU on ACDC val, mean of 5 seeds, final checkpoint. Full size is the headline (coach, 18/11); the
planned tests were fixed at half size:

| Model | ACDC, full size | ACDC, half size |
| --- | --- | --- |
| Plain fine-tuning | 29.7 | 35.6 |
| Synthetic fog, night, rain and snow | 31.5 | 37.1 |
| + FDA with unlabeled ACDC train images | 35.6 | 42.4 |
| + self-training on ACDC drives absent from val | 39.2 | 44.5 |

ACDC test, from the test server (one submission: self-training on all ACDC train images, seed 0, full
size): **40.17** mIoU. The same model scores 38.49 on val at full size; 5 seeds average 39.5 ± 1.2.

All test sets and every other run: `results/summary.md`. Every planned comparison at both sizes:
`results/half_vs_full.md`. How each number was obtained, and what it does not show: `EXPERIMENT_LOG.md`.

## What is where

- `EXPERIMENT_LOG.md`: every experiment, newest first. Each entry gives the setup and the reading rule
  fixed before the run, then the raw numbers. This is the source for the poster and the report.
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
| `train.py` | Fine-tuning, optionally with pseudo-labelled ACDC crops in half of each batch |
| `pseudo_labels.py`, `score_pseudo.py` | Pseudo-labels by the rule of the FDA code, and their accuracy (diagnostic only) |
| `ref_guided.py`, `align_report.py`, `ref_report.py` | Reference-guided pseudo-labels (`REF_GUIDED_PLAN.md`): filling from the clear-weather photo, how many pairs align, and the accuracy of what was filled |
| `evaluate.py`, `evaluate_runs.py`, `evaluate_matched.py` | Evaluation |
| `run_experiments.sh`, `run_ref_guided.sh` | Every training run in order; the reference-guided labels before training. Finished work is skipped |
| `summarize_runs.py`, `compare_runs.py` | Writes `results/summary.md`; paired test between two run groups, seed by seed |
| `compare_sizes.py` | Repeats every planned comparison at half and full size: `results/half_vs_full.md` |
| `check_*.py` | Tests on generated fake data |
| `show_*.py` | Figures |
| `bench_ops.py`, `diagnose_*.py`, `convert_vainf_checkpoint.py` | One-off benchmarks, diagnostics and the weight conversion |

## Setup

- Python 3.10, torch 2.9.1 and torchvision 0.24 (ROCm 7.2 on an AMD RX 9070 under WSL 2), OpenCV,
  NumPy, SciPy. Training runs in fp32; see `EXPERIMENT_LOG.md` for the ROCm notes.
- Starting weights: `best_deeplabv3plus_mobilenet_cityscapes_os16.pth` from the
  [VainF repository](https://github.com/VainF/DeepLabV3Plus-Pytorch), converted once with
  `convert_vainf_checkpoint.py`.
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

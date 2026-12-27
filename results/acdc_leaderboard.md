# ACDC test leaderboard: where 40.17 ranks

Public semantic-segmentation entries, task "all adverse conditions" (2000 test images), from `acdc_leaderboard_semseg_2026-12-16.json` (newest entry 2026-11-24). Made by `leaderboard_rank.py`.

| Group | Entries | Above | Below | Rank of our score |
| --- | --- | --- | --- | --- |
| All entries | 168 | 155 | 13 | 156 of 169 |
| Unsupervised only (our category) | 71 | 59 | 12 | 60 of 72 |

Unsupervised entries around our score (rank among 71 UDA entries):

| Rank | mIoU | Method | Date |
| --- | --- | --- | --- |
| 54 | 45.74 | FDA_Cityscapes_to_ACDC_stage_2_with_SSL_ensemble | 2021-02-10 |
| 55 | 45.29 | YOTO - CISS source - DeepLabv2 | 2025-01-07 |
| 56 | 44.52 | CISS source - DeepLabv2 - SGD | 2025-01-07 |
| 57 | 43.67 | RefineNet-res101-Cityscapes | 2021-02-10 |
| 58 | 42.88 | SFSU_synthetic_beta_0.005_trainval_refined | 2021-03-16 |
| 59 | 41.65 | DeepLabv3+_xception71_dpc_cityscapes_trainfine | 2021-02-10 |
| (60) | **40.17** | **ours: DeepLabV3+ MobileNetV2, self-training** | 2026-11-19 |
| 61 | 39.54 | Cityscapes_to_ACDC_exp10 | 2022-04-11 |
| 62 | 39.04 | CLAN_Cityscapes_to_ACDC_90000 | 2021-02-10 |
| 63 | 37.97 | DeepLabv2_Cityscapes | 2021-02-10 |
| 64 | 37.71 | BDL_Cityscapes_to_ACDC_80000 | 2021-02-10 |
| 65 | 36.44 | SABRNet | 2026-05-21 |
| 66 | 36.09 | MRNet_rectifying_Cityscapes_to_ACDC_stage_2_with_SSL_50000 | 2021-02-10 |

The ACDC paper's 18 models without ACDC labels (its Tables 2 and 4, uploaded February and March 2021): 8 above our score, 10 below.

| mIoU | Entry |
| --- | --- |
| 53.43 | GCMA |
| 48.94 | MGCDA |
| 47.85 | DMAda |
| 47.12 | CMAda |
| 45.74 | FDA_Cityscapes_to_ACDC_stage_2_with_SSL_ensemble |
| 43.67 | RefineNet-res101-Cityscapes |
| 42.88 | SFSU_synthetic_beta_0.005_trainval_refined |
| 41.65 | DeepLabv3+_xception71_dpc_cityscapes_trainfine |
| 39.04 | CLAN_Cityscapes_to_ACDC_90000 |
| 37.97 | DeepLabv2_Cityscapes |
| 37.71 | BDL_Cityscapes_to_ACDC_80000 |
| 36.09 | MRNet_rectifying_Cityscapes_to_ACDC_stage_2_with_SSL_50000 |
| 35.25 | HRNet_w48_cityscapes_cls19_1024x2048_trainset |
| 34.64 | SIM_Cityscapes_to_ACDC_stage_2_with_SSL_80000 |
| 33.35 | AdaptSegNet_Cityscapes_to_ACDC_95000 |
| 33.11 | DANet_Cityscapes |
| 32.75 | CRST_Cityscapes_to_ACDC |
| 32.68 | ADVENT_Cityscapes_to_ACDC_80000 |

Strongest unsupervised entries:

| mIoU | Method | Date |
| --- | --- | --- |
| 80.79 | GtA 128dim | 2026-01-06 |
| 80.57 | GtA | 2025-09-10 |
| 79.85 | QueryDiff | 2025-04-05 |
| 79.09 | reproduce_res1 | 2025-10-21 |
| 78.75 | SoRA | 2024-09-07 |

Known published UDA methods in the list:

| mIoU | Method | Date |
| --- | --- | --- |
| 77.91 | VLTSeg | 2024-01-30 |
| 77.56 | Rein | 2024-01-28 |
| 76.48 | VLTSeg | 2023-11-11 |
| 69.55 | CISS | 2023-07-22 |
| 67.96 | HRDA | 2022-08-10 |
| 59.10 | SePiCo | 2023-01-29 |
| 55.36 | DAFormer | 2022-08-08 |

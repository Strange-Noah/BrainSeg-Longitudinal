# Met-Seg validation results (aggregate)

These are protocol v1 validation results (split `57f5af55…`) on 45 patients and 159 visits, for enhancing tissue (label 3). The test partition has not been used. All numbers are aggregates; per-visit records stay in private storage.

## How the numbers are computed

- **Main metric.** Patient-macro Dice from `research.evaluate`: 26-connectivity, an empty prediction on an empty reference counts as 1, and visit scores are averaged within each patient, then across patients.
- **Post-processing.** Connected components at a low probability threshold are kept if their peak reaches a high threshold. The headline numbers use no minimum component size.
- **Cross-tuning.** The thresholds are chosen on the validation partition, so the honest estimate is repeated patient-level 2-fold cross-tuning. In each of 50 repeats, the 45 patients are split in half. Thresholds are chosen on one half and scored on the other, and then the halves swap. The table reports the mean over repeats and the 5th–95th percentile in brackets. The brackets reflect only how the patients were split, not patient-level sampling uncertainty.
- **Plain 0.5.** A single threshold of 0.5 with no tuning.

## Thresholds tuned, no minimum size (headline)

| Model | Plain 0.5 Dice | Plain 0.5 FP/scan | Cross-tuned Dice | Cross-tuned FP/scan | Paired gain |
|---|---|---|---|---|---|
| V2 axial (4 MR channels) | 0.476 | 8.18 | 0.493 [0.486, 0.495] | 4.37 | — |
| V3 axial (40 channels, anatomy init) | 0.494 | 6.32 | 0.507 [0.503, 0.508] | 3.00 | +0.014 [0.009, 0.020] vs V2, better in 50/50 repeats |
| Coronal member alone | 0.430 | 17.02 | 0.432 [0.425, 0.435] | 8.87 | — |
| Sagittal member alone | 0.434 | 14.21 | 0.440 [0.438, 0.441] | 6.75 | — |
| **Tri-view fusion (V3 + coronal + sagittal)** | 0.484 | 6.36 | **0.545 [0.539, 0.548]** | **0.97** | +0.038 [0.033, 0.044] vs V3, better in 50/50 repeats |

Notes:

- The coronal and sagittal members are weaker on their own. Their value is in the fusion, where they cut false positives.
- Adding a cross-tuned minimum component size gives V3 0.544 and the tri-view fusion 0.546. This filter is reported separately because it hides differences between models.

## Official evaluator at one fixed configuration (optimistic)

Each model was exported with the configuration that scored best on these same visits (`research.evaluate.export`). These numbers are therefore in-sample and higher than the cross-tuned ones. They are included for the secondary metrics.

| Model | Config (low / high / min mm³) | Dice | HD95 (mm) | Lesion sensitivity | FP / scan | Abs. volume error (mm³) |
|---|---|---|---|---|---|---|
| V2 | 0.7 / 0.99 / 0 | 0.495 | 50.2 | 0.623 | 4.35 | 1162 |
| V3 | 0.5 / 0.99 / 0 | 0.508 | 45.9 | 0.630 | 2.99 | 1137 |
| Tri-view fusion | 0.3 / 0.85 / 0 | 0.552 | 38.3 | 0.558 | 0.96 | 1262 |

All values are patient-macro.

## Status

- **Stage-2 3D refiner:** in progress. It aims to re-score the candidates the fusion keeps and refine their boundaries.
- **Final model:** after model selection on training folds, it will be retrained on all training visits and evaluated once on the test partition.
- **nnU-Net comparison:** a same-split nnU-Net v2 3d_fullres baseline is prepared but not trained yet.

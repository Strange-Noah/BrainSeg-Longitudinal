# Phase II-R / III Foundation

## Decision

Keep L0 as the provisional working baseline. Across three common pilot follow-ups, neither the Strict-proxy location Oracle nor the target-mask Oracle improved fixed-candidate B beyond L0. R1 and R2 tied L0 on the number of 5 mm matches. R3 produced one fewer match. The next registration selection requires an independently reviewed cohort or a measurable downstream ceiling. [Frozen protocol](PROTOCOL.md)

## Phase 0–II crosswalk

| Earlier evidence | Supplemental L/C/S result | Interpretation |
| --- | --- | --- |
| Phase 0–I Tri-view candidate overlap 21/28 at 0.30 | 137 candidate components, 20/28 at 2 mm, 22/28 at 5 mm and 24/28 at 10 mm | Positive voxel overlap and centroid proximity use different criteria. |
| Phase 0–I final decoder 19/28 and 3 FP | Fixed-pool 0.85 yields 19/28 and 3 FP, with conditional recall 19/22 | Agreement here does not make the definitions interchangeable. |
| Phase I stage attribution showed weak and peak-rejected lesions | Five-visit pool AUC 0.94229, AP 0.86877. At 0.75 the pool gives 20/28, 4 FP, and 20/22 conditional recall. At 0.65 it gives 20/28 and 14 FP. | AUC and AP are candidate-conditional. FROC includes all five visits, including the empty reference visit. |
| Phase II Strict overlap Dice R0/R1/R2/R3 0.38062/0.38062/0.35562/0.06110 | L/C/S uses all 23 current lesions for visit-local localization, 3 common localized lesions for conditional contours, and 4 Strict identity proxies for Oracle construction. | Keep the historical evaluator and its denominator. |

The 137-candidate bank includes 115 fixed negatives, zero distance-defined duplicates, zero overlap merges and one overlap split. FROC points and ROC false-positive rates are in the summary. The 5 mm bank's 22/28 candidate sensitivity times 19/22 conditional recall yields 19/28 final sensitivity at 0.85. At 5 mm, the MetSeg center-sphere search averages 13,656 mm³ per visit and covers 74.24% of lesion voxels when each GT lesion receives equal weight. The smallest tested radius providing 90% coverage is 2, 5 or 10 mm for 7, 12 and 7 lesions respectively, with 2 unresolved within the grid. [Aggregate metrics](SUMMARY.json) · [Phase 0–I](https://www.kaggle.com/code/mathewzhou/novo-metseg-phase-0i-20261206-final) · [Phase II acceptance](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/d765f17a30690d3dbbbfb2986bb70fe663ab2daf/experiments/metseg_longitudinal_phase_ii/ACCEPTANCE.md)

## R-E5 registration localization

Each method starts from the same 18 historical reviewed component IDs. All 18 survive nearest-neighbor rendering. Search volume averages over three follow-ups. Centroid error uses matched lesions at 5 mm.

| Method | Matched at 2/5/10 mm of 23 | Median distance at 5 mm | 5 mm GT coverage | 5 mm search mm³/visit | Common Dice / HD95 / ASSD / Surface Dice |
| --- | --- | ---: | ---: | ---: | --- |
| R0 | 3 / 4 / 5 | 1.485 mm | 15.49% | 3,050 | 0.432 / 2.195 mm / 0.997 mm / 0.668 |
| R1 | 3 / 4 / 5 | 1.485 mm | 15.47% | 3,049 | 0.432 / 2.195 mm / 0.997 mm / 0.668 |
| R2 | 3 / 4 / 5 | 1.392 mm | 15.57% | 3,045 | 0.408 / 2.445 mm / 0.973 mm / 0.686 |
| R3 | 0 / 3 / 5 | 2.974 mm | 10.00% | 3,050 | 0.081 / 4.225 mm / 1.945 mm / 0.307 |

Three GT IDs localize under every method. Propagated-mask volume-change MAE on those same identity-proxy pairs is 151.68, 151.68, 143.45 and 151.73 mm³ respectively. The prior reviewed volume is the exact starting reference in this diagnostic. The absolute error therefore reflects how a transported historical contour estimates current volume. Nineteen current lesions lack Strict identity evidence. All three follow-ups still contribute to visit-local matching. [Reproducible summary](SUMMARY.json)

## R-E6 sensitivity and R-E7 ceiling

| RAS x offset | Rendered mask shift magnitude | Predicted-history 5 mm matches | Fixed B TP / FP | Normalized joint MRI absolute difference |
| ---: | ---: | ---: | --- | ---: |
| −5 mm | 5.10 mm | 1/23 | 16 / 3 | 0.312 |
| −2 mm | 1.92 mm | 4/23 | 17 / 3 | 0.266 |
| 0 mm | 0.00 mm | 4/23 | 17 / 3 | 0.224 |
| +2 mm | 1.92 mm | 4/23 | 17 / 3 | 0.261 |
| +5 mm | 5.10 mm | 2/23 | 16 / 3 | 0.309 |

Mask-only and joint yield the same B outcomes because B sees the shifted mask and frozen current candidate bank. The joint MRI diagnostic samples the historical MRI at fixed source points and compares its displaced placement in the current MRI with linear interpolation. It is a normalized intensity proxy on shared nonzero support, which can vary by perturbation. Mask-only leaves the MRI at the 0 mm control and introduces relative image–mask displacement. The nearest-neighbor lattice introduces the difference between requested and rendered shifts; no foreground voxels left the native FOV in these arms. Model A's image/Mask dependence remains a GPU diagnostic.

Zero prior yields **16/23, 3 FP**. L0 predicted prior, L0 reviewed prior, shape-preserving location Oracle, target Mask Oracle and L0 predicted plus 2 mm support each yield **17/23, 3 FP**. The two Oracles alter only the four Strict reviewed-history slots and retain the rest of that input history. The predicted-history arm retains its original historical FP. The measured ceiling is conditional on the frozen candidate bank and decoder settings. It does not estimate an A forward ceiling. The ±5 mm changes show vulnerability to sufficiently large perturbation, while the Oracles give no evidence that the current L0 spatial placement is a limiting factor for this B Pilot. R-E8/R-E9 stay conditional. [Private archive index](ASSETS.json)

## Verification and remaining evidence

Five synthetic tests passed. They exercise millimeter/affine geometry, multiple candidate assignments, merge and split behavior, tiny components, misses, empty references, threshold ties and counts, shape at a shared center and surface/volume units. The five private visit ledgers retain the overlap graph, candidate IDs, distances, fixed-label membership, Strict links, history IDs and B accept/support lineage. Historical source components preserve their IDs through transformation. [Test record](TEST_RESULTS.txt)

The five-visit Pilot is exploratory. The data available here include no independently reviewed longitudinal identity reference. A published Swin size sweep offers prior evidence for III-V. No compatible case-level Swin cache reference or matched prediction artifact was confirmed for these five scans, so no numerical complementarity claim is made. [Swin size sweep](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/cda028d6cebbcc31daf13de386bf2fe5505cb73b/outputs/swin_unetr_bmets/lesion_uniform_multiscale_p05/component_size_sweep_v1/component_size_sweep.json) · [Next-phase matrix](MATRIX.md)

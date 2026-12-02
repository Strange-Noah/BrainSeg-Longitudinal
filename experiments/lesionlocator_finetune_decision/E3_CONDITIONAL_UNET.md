# E3 Conditional U-Net isolation

The formal condition uses frozen fold 0 with T1c, L0 as P*, teacher-forced historical prompts, no mirroring, and the official adapted native exporter. U0 is direct propagated history, U1 is the ROI/padding/export control, and U2 is the frozen official U-Net on the identical input path. The follow-up annotation is read in the scoring path after the formal forwards. U3–U6 use a separate frozen diagnostic subset and a fixed diagnostic ROI.

## Verified launch and equivalence

- [Exact inference source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/0d15c4738bba0c316f21244a11c099e40ec5d3f2)
- [Private input publication](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46821719334) recovered private version 1 with SHA-256 `f4faec570e13d9e8d3b382dcd788317d9266703ba377515b81418b9cd9c07b98`. The lease expires 2026-12-03 14:01:19 Asia/Shanghai. The free session cap is 33,058 seconds.
- [Provider execution](https://www.kaggle.com/code/mathewzhou/novo-lesionlocator-decision-46821719334) logged formal CUDA forwards on both T4 devices starting at 2026-12-02 14:12:45 Asia/Shanghai.
- The same-session equivalence test produced exact concatenated inputs, a maximum embedded-logit absolute difference of 0, and identical native binary masks. The private smoke archive SHA-256 is `48fa8e55df9b0624dee33391d80ceb88e02a70d82ce9a9336ddca517b5cef13b`. The [independent recovery job](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46822987488) verified the archive and emitted formal coverage.

## Independently verified formal results

The [terminal collector](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876077609) verified **45 patients, 159 examinations and 114 adjacent pairs**, including the common **38-patient, 98-pair** cohort. It recovered each new archive by SHA-256. The technical equivalence check shared the formal GPU session. This condition used frozen L0 propagation and frozen official U-Net weights, with target GT held for scoring and separately authorized diagnostics.

### Full validation

| Arm | Mean pair Dice | GT-positive Dice | Patient macro | Matched/GT | Sensitivity | FP/pair | GT-empty / GT-positive FP | HD95 mm (n) | Absolute volume error mm³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U0 | 0.3317 | 0.3186 | 0.3199 | 382/597 | 63.99% | 5.6667 | 18 / 628 | 30.03 (99) | 2220.16 |
| U1 | 0.3279 | 0.3144 | 0.3161 | 375/597 | 62.81% | 5.9035 | 18 / 655 | 29.97 (99) | 2207.04 |
| U2 | 0.1814 | 0.1425 | 0.1784 | 138/597 | 23.12% | 6.2456 | 32 / 680 | 50.27 (92) | 2961.82 |

| Reference subset | Patients | Proxies | U1−U0 geometry | U2−U1 network | U2−U0 total |
|---|---:|---:|---:|---:|---:|
| strict | 41 | 335 | -0.0128 [-0.0222, -0.0042] | -0.2074 [-0.2717, -0.1397] | -0.2202 [-0.2829, -0.1544] |
| extended_only | 10 | 18 | +0.0016 [-0.0038, +0.0075] | -0.0400 [-0.1141, +0.0412] | -0.0383 [-0.1131, +0.0434] |

### Common validation cohort

| Arm | Mean pair Dice | GT-positive Dice | Patient macro | Matched/GT | Sensitivity | FP/pair | GT-empty / GT-positive FP | HD95 mm (n) | Absolute volume error mm³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U0 | 0.3358 | 0.3207 | 0.3305 | 268/426 | 62.91% | 2.2551 | 18 / 203 | 30.91 (85) | 2403.62 |
| U1 | 0.3323 | 0.3169 | 0.3269 | 265/426 | 62.21% | 2.3776 | 18 / 215 | 30.87 (85) | 2401.43 |
| U2 | 0.1965 | 0.1524 | 0.1970 | 104/426 | 24.41% | 5.6939 | 32 / 526 | 51.04 (78) | 2984.82 |

| Reference subset | Patients | Proxies | U1−U0 geometry | U2−U1 network | U2−U0 total |
|---|---:|---:|---:|---:|---:|
| strict | 36 | 234 | -0.0120 [-0.0225, -0.0025] | -0.1987 [-0.2703, -0.1241] | -0.2108 [-0.2803, -0.1384] |
| extended_only | 8 | 14 | -0.0007 [-0.0057, +0.0026] | -0.0300 [-0.1188, +0.0670] | -0.0307 [-0.1224, +0.0685] |

Formal pair Dice uses the shared empty–empty convention; GT-positive Dice restricts to the positive subset. Patient-macro effects and 95% bootstrap intervals use patients as the resampling unit. Strict and Extended-only results use different reference proxies and denominators.

## Historical adapted TrackNet comparison

| Cohort and arm | Mean pair Dice | GT-positive Dice | Patient macro | Matched/GT | Sensitivity | FP/pair | GT-empty / GT-positive FP | HD95 mm (n) | Absolute volume error mm³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full L1-Warp | .2006 | .1735 | .1998 | 240/597 | 40.20% | 7.675 | 18 / 857 | 31.17 (99) | 2158.0 |
| Full L1-Final | .1365 | .0928 | .1352 | 103/597 | 17.25% | 6.184 | 29 / 676 | 50.41 (95) | 2918.8 |
| Full L2 | .0605 | .0670 | .0717 | 80/597 | 13.40% | 5.614 | 53 / 587 | 54.98 (89) | 3845.2 |
| Common L1-Warp | .2098 | .1789 | .2146 | 176/426 | 41.31% | 4.020 | 18 / 376 | 31.87 (85) | 2176.4 |
| Common L1-Final | .1477 | .0974 | .1450 | 82/426 | 19.25% | 5.694 | 29 / 529 | 50.67 (81) | 3040.1 |
| Common L2 | .0667 | .0751 | .0762 | 66/426 | 15.49% | 4.898 | 53 / 427 | 55.17 (78) | 3907.1 |

The observed U2 minus adapted L1-Final union patient-macro difference is approximately +0.0432 on the full cohort and +0.0520 on the common cohort, based on the displayed historical means. L2 is a historical autoregressive comparator with a different prompt policy. [Historical adapted benchmark](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/e75b9e67829c0ff8e381f18de350ca041bc75d00/experiments/lesionlocator_adaptation/FINAL_ADAPTED_RESULTS.md)

## Diagnostic subset

The [CPU evidence export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876795020) independently verified the frozen coverage of **32 Strict and 16 Extended-only** identities. All target-assisted conditions are reported only here. Input Dice compares the native prompt to the named target; the controlled gain uses its matching ROI and export path.

| Group and condition | Total / scored | Nonempty | Mean output Dice | Mean native input Dice | Mean passthrough Dice | Mean controlled gain |
|---|---:|---:|---:|---:|---:|---:|
| extended_only/U2-control | 16 / 16 | 13 | 0.1611 | 0.2140 | 0.2165 | -0.0554 |
| extended_only/U3 | 16 / 16 | 13 | 0.1697 | 0.5131 | 0.3990 | -0.2293 |
| extended_only/U4 | 16 / 16 | 14 | 0.2088 | 0.7251 | 0.5833 | -0.3745 |
| extended_only/U5 | 16 / 16 | 14 | 0.2306 | 1.0000 | 0.7771 | -0.5465 |
| extended_only/U6-MRI-null | 16 / 16 | 5 | 0.0000 | Unavailable | Unavailable | Unavailable |
| extended_only/U6-Prompt-null | 16 / 16 | 12 | 0.0000 | Unavailable | Unavailable | Unavailable |
| extended_only/U6-Prompt-shift-10 | 16 / 16 | 13 | 0.1010 | Unavailable | Unavailable | Unavailable |
| extended_only/U6-Prompt-shift-2 | 16 / 16 | 14 | 0.1568 | Unavailable | Unavailable | Unavailable |
| extended_only/U6-Prompt-shift-5 | 16 / 16 | 14 | 0.1343 | Unavailable | Unavailable | Unavailable |
| extended_only/U6-Same-scan | 16 / 16 | 12 | 0.2075 | Unavailable | Unavailable | Unavailable |
| strict/U2-control | 32 / 32 | 29 | 0.1921 | 0.3779 | 0.3717 | -0.1796 |
| strict/U3 | 32 / 32 | 29 | 0.1889 | 0.4668 | 0.4400 | -0.2511 |
| strict/U4 | 32 / 32 | 27 | 0.2405 | 0.7217 | 0.6756 | -0.4351 |
| strict/U5 | 32 / 32 | 29 | 0.2389 | 1.0000 | 0.8702 | -0.6313 |
| strict/U6-MRI-null | 32 / 32 | 2 | 0.0000 | Unavailable | Unavailable | Unavailable |
| strict/U6-Prompt-null | 32 / 32 | 18 | 0.0000 | Unavailable | Unavailable | Unavailable |
| strict/U6-Prompt-shift-10 | 32 / 32 | 26 | 0.0334 | Unavailable | Unavailable | Unavailable |
| strict/U6-Prompt-shift-2 | 32 / 32 | 29 | 0.1704 | Unavailable | Unavailable | Unavailable |
| strict/U6-Prompt-shift-5 | 32 / 32 | 26 | 0.0762 | Unavailable | Unavailable | Unavailable |
| strict/U6-Same-scan | 32 / 32 | 22 | 0.2102 | Unavailable | Unavailable | Unavailable |

The private refinement figures show prompt Dice versus output, controlled gain, input centroid error and size-band responses. The export receipt fingerprints the figures. The null and shifted prompts are artificial diagnostic perturbations.

## Execution resources

| Worker | Patients | Pairs | Formal forwards | Active worker h | Pairs/worker h | Median / P95 GPU utilization |
|---|---:|---:|---:|---:|---:|---:|
| cuda:0 | 19 | 45 | 530 | 4.37 | 10.31 | 0.0 / 0.0% (1574 samples) |
| cuda:1 | 26 | 69 | 448 | 3.82 | 18.05 | 0.0 / 0.0% (1381 samples) |

The largest observed CUDA allocation was 4.57 GiB, peak reservation 6.25 GiB, and sampled worker RSS 4.59 GiB. Worker-hours sum across both devices. Per-device patch/inference and native export/compression wall times appear in the terminal CPU export. These timings combine the named work within each interval.

[Technical acceptance](ACCEPTANCE.md) · [Propagation freeze](PROPAGATION_FREEZE.json) · [Execution handoff](HANDOFF.md)

## Exact patient-level historical comparisons

The CPU export joined archived adapted TrackNet and current E3 records within the same patient and frozen follow-up order. Strict bypass joins also required the same historical and target lesion identity. The intervals are paired over patients. Extended-only bypass has no archived identity-matched comparator. L2 remains a historical autoregressive reference.

| Cohort | Contrast | Patients | Δ Dice | 95% paired interval |
|---|---|---:|---:|---:|
| all | U1 − U0 union | 45 | -0.0039 | [-0.0077, -0.0001] |
| all | U2 − U1 union | 45 | -0.1377 | [-0.1950, -0.0822] |
| all | U2 − U0 union | 45 | -0.1415 | [-0.1981, -0.0869] |
| all | U2 − L1-Final union | 45 | +0.0432 | [+0.0115, +0.0779] |
| all | U2 − L1-Final Strict | 41 | +0.0735 | [+0.0352, +0.1174] |
| common | U1 − U0 union | 38 | -0.0035 | [-0.0081, +0.0007] |
| common | U2 − U1 union | 38 | -0.1299 | [-0.1926, -0.0674] |
| common | U2 − U0 union | 38 | -0.1335 | [-0.1953, -0.0722] |
| common | U2 − L1-Final union | 38 | +0.0520 | [+0.0211, +0.0894] |
| common | U2 − L1-Final Strict | 36 | +0.0740 | [+0.0316, +0.1235] |

The [independent supplemental CPU export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46881666601) audited the exact E3 `formal/` prefix. It found the expected 45 patient archives and 45 companion receipts, with 45 unique archive SHA-256 values, zero missing or unexpected keys, zero orphaned formal objects and zero remaining formal patients. The broader campaign namespace also contains smoke, input, diagnostic, submission, budget, and report records. The formal-prefix anomaly check did not enumerate or certify that entire namespace. The separate terminal and diagnostic checks verified their named receipts.

In private R2, `prompt-dependence.png` contains both the 0/2/5/10 mm shift response and the paired Prompt-null, MRI-null and Same-scan comparisons to Control, stratified by Strict and Extended-only. SHA-256 `f82ce42a75d1cfaa3f441d74b1572e71fc35624d58ca29a8503fc043d38566c6`, 154,743 bytes. The CPU exporter independently verified the figure bytes.

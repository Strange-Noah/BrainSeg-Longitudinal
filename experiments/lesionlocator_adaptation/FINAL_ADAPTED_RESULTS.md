# Adapted LesionLocator-BMETS formal benchmark

## Completion and provenance

Independent checksum recovery verified **45/45 patients, 159/159 examinations and 114/114 adjacent pairs**. The original-comparison cohort has **38 patients and 98 pairs**. The last observed Kaggle status was `COMPLETE`. The two smoke pairs have their own namespace and are excluded from the formal counts. The independently recovered summary and cohort tally are available in the [terminal collector](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46521860641).

[Governance and launch handoff](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/de11ca774d8e56be343a94083df6c0868f5da947/experiments/lesionlocator_adaptation/BENCHMARK_HANDOFF.md) records the repository rename, eight retained branches, baseline preservation, main protections and verified initial GPU launch. Source, plans and checkpoint identity is verified when the worker loads the adapted predictor and again when the collector reads the archived receipt.

- Exact [GPU source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/b80e4babeaae14dfcdab5f3a5370d8d6fe51ef29) and [frozen configuration](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/91180e4e7deba030ee52fddf4517c72e2cfd229d/experiments/lesionlocator_adaptation/FREEZE.json).
- Adapted plans SHA-256 `70be3284157a1122dd8c49b33ad1f852a970a2b6888f400b16b34b487d75fa93`. Official checkpoint fold 0, T1c, raw label 3 prompts, no mirroring.
- [N1–S3 CPU acceptance](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46305061533), [unmodified baseline G0/L0](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/00b04dc62628656f68f0b3fa301d5d1986f82898/experiments/lesionlocator_benchmark/CPU_RESULTS.md), and [original GPU results](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/96552e980df215a0cac93d1a814acdcce7f315a8/experiments/lesionlocator_benchmark/FINAL_RESULTS.md).

## Direct comparison on matched cases

| Condition | Mean pair Dice | Positive-pair Dice | Patient macro Dice | Detected / GT | Sensitivity | FP/pair | FP empty / positive GT | HD95 mm (defined) | Mean abs. volume error mm³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original L0 | 0.3358 | 0.3207 | 0.3305 | 268/426 | 62.91% | 2.255 | 18 / 203 | 30.91 (85) | 2403.6 |
| Original L1-Warp | 0.1646 | 0.1279 | 0.1671 | 171/426 | 40.14% | 3.704 | 15 / 348 | 33.59 (85) | 2382.6 |
| Original L1-Final | 0.1055 | 0.0039 | 0.0907 | 6/426 | 1.41% | 0.398 | 1 / 38 | 80.24 (29) | 2853.3 |
| Original L2 | 0.0923 | 0.0006 | 0.0794 | 2/426 | 0.47% | 0.184 | 2 / 16 | 72.67 (12) | 2952.2 |
| Adapted L0 | 0.3358 | 0.3207 | 0.3305 | 268/426 | 62.91% | 2.255 | 18 / 203 | 30.91 (85) | 2403.6 |
| Adapted L1-Warp | 0.2098 | 0.1789 | 0.2146 | 176/426 | 41.31% | 4.020 | 18 / 376 | 31.87 (85) | 2176.4 |
| Adapted L1-Final | 0.1477 | 0.0974 | 0.1450 | 82/426 | 19.25% | 5.694 | 29 / 529 | 50.67 (81) | 3040.1 |
| Adapted L2 | 0.0667 | 0.0751 | 0.0762 | 66/426 | 15.49% | 4.898 | 53 / 427 | 55.17 (78) | 3907.1 |

Shared evaluator definitions apply. The patient macro averages patient means. Mean pair Dice includes the empty–empty convention; positive-pair Dice uses follow-ups with reference foreground. HD95 divides by only defined GT-positive scans. False positives are unmatched 26-connected union components. Conservative within-grid identity proxies cannot establish clinical longitudinal identity.

The adapted complete model detected 82 targets against 6 in the original run. FP/pair moved from 0.398 to 5.694. This comparison measures the combined adaptation. It cannot isolate intensity, spacing, or the Z-window as individual effects.

## Adapted evaluation on all recovered cases

| Condition | Mean pair Dice | Positive-pair Dice | Patient macro Dice | Detected / GT | Sensitivity | FP/pair | FP empty / positive GT | HD95 mm (defined) | Mean abs. volume error mm³ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adapted L0 | 0.3317 | 0.3186 | 0.3199 | 382/597 | 63.99% | 5.667 | 18 / 628 | 30.03 (99) | 2220.2 |
| Adapted L1-Warp | 0.2006 | 0.1735 | 0.1998 | 240/597 | 40.20% | 7.675 | 18 / 857 | 31.17 (99) | 1958.0 |
| Adapted L1-Final | 0.1365 | 0.0928 | 0.1352 | 103/597 | 17.25% | 6.184 | 29 / 676 | 50.41 (95) | 2918.8 |
| Adapted L2 | 0.0605 | 0.0670 | 0.0717 | 80/597 | 13.40% | 5.614 | 53 / 587 | 54.98 (89) | 3845.2 |

## Mechanism and runtime evidence

| L1 observation | Original | Adapted |
|---|---:|---:|
| T0 historical prompts | 489 | 489 |
| T1 preprocessed empty / historical prompts | 61/489 | 23/489 |
| T2 cropped / observed | 0/428 | 0/466 |
| T3 empty input prompt / observed | 4/428 | 2/466 |
| T4 finite deformation / observed | 428/428 | 466/466 |
| T5 native empty Warp / observed | 19/428 | 21/466 |
| T6 spatial padding compatibility adjustments | 428 | 466 |
| T7 empty local output / observed | 326/428 | 105/466 |
| T8 work positive to native empty | 19/102 | 13/361 |
| T8 native nonempty | 83 | 348 |

T6 mean native union GT coverage was 100.00% (413 measured) originally and 81.14% (448 measured) with adaptation. The corresponding reliable-proxy ROI coverage was 100.00% (228 measured) and 100.00% (234 measured). Per-instance traces separately preserve displacement statistics, original warp and native masks, and local U-Net and exporter observations.

- T9 original: 175/213 first-step IDs without a nonempty continuation, 5/60 later pairs with nonempty native output.
- T9 adapted: 68/213 first-step IDs without a nonempty continuation, 54/60 later pairs with nonempty native output.
- The shared evaluator's strict spatial reference proxy Dice and normalized contrast summaries are available in the [collector](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46521860641). Raw number of missed prompts and distinct output states are retained in the original private artifacts.
- Upper clipping of all lesion-region voxels in the paired cohort was 99.926% originally and 0.199% after adaptation. These use the fixed respective normalization on native intensities and offline GT regions only.
- Final adapted formal throughput: 0.101 pairs per combined worker-minute. Paired processing is distinct from wall time. Worker counts: {'cuda:0': 19, 'cuda:1': 26}.
- Summed official preprocessing, registration CUDA, local U-Net CUDA, native export and MRI transfer were 18404.9, 1218.4, 894.9, 4441.8 and 76.7 seconds, respectively.
- Peak PyTorch allocated/reserved memory was 4.68/8.26 GiB. Maximum sampled worker RSS was 4.77 GiB. The GPU device samples are retained with patient archives. The recorded totals do not decompose all remaining wall time into CPU wait versus other overhead.

## Handoff

The [GPU run](https://www.kaggle.com/code/mathewzhou/novo-lesionlocator-bmets-46399876854) and [recovery bridge](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/workflows/kaggle-benchmark.yml) retain the execution and recovery history. Medical data, individual reports, signed grants, logs containing case details, and detailed telemetry remain private. No new training, paid compute, sealed-test evaluation, or additional scientific condition was introduced.

## Final interpretation and long-tail completion

Kaggle returned `COMPLETE`. The terminal log spans 41,280.75 seconds (11 h 28 min), within the 12 h session limit. Both workers produced committed formal results. CUDA 0 contributed 19 patients and 50 pairs, and CUDA 1 contributed 26 patients and 64 pairs. The last patient's 2 pairs committed at 41,274.19 s, 3 h 38 min after the preceding patient commit. Logs continued to emit actual instance inference during this gap. That gap measures the interval between commits. The saved formal worker times totaled 67,706.87 seconds (18.81 worker-hours). At the terminal quota read the provider displayed 11.47 h used and 18.53 h remaining in the active free quota window. No second GPU submission was required.

On the 234 same-grid reference proxies in the paired cohort, mean Dice was 0.3935 for L0 in both runs, 0.1001 → 0.1553 for Warp, and 0.0020 → 0.0772 for Final. All-case adapted upper clipping in enhancing tissue was 0.219% across 1,842,482 voxels, and lower clipping was 0.077%. The median absolute normalized lesion–shell mean contrast across 144 eligible exams was 0.3897. The independent N2 verification uses its own 5 mm shell and reports the corresponding intensity diagnosis separately.

Adaptation reduced early prompt loss and increased foreground output. On the common cohort, the local U-Net empty rate fell from 76.17% to 22.53%, and the Final target detections rose from 6 to 82 of 426. The additional detections came with 519 additional unmatched Final components. Full-cohort L0 still delivered higher sensitivity and lower FP/pair than the adapted Final model. For L2, the positive-pair Dice improved in the common cohort while the overall Dice declined under the empty–empty convention. The rise in false positives on GT-empty cases supports that distinction. The paired evidence evaluates the combined configuration and does not identify which change caused any given effect.

Compared with the paired 98-pair slice, the full 114-pair adapted cohort adds 16 pairs and 171 target components. This explains why the all-case summary and paired summary use different denominators. No missing case is coded as an empty prediction. In this experiment, full cohort means the frozen validation partition.

[Terminal run](https://www.kaggle.com/code/mathewzhou/novo-lesionlocator-bmets-46399876854) · [Full R2 checksum audit](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46521860641) · [Completion-path verification](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46522563089)

The completion-path check independently recovered 45/159/114, found zero remaining patients and made no GPU submission. The final remote inventory contains eight branches, with automatic temporary head deletion enabled and repository ID 1345396724 preserved.

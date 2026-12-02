# E3 resources and private diagnostic figures

The unique [Kaggle execution](https://www.kaggle.com/code/mathewzhou/novo-lesionlocator-decision-46821719334) reported COMPLETE. The last formal archive commit appeared 17,631.20 seconds into the provider log (4 h 53 min 51 s). Provider billing duration and its terminal timestamp were unavailable in the retrieved records. The last verified archive covers two pairs and took 8,805.62 seconds (2 h 26 min 46 s) from worker entry through result preparation, before the archive commit. The logs and telemetry do not isolate which operation dominated this case.

| Worker | Patients / pairs / U2 forwards | Measured patient-processing hours | Patients/h | U2 forwards/h | Download / preprocessing seconds | U2 patch+inference / native export+compression seconds |
|---|---:|---:|---:|---:|---:|---:|
| cuda:0 | 19 / 45 / 530 | 4.37 | 4.35 | 121.42 | 77.74 / 457.06 | 376.01 / 4674.92 |
| cuda:1 | 26 / 69 / 448 | 3.82 | 6.80 | 117.21 | 102.63 / 647.95 | 325.60 / 3561.07 |

Patient-processing time sums to 8.19 worker-hours. It excludes publishing each patient archive and includes other per-patient work such as U1, diagnostics and evaluation. The named timing fields measure combined activities. Kernel-only CUDA time is unavailable for E3. Ten-second utilization sampling yielded median and P95 of 0% for both workers across 2,955 samples. Those point samples can miss short GPU bursts. Both devices logged real forwards. Peak allocated CUDA was 4.57 GiB, reserved 6.25 GiB, and sampled worker RSS 4.59 GiB.

The adapted complete TrackNet benchmark required 11 h 28 min of provider wall time and 18.81 worker-hours with peak allocated/reserved CUDA of 4.68/8.26 GiB. E3 completed its last archive at about 4 h 54 min and used 8.19 measured worker-hours. The workloads differ: TrackNet included Registration, autoregression and different diagnostics. The timing comparison summarizes those two campaigns. [Adapted benchmark](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/e75b9e67829c0ff8e381f18de350ca041bc75d00/experiments/lesionlocator_adaptation/FINAL_ADAPTED_RESULTS.md)

## Figure and archive index

The [CPU export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876795020) verified the full 32 Strict + 16 Extended-only diagnostic inventory and persisted two private figures. Both show prompt quality versus output Dice, quality versus controlled gain, position error versus gain, and volume-specific gain.

| Private figure | SHA-256 |
|---|---|
| prompt-refinement-strict.png | a91932e851f05e324a96a2845fe365cfc29719577c11acac40dab9a08ade9952 |
| prompt-refinement-extended_only.png | 3f07c768bae56fbb88ff0894ec37e585d497f9e44fd3f3709d43b4eac33e182b |

The per-condition U6 values appear in [E3](E3_CONDITIONAL_UNET.md). The [terminal collector](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876077609) independently checksum-verified all 45 expected formal patient archives.

## U6 paired diagnostics

In private R2, `prompt-dependence.png` contains both the 0/2/5/10 mm shift response and the paired Prompt-null, MRI-null and Same-scan comparisons to Control, stratified by Strict and Extended-only. SHA-256 `f82ce42a75d1cfaa3f441d74b1572e71fc35624d58ca29a8503fc043d38566c6`, 154,743 bytes. The CPU exporter independently verified the figure bytes.

[Supplemental diagnostic export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46881666601)

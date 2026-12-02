# E2 propagation selection

The [geometry recovery and aggregation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46811264453) verified the complete 45-patient, 114-pair validation cohort. It reused the accepted L0 metrics, three geometry pilot receipts, and the already archived adapted Warp masks. The observed follow-up Z windows came from the archived CUDA run for 105 pairs. The official CPU FP16 path reconstructed the windows for the remaining 9 pairs.

| Geometry condition | Mean pair Dice | GT-positive pair Dice | Patient-macro Dice | Matched / GT | FP/pair | HD95 mm (n) |
|---|---:|---:|---:|---:|---:|---:|
| L0-Native | 0.3317 | 0.3186 | 0.3199 | 382/597 | 5.667 | 30.03 (99) |
| L0-Work | 0.3248 | 0.3110 | 0.3118 | 368/597 | 6.026 | 30.08 (99) |
| L0-RegGrid | 0.3157 | 0.3008 | 0.3019 | 369/597 | 6.070 | 30.30 (99) |

| Strict proxy contrast | Patient-macro ΔDice | Paired patient bootstrap 95% interval |
|---|---:|---:|
| Working-grid path minus native L0 | −0.0204 | [−0.0325, −0.0093] |
| Registration-grid path minus working-grid path | −0.0068 | [−0.0303, +0.0288] |
| Archived learned Warp minus registration-grid physical identity | **−0.1752** | [−0.2293, −0.1210] |

Each contrast includes all 335 Strict proxies from 41 patients. In this cohort the archived learned field accounts for the largest observed paired Dice drop after controlling for the frozen physical geometry path. The bootstrap intervals describe validation-cohort variation.

## Train-only candidate evidence

The frozen 12-pair S2 calibration has Strict references on 10 patients. Shared rigid Oracle gain over L0 is +0.0651 [0.0209, 0.1355]. The best per-lesion translation/rigid gain over shared rigid is +0.0557 [0.0142, 0.1058]. Across seven multi-lesion pairs, median shared displacement is 0.5415 mm and median residual RMS displacement is 1.0082 mm. These measurements support testing the prespecified local rigid candidate. The [candidate and P* run](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46812057300) uses the frozen Train bounds and evaluates the selected candidate with no current GT in the registration objective. Its complete Validation acceptance receipt determines P*.

[Geometry summary source](propagation_summary.py) · [Protected recovery workflow](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/70) · [Candidate selection source](propagation_candidate.py)

## Frozen propagation decision

**P* = L0 direct physical propagation.** The local rigid candidate was validated across all 45 patients and 114 pairs using the original frozen Train receipt. Its Strict reference-proxy macro Dice gain was **+0.0153** on 335 proxies from 41 patients, with a 95% paired interval of **[+0.0008, +0.0291]**. The measured gain did not meet the prespecified +0.03 replacement criterion.

| Validation metric | L0 | Image-only local rigid |
|---|---:|---:|
| Positive-pair Dice | 0.3186 | 0.3304 |
| Patient-macro union Dice | 0.3199 | 0.3280 |
| Matched / GT | 382/597 | 386/597 |
| Pooled sensitivity | 63.99% | 64.66% |
| FP/pair | 5.667 | 5.579 |
| GT-empty / GT-positive unmatched components | 18 / 628 | 18 / 618 |
| HD95 mm (n) | 30.03 (99) | 29.91 (99) |

Neither condition had additional small-proxy disappearance in the paired comparison. The localized candidate gives a modest improvement, with a substantially smaller effect than the target-assisted positional and shape oracles. The conditional nonrigid arm had no supporting evidence for residual local anatomical deformation in this evaluation.

A missing scratch-path import caused the first evaluation startup to exit before patient computation. [The runtime correction](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/74) reused the successful Train candidate receipt without changing its parameters or extending Kaggle allowance. [Full Validation and independent freeze](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46818657000/job/143255780726) · [Frozen propagation configuration](PROPAGATION_FREEZE.json) · [E3 release through the existing bridge](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46821719334)

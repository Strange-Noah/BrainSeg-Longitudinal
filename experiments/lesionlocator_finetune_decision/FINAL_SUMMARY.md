# LesionLocator pre-fine-tuning decision study

The terminal readback verified the complete frozen Validation set and diagnostic subset. P* is **L0**. Stop the LesionLocator fine-tuning route for this PBL stage. Reconsider only if stronger evidence identifies a feasible domain adaptation strategy.

1. In the original zero-shot transfer, the complete TrackNet matched 6/426 target lesions in the common cohort.
2. N1–S3 froze deterministic normalization, spacing, and the Z-window geometry. Production padding and native export followed the accepted contract.
3. Adapted TrackNet matched 82/426 on the same cohort, with 5.694 FP/pair versus 0.398 originally.
4. E1 measured Strict Oracle gains of +0.0749 for shared rigid and +0.1009 for per-lesion translation. GT-assisted scaling added +0.2354 beyond per-lesion rigid.
5. E2 measured −0.1752 Dice for the learned Warp relative to physical identity on the matched registration grid. Image-only local rigid gained +0.0153, below +0.03, so L0 remained frozen.
6. E3 bypass increased recall over adapted TrackNet. U2 still lost 0.2074 Strict patient-macro Dice versus the matched geometry control and detected 138/597 targets versus L0's 382/597. Even exact-target prompts lost substantial Dice against passthrough.
7. E4 recommends closing this fine-tuning route at the current stage. The reference inventory supports future conditional segmentation research, while module-level training scope and a viable resource envelope remain unverified.

[Original results](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/96552e980df215a0cac93d1a814acdcce7f315a8/experiments/lesionlocator_benchmark/FINAL_RESULTS.md) · [Adapted TrackNet](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/e75b9e67829c0ff8e381f18de350ca041bc75d00/experiments/lesionlocator_adaptation/FINAL_ADAPTED_RESULTS.md)

- [E0 reference audit](E0_REFERENCE_AUDIT.md)
- [E1 Registration potential](E1_REGISTRATION_POTENTIAL.md)
- [E2 propagation selection](E2_PROPAGATION_SELECTION.md) and [P* freeze](PROPAGATION_FREEZE.json)
- [E3 Conditional U-Net results](E3_CONDITIONAL_UNET.md)
- [E4 fine-tuning decision](E4_FINETUNE_DECISION.md) and [static feasibility](E4_STATIC_AUDIT.md)
- [Technical acceptance](ACCEPTANCE.md) and [handoff](HANDOFF.md)
- [Terminal recovery](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876077609) and [private diagnostic export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876795020)

No model training or sealed Test evaluation was part of the study.

## Artifact identity

- Manifest SHA-256 `040ec6c523d5beae43a30b64fede2bee226e1a08e8c14b2cca8043b01b9c39f4`.
- Split SHA-256 `57f5af55141e16ecb0b85fdda63cc355175d9b35271126784eb22766698b36f0`.
- Official checkpoint SHA-256 `f00f2e71392a88f922fcdfa852b71c9fdbdf9c14c33472a21c104398f2266596`.
- Adapted plans SHA-256 `70be3284157a1122dd8c49b33ad1f852a970a2b6888f400b16b34b487d75fa93`.
- Exact GPU source `0d15c4738bba0c316f21244a11c099e40ec5d3f2`.
- Scientific configuration SHA-256 `f9a10fea0cdf425a8b10a3d2e593586afaae61c21d3c3e8135f5aadee1d01052`.
- E3 terminal receipt SHA-256 `38f143868425390f2d71432128258a0fdbe537b764f249fa37eeb12c408229b2`.
- E3 aggregate SHA-256 `57b9c197cd8e7300a36f465a6d4f6d018d81e8b6468b3cd179f2b09fc6527c06`.
- Diagnostic subset SHA-256 `f5620f140d9bb28d4bd4a93d92c2d5f012dd4eb99805f97b02e3541e735166a7`.
- Final patient archive SHA-256 `9f762266e7ed71ad39432df7394f8efc9c133a1c861ab4888963ad4970da3cac`.

[Frozen propagation](PROPAGATION_FREEZE.json) · [Configuration](CONFIG.json)

## Owner decision and independent acceptance

The exact full-cohort paired union bypass effect is **+0.0432** [95% interval +0.0115, +0.0779] across 45 patients. The bypass comparison does not change the L0 choice or the decision to stop this phase's fine-tuning route. [Supplemental evidence](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46881666601)

The [independent supplemental CPU export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46881666601) audited the exact E3 `formal/` prefix. It found the expected 45 patient archives and 45 companion receipts, with 45 unique archive SHA-256 values, zero missing or unexpected keys, zero orphaned formal objects and zero remaining formal patients. The broader campaign namespace also contains smoke, input, diagnostic, submission, budget, and report records. The formal-prefix anomaly check did not enumerate or certify that entire namespace. The separate terminal and diagnostic checks verified their named receipts.

## Governance closure

[Protected governance merge](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/590671bf96dd35032ad5488b6e63dbc3e6e8bf93) changes only `lesionlocator-decision-gpu.auto_recover` to `false`. The exact GPU source registration and `formal_enabled=false` are preserved. The two merged review branches were automatically removed, and their commits are reachable from `main`. The CPU export source remains reachable from the longitudinal workstream. E3 reached Kaggle COMPLETE, the verification and export jobs ended, and the formal compute queue is empty.

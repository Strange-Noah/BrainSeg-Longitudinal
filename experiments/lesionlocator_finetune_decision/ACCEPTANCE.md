# Technical acceptance record

| Acceptance item | Evidence |
|---|---|
| E0 cohort, reference freeze and historical Strict consistency | [Independent R2 verification](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763629396) |
| E1 receipt reuse, missing-only recovery and complete oracle denominator | [Private receipt audit](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46811264453/job/143221794438) · [E1 aggregation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46811264453/job/143223878544) |
| Geometry identity, translation and oblique physical coordinates | [Geometry and oracle tests](test_oracle.py) |
| Independent strict frozen Conditional U-Net loading | [CPU verification](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764919458) |
| Independent strict Registration loading | [CPU verification](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46814056287) |
| Protected inference-only exact-source route | [Registry review](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/72) · [Inference source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/8675d4587e5bebdf6b07c46e5f3836233b1d77d3) |
| Provider free allowance and upstream dependency | [Scoped bridge activation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46813699362) |

The E2 selector uses the checksummed E0/E1 receipts and all 114 signed-off geometric pairs. E3 technical equivalence is verified in the same GPU execution that runs formal inference. That smoke compares the concatenated MRI and prompt, padding, local and embedded logits, and the native binary mask. The collector independently verifies patient archive SHA-256 and the formal 45/159/114 and common 38/98 denominators. Final GPU evidence attaches after those execution receipts exist.

[Reference audit](E0_REFERENCE_AUDIT.md) · [Registration potential](E1_REGISTRATION_POTENTIAL.md) · [Static compatibility](E4_STATIC_AUDIT.md) · [Execution handoff](HANDOFF.md)

## Initial GPU acceptance

The initial supervision covered 11 minutes 11 seconds from the first formal CUDA forward. Both T4 workers ran formal inference. The same-session smoke matched the official concatenated input exactly, had zero maximum embedded-logit difference, and produced identical native binary masks. The [independent smoke recovery](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46822987488) verified its SHA-256.

One patient and three follow-up pairs reached durable R2 storage during the initial window. The [independent formal readback](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46824284858) verified that archive. The sampled logs contained no numerical or OOM errors. Live log access had intermittent connection errors. The [scheduled private recovery](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/workflows/kaggle-benchmark.yml) handles subsequent archives and terminal coverage.

## Terminal recovery

The sole GPU execution reached Kaggle COMPLETE. Independent SHA-256 collection verified 45 patients, 159 examinations and 114 pairs, with the complete U0–U2 and 32 Strict + 16 Extended-only diagnostic inventory. The existing registered CPU export finished successfully. Remaining formal GPU queue: zero. No additional notebooks were submitted.

- [Terminal collector](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876077609)
- [CPU export and diagnostic coverage](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876795020)
- [Resource and figure index](RESOURCE_AND_FIGURE_INDEX.md)
- [Final scientific summary](FINAL_SUMMARY.md)

The terminal receipt prevents future submissions under this campaign. Formal execution remains disabled. See the protected closeout record for the workstream registration status. 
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

## Supplemental runtime verification

[PR #76](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/76) was integrated at the owner-approved revision. The [supplemental CPU run](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46879130345) stopped before accessing archives because an indirect import required the Kaggle client. [PR #77](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/77) replaces that dependency with the existing R2 SHA-256 verifier and passed required CI. Protected registration of the corrected source is pending. The completed provider session, verified formal cohort, and the accepted P*=L0 decision stand. The paired bypass interval, paired U6 figure and formal-prefix anomaly audit await the corrected CPU run.

## Supplemental closeout acceptance

The [independent supplemental CPU export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46881666601) audited the exact E3 `formal/` prefix. It found the expected 45 patient archives and 45 companion receipts, with 45 unique archive SHA-256 values, zero missing or unexpected keys, zero orphaned formal objects and zero remaining formal patients. The broader campaign namespace also contains smoke, input, diagnostic, submission, budget, and report records. The formal-prefix anomaly check did not enumerate or certify that entire namespace. The separate terminal and diagnostic checks verified their named receipts.

In private R2, `prompt-dependence.png` contains both the 0/2/5/10 mm shift response and the paired Prompt-null, MRI-null and Same-scan comparisons to Control, stratified by Strict and Extended-only. SHA-256 `f82ce42a75d1cfaa3f441d74b1572e71fc35624d58ca29a8503fc043d38566c6`, 154,743 bytes. The CPU exporter independently verified the figure bytes.

## Governance closure

[Protected governance merge](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/590671bf96dd35032ad5488b6e63dbc3e6e8bf93) changes only `lesionlocator-decision-gpu.auto_recover` to `false`. The exact GPU source registration and `formal_enabled=false` are preserved. The two merged review branches were automatically removed, and their commits are reachable from `main`. The CPU export source remains reachable from the longitudinal workstream. E3 reached Kaggle COMPLETE, the verification and export jobs ended, and the formal compute queue is empty.

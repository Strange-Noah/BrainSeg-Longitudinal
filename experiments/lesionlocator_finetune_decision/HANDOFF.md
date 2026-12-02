# Execution handoff

The study runs on `model/longitudinal-tracking`. [Study configuration](CONFIG.json) pins the dataset, split, official checkpoint and adapted geometry.

- E0 Train pilot readback verified 3 patients, 8 exams, 5 pairs and 5 Strict identities. Validation pilot verified 3 patients, 9 exams, 6 pairs and 19 Strict identities. [Train](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46762523982) · [Validation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46762523449)
- Full inventories use disjoint ranges and write-once per-patient receipts. Train batches [1](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763058107), [2](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763058189), [3](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763065058), [4](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763066642), [5](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763073282). [Validation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763075210).
- [E0 aggregate and Train-only Extended freeze](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763629396) waits for the complete inventory, then checks every archived patient hash and the historical 234 common Strict identities.
- [E1 real Strict oracle pilot](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763629262) exercises archived native geometry. [Static E4 evidence](E4_STATIC_AUDIT.md) records the independently read back official checkpoint schema and upstream training review.

The protected main routes credential-bearing CPU jobs to immutable study commits. E2 propagation selection uses Train calibration and complete Validation confirmation. E3 formal inference requires the persisted propagation freeze, frozen diagnosis IDs and the same-session equivalence smoke. As each result becomes available, validate its provenance and actual coverage before dispatching dependent work.

## Unattended CPU continuation

The E1 pilot matched the inventory's six pairs and 19 Strict proxies and archived three per-patient outputs with hash readback. The full E1 queue reuses those three outputs. [Execution source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/34c667c610028e1ea24df3b908912500b5216897) · [Protected registration](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/69).

- Strict Validation batches: [1](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764890436), [2](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764891205), [3](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764897461)
- Extended-only Validation batches: [1](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764898620), [2](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764904969), [3](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764905542)
- Train S2 oracle calibration: [Strict](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764911764) · [Extended-only](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764912421).
- [E1 independent aggregation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764918898) waits for E0's complete freeze and all expected E1 patient receipts.
- [E2 geometry pilot](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764437822) reuses existing adapted Warp masks and actual Z-windows where archived. This pilot covers Strict references and uses native-grid L0 metrics from the accepted baseline.
- [E4 exact U-Net loading](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46764919458) runs on CPU in a credential-free child and records unique parameters. This probe uses inference configuration only.

E2 needs complete candidate evidence before a propagation freeze. E3's formal GPU queue depends on that freeze and on equivalence within its technical smoke. The prior TrackNet results remain the historical comparator.

## Receipt-based continuation

[CPU continuation run](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46811264453) begins with an independent R2 audit. It verified 45 complete Strict Validation patient receipts and three E2 geometry pilot receipts. Extended Validation and both Train calibrations completed through the missing-only queues. The [E1 aggregate](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46811264453/job/143223878544) independently validated 335 Strict and 18 Extended-only Validation identities and both 12-pair Train calibration views.

- [E0 reference audit](E0_REFERENCE_AUDIT.md) documents the aggregate cohort and proxy denominators.
- [E1 registration potential](E1_REGISTRATION_POTENTIAL.md) documents the observed Oracle scores and patient-bootstrap intervals.
- [E2 candidate selection and P* freeze](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46812057300) checks the complete upstream receipt before evaluating any selected image-only candidate.
- [E3 exact source registration](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/72) uses a distinct private notebook and a free-only allowance from the current Kaggle period. [Bridge activation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46813699362) recorded the allowance and the P* dependency. The existing scheduled bridge dispatches only on a complete, checksummed P* freeze. The technical smoke and formal U0–U6 run in the same eligible session.
- [E4 static audit](E4_STATIC_AUDIT.md) contains the independently verified U-Net build, licensing and parameter-memory estimate. [Registration static probe](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46814056287) separately verifies official Registration construction and storage.

A scheduled collector checks SHA-256 on each newly committed patient archive, verifies all denominators and writes the final aggregate evidence after the provider reaches terminal status. Patient-specific results remain in private R2. Public GitHub reports present aggregate research evidence only.

## Frozen E3 execution

Full E2 Validation selected **L0**. Local rigid yielded +0.0153 Strict reference-proxy macro Dice, below the frozen +0.03 criterion. [E2 report](E2_PROPAGATION_SELECTION.md) · [Frozen P*](PROPAGATION_FREEZE.json) · [Runtime-only startup correction](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/74).

The [private input publication](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46821719334) independently recovered package SHA-256 `f4faec570e13d9e8d3b382dcd788317d9266703ba377515b81418b9cd9c07b98` and submitted [the isolated Kaggle notebook](https://www.kaggle.com/code/mathewzhou/novo-lesionlocator-decision-46821719334). The lease expires 2026-12-03 14:01:19 Asia/Shanghai. The session cap is 33,058 seconds under the already registered free allowance. [Exact inference source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/0d15c4738bba0c316f21244a11c099e40ec5d3f2).

Kaggle reported RUNNING on the first authenticated snapshot. CUDA forward, equivalence, formal coverage and independent archive recovery are tracked as distinct evidence. The [private recovery bridge](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/workflows/kaggle-benchmark.yml) preserves an active execution, collects verified patient archives, and generates the aggregate reports after terminal coverage.

## Initial GPU acceptance

The initial supervision covered 11 minutes 11 seconds from the first formal CUDA forward. Both T4 workers ran formal inference. The same-session smoke matched the official concatenated input exactly, had zero maximum embedded-logit difference, and produced identical native binary masks. The [independent smoke recovery](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46822987488) verified its SHA-256.

One patient and three follow-up pairs reached durable R2 storage during the initial window. The [independent formal readback](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46824284858) verified that archive. The sampled logs contained no numerical or OOM errors. Live log access had intermittent connection errors. The [scheduled private recovery](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/workflows/kaggle-benchmark.yml) handles subsequent archives and terminal coverage.

## Formal coverage and terminal export

The [independent R2 collection](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46861539855) recovered **44 of 45 patient archives** at 2026-12-02 18:30:06 Asia/Shanghai. Kaggle's logged upload and readback events cover **112 of 114 adjacent pairs**. The remaining two-pair case had a confirmed formal CUDA forward at 16:25:48 Asia/Shanghai. At the subsequent authenticated check Kaggle still reported RUNNING. The bounded log read found no computational error and ended with an intermittent connection error.

The active notebook remains the sole E3 execution. Full-cohort evaluation and E4 decision require the remaining archive, full coverage and the terminal provider receipt. The [registered CPU export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/75) operates on those completed receipts and archives the private diagnostic figures and aggregate resource findings.

## Terminal recovery

The sole GPU execution reached Kaggle COMPLETE. Independent SHA-256 collection verified 45 patients, 159 examinations and 114 pairs, with the complete U0–U2 and 32 Strict + 16 Extended-only diagnostic inventory. The existing registered CPU export finished successfully. Remaining formal GPU queue: zero. No additional notebooks were submitted.

- [Terminal collector](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876077609)
- [CPU export and diagnostic coverage](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876795020)
- [Resource and figure index](RESOURCE_AND_FIGURE_INDEX.md)
- [Final scientific summary](FINAL_SUMMARY.md)

The terminal receipt prevents future submissions under this campaign. Formal execution remains disabled. See the protected closeout record for the workstream registration status. 
## Supplemental runtime verification

[PR #76](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/76) was integrated at the owner-approved revision. The [supplemental CPU run](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46879130345) stopped before accessing archives because an indirect import required the Kaggle client. [PR #77](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/77) replaces that dependency with the existing R2 SHA-256 verifier and passed required CI. Protected registration of the corrected source is pending. The completed provider session, verified formal cohort, and the accepted P*=L0 decision stand. The paired bypass interval, paired U6 figure and formal-prefix anomaly audit await the corrected CPU run.

## Verified supplemental closeout

The [independent supplemental CPU export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46881666601) audited the exact E3 `formal/` prefix. It found the expected 45 patient archives and 45 companion receipts, with 45 unique archive SHA-256 values, zero missing or unexpected keys, zero orphaned formal objects and zero remaining formal patients. The broader campaign namespace also contains smoke, input, diagnostic, submission, budget, and report records. The formal-prefix anomaly check did not enumerate or certify that entire namespace. The separate terminal and diagnostic checks verified their named receipts.

The owner accepted the scientific conclusion. No additional experiment, notebook or model update remains scheduled for this workstream.

## Governance closure

[Protected governance merge](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/590671bf96dd35032ad5488b6e63dbc3e6e8bf93) changes only `lesionlocator-decision-gpu.auto_recover` to `false`. The exact GPU source registration and `formal_enabled=false` are preserved. The two merged review branches were automatically removed, and their commits are reachable from `main`. The CPU export source remains reachable from the longitudinal workstream. E3 reached Kaggle COMPLETE, the verification and export jobs ended, and the formal compute queue is empty.

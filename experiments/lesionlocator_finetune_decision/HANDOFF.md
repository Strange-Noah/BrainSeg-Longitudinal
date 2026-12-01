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

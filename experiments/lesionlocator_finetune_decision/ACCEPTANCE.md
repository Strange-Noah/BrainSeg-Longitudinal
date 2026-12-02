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

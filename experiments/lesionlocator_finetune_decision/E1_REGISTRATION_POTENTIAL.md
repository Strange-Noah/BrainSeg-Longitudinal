# E1 registration potential

The [independent R2 aggregation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46811264453/job/143223878544) verified the patient receipts and reference identities. Validation covers 45 patients and 114 pairs. Train calibration covers the original 12 S2 adjacent pairs. Each condition scores the same target identity within a reference group. Strict and Extended-only remain separate.

| Reference group | Patients with references | Instances | Available pairs |
|---|---:|---:|---:|
| Validation Strict | 41 | 335 | 114 |
| Validation Extended-only | 10 | 18 | 114 |
| Train Strict | 10 | 121 | 12 |
| Train Extended-only | 3 | 7 | 12 |

Patient-macro Dice

| Measurement | Validation Strict | Validation Extended-only | Train Strict | Train Extended-only |
|---|---:|---:|---:|---:|
| Direct physical propagation | 0.3814 | 0.2310 | 0.4608 | 0.4089 |
| Shared integer translation | 0.4422 | 0.4976 | 0.5148 | 0.4453 |
| Shared refined translation | 0.4422 | 0.4976 | 0.5148 | 0.4453 |
| Shared numerical rigid | 0.4563 | 0.5229 | 0.5260 | 0.4555 |
| Individual centroid translation | 0.4401 | 0.4539 | 0.5258 | 0.3701 |
| Individual integer translation | 0.4823 | 0.5006 | 0.5565 | 0.4498 |
| Individual refined translation | 0.4823 | 0.5006 | 0.5565 | 0.4498 |
| Individual numerical rigid | 0.5067 | 0.5244 | 0.5817 | 0.4563 |
| Volume-preserving bound | 0.5773 | 0.6155 | 0.6386 | 0.5770 |
| Fixed-volume-ratio similarity | 0.7420 | 0.7283 | 0.8100 | 0.6569 |

## Paired changes

Patient-macro differences and 95% intervals from 20,000 paired patient bootstrap resamples. The seed is 20261202.

| Difference | Validation Strict | Validation Extended-only | Train Strict | Train Extended-only |
|---|---:|---:|---:|---:|
| Shared rigid − L0 | +0.0749 [+0.0547, +0.0984] | +0.2919 [+0.1349, +0.4566] | +0.0651 [+0.0209, +0.1355] | +0.0466 [+0.0000, +0.1065] |
| Individual translation − L0 | +0.1009 [+0.0795, +0.1246] | +0.2695 [+0.1235, +0.4275] | +0.0957 [+0.0421, +0.1614] | +0.0409 [+0.0135, +0.0849] |
| Individual rigid − individual translation | +0.0243 [+0.0170, +0.0328] | +0.0238 [+0.0098, +0.0408] | +0.0252 [+0.0135, +0.0380] | +0.0064 [+0.0016, +0.0146] |
| Similarity − individual rigid | +0.2354 [+0.1826, +0.2914] | +0.2039 [+0.1269, +0.2850] | +0.2284 [+0.1115, +0.3556] | +0.2006 [+0.0310, +0.4703] |
| Volume bound − individual rigid | +0.0707 [+0.0461, +0.0974] | +0.0911 [+0.0285, +0.1757] | +0.0569 [+0.0086, +0.1118] | +0.1207 [+0.0318, +0.2782] |

In Validation Strict, shared rigid added 0.0749 over L0. Individual translation added 0.1009 over L0, with a further 0.0243 for individual rigid refinement. Fixed true-volume scaling added 0.2354 beyond individual rigid. The measured gains support a role for both position and scale in this identity-proxy dataset. Rotation contributed less than translation or scale in the mean. The 18 Extended-only Validation proxies carry a smaller and less certain denominator.

The integer translation objectives use linear zero-padded correlation. Rigid and subvoxel results summarize bounded numerical searches. The analytical volume bound applies to volume-preserving transforms in continuous physical space. Discrete resampling may alter the rendered volume. The similarity diagnostic explicitly uses the target volume and serves as a GT-assisted oracle.

[Oracle implementation](oracle.py) · [Exact recovery source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/fd09092babbe0b3e6b83f9e7c7201df317042a7f) · [Reference audit](E0_REFERENCE_AUDIT.md)

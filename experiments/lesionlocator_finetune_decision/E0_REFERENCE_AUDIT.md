# E0 longitudinal reference audit

The [independent E0 aggregation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46763629396) verified all patient inventory SHA-256 digests and the Train-only Extended freeze. The historical comparison reproduced all 234 Strict identity proxies in the common 38-patient, 98-pair cohort. Their historical L0 reference-proxy mean Dice was 0.393512.

| Coverage | Train | Validation |
|---|---:|---:|
| Patients / examinations / adjacent pairs | 210 / 746 / 536 | 45 / 159 / 114 |
| Historical / current instances across adjacent pairs | 7,392 / 6,491 | 1,028 / 597 |
| GT-empty follow-ups | 48 | 11 |
| Strict identities | 3,671 | 335 |
| Patients / pairs with Strict references | 193 / 443 | 41 / 89 |
| Extended-only at the primary p95 setting | 246 | 18 |
| Patients with Extended-only references | 56 | 10 |
| Historical / current instances without a resolved reference | 3,475 / 2,574 | 675 / 244 |
| Historical / current instances with ambiguous native overlap | 209 / 113 | 27 / 20 |

The p90 sensitivity setting yielded no Extended-only references in either split. The p99 setting yielded 332 Train and 34 Validation Extended-only references. The p95 reference set controls downstream evaluation.

| Target volume | Train Strict | Train Extended-only | Validation Strict | Validation Extended-only |
|---|---:|---:|---:|---:|
| <100 mm³ | 2,669 | 162 | 231 | 11 |
| 100–<1,000 mm³ | 794 | 57 | 80 | 5 |
| ≥1,000 mm³ | 208 | 27 | 24 | 2 |
| ≤10 mm³ | 1,106 | 72 | 65 | 5 |
| <27 mm³ | 1,892 | 121 | 132 | 8 |
| Volume at least doubled | 551 | 31 | 44 | 4 |
| Volume at least halved | 1,254 | 120 | 121 | 5 |

The ≤10 and <27 mm³ rows overlap the <100 mm³ group. Strict requires reciprocal unique native overlap and therefore favors spatially stable examples. Extended holds the Strict assignments fixed and uses GT-derived position, volume ratio and physical L0 overlap. Both sets are identity proxies. An unresolved identity supplies neither a verified disappearance label nor a negative training example.

[Native inventory source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/4978e72b91712b19716fcaf91232c097807934b3/experiments/lesionlocator_finetune_decision/reference.py) · [Reference freeze and aggregation source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/93da387d9d3e8a31f619399368a9259ebace1cdf/experiments/lesionlocator_finetune_decision/reference_summary.py) · [Study configuration](CONFIG.json)

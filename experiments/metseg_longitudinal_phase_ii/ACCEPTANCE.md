# Phase II acceptance and handoff

Phase II scientific and technical acceptance covers all four candidate methods on three common Pilot pairs. The frozen unified A+B uses R0/L0 as default propagation. The workstream contains the CPU implementation, protocol, results and reproducible model identities. [Frozen CPU source and report](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/e9782b499f5836f2891d4f33ae377996ae67226d/experiments/metseg_longitudinal_phase_ii/REPORT.md)

The private archive contains the 28-lesion Phase 0–I trace, three Axial FP ledgers, five native Anatomy maps, three paired evaluation ledgers, six native SynthMorph fields and full interior Jacobian records. Each listed object passed a separate content readback. MRI arrays, lesion rows and native fields are access-controlled.

| Receipt | Independently verified objects | SHA-256 |
| --- | ---: | --- |
| `pilot-archive.json` | 9 | `4fe38c0ae8162ce836cb6508d9573f6588afdd9eb78f08b22cd3f361d3a84b43` |
| `pairs-archive.json` | 7 | `fc1077f17c2a8753db195bd027647cee1d6cc6dbdec3707fe1b1e2e896f4edae` |
| `1-archive.json` | 3 | `75fc1e82b3d254c931cc8071ad93cf40faaae11b44fb07d2360dd74ba0334648` |
| `3-archive.json` | 3 | `8e53459d5859ad8d142a19fbf672638b24052784310f3aadf85fa8a3a7b9ca91` |
| `4-archive.json` | 3 | `14abd40bbe756e291bd0360434b420c082f17ed9751f2a642407a6d0cb623bbc` |
| `reports-archive.json` | 5 | `590f57d2fc55286a1fb8d353b0595ff1a508d9b6f792a88cd6bd9761981d9040` |

The private acceptance index SHA-256 is `4973b0acf6b4664d523b9aede3c172b9b5723000498682df35716dab833a29bd`. Private root `s3://novo-nordisk-pbl/novo-nordisk/experiments/metseg-longitudinal/phase-ii/20261207-pilot/`.

Synthetic oblique identity, known rigid shift, held-out rigid landmark, physical RAS pull and dense Jacobian checks passed. All 18 Axial arm/visit/history FP counts reproduced the Phase 0–I receipts. The paired results satisfy the one-to-one count identities. The archival manifest hashes every named private deliverable.

The CPU computation is complete. Phase II uses the frozen Pilot population. A future cross-validation requires a separately screened alternative, an independent patient-level cohort and a new compute authorization. [Crossed design](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/e9782b499f5836f2891d4f33ae377996ae67226d/experiments/metseg_longitudinal_phase_ii/PROTOCOL.md)

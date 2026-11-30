# BrainSeg-Longitudinal consolidation and adapted benchmark

GitHub repository ID **1345396724** is unchanged across the rename to `Strange-Noah/BrainSeg-Longitudinal`. The public repository retains its two original environment IDs, main-only verification deployment policy, summer freeze ruleset and historical Actions and PR records. Temporary PR head branch cleanup is enabled.

## Branch preservation

The original 26 branches consisted of eight canonical/team branches, one U-Net revision branch, 16 integrated LesionLocator review branches and the superseded LesionLocator baseline review branch. Before removing them, ancestry and PR state were verified against their live refs and the working Actions inventory. The baseline draft closed without a merge. Main contains the 16 integrated review heads. The longitudinal workstream preserves the baseline draft head `f64e5104a6d153919dcc45f6bc9d3ff1d1f0fc8e`.

The U-Net branch was fast-forwarded from `c9369e86ab4c8aaa9189d6cb4737d5ffddf4822d` to `48d9ed986277e85debddd45e789afdb864964d4f`, followed by a governance-only commit. Its registered execution SHA is still `c9369e86ab4c8aaa9189d6cb4737d5ffddf4822d`. The existing V2 s3 and s4 jobs show terminal status. No U-Net workload was requested by this campaign.

| Retained branch | Confirmed reference after integration |
|---|---|
| main | `f807076c5a8717f592a98e63f17319e3b70ee71f` |
| model/longitudinal-tracking | `b80e4babeaae14dfcdab5f3a5370d8d6fe51ef29` plus this handoff |
| model/unet25d-kaggle | `8f8b852c58b6fdce2ab40ecaa2f6079df097a3c2` |
| nnU | `3c4ddec4cde634398935b654a927af686fcb112d` |
| nnU-net2 | `d7b9f4079ec09009483520c3825cb7d23d00856b` |
| nnU-source | `4d38e02e989b8b210c3d9925bafbb1324f313395` |
| summer-archive | `6d953c65badd06ff2f81109b068ef016bf723a93` |
| swinunetr-baseline | `5752e89ab1bf58c5e5a435e1ea459b0c2efadb7d` |

[Governance PR](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/65) · [Checks](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46399478530) · [AGENTS.md](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/f807076c5a8717f592a98e63f17319e3b70ee71f/AGENTS.md)

Main requires the `validate` check and a PR with zero approving reviews. Its update restriction applies to collaborators with write access. The owner is the only repository administrator. The canonical model workstreams block deletion and non-fast-forward updates. The existing summer rule remains in force.

## Adapted inference

The [frozen plans](FREEZE.json) identify the selected configuration. The exact [execution source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/b80e4babeaae14dfcdab5f3a5370d8d6fe51ef29) directs predictor construction through the verified adaptation, uses the renamed repository for checkout, and keeps original comparison artifacts in their own namespace. The baseline's historical raw-label-3 prompts, L2 continuation rule, stable IDs and evaluator are reused. The scheduler orders the previously completed 38 patients first, prioritizes higher expected case load within each tier, and assigns available work to resident workers. The follow-up image preprocessing cache contains only the no-GT preprocessor output for one pair.

The [initial dispatch](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46399876854) starts the private inference path. The protected bridge uses provider state and independently readable R2 receipts to recover missing patients. Recovery requires the same exact producing source, approved resource names, free quota window and campaign authorization. Completion verifies all 45 patients, 159 exams and 114 pairs, then runs the common-case comparison with the original validated archives. Patient-level records and GPU telemetry remain private. Aggregate results are in the Actions logs and the private verification record.

## Removed branch heads

| Previous ref | Immutable head |
|---|---|
| `review/lesionlocator-baseline` | `f64e5104a6d153919dcc45f6bc9d3ff1d1f0fc8e` |
| `review/pin-lesionlocator-bmets-bounded` | `30171041a75df86705b6e3a642ae598d7038a4a5` |
| `review/pin-lesionlocator-bmets-n1` | `c07cbba61d7b036e43ed3bc45323cef292e749bd` |
| `review/pin-lesionlocator-bmets-source` | `070efbfc7481f4e7d2c27e027fa89697c7f8969b` |
| `review/pin-lesionlocator-bmets-sweep` | `f14e035371a5faeefd38044e56f1617769516316` |
| `review/pin-lesionlocator-checkpoint` | `c5ecc3ad031ef34e4b4329744e9c49943b107459` |
| `review/pin-lesionlocator-collector` | `ba44a56baecde2406a2131d924281a600299d711` |
| `review/pin-lesionlocator-final-pair` | `0e051e6a054ae68db76847f4a7a065646370a445` |
| `review/pin-lesionlocator-inference` | `f3d79f9730da6269e9e08b14a4003e1a400bf2c8` |
| `review/pin-lesionlocator-report-stages` | `55c4eb758488b377080cb514963bcdb5a01957ce` |
| `review/pin-lesionlocator-runtime` | `7bd5ae5b997c4892729f7f584acfb34fc4fd1994` |
| `review/pin-lesionlocator-spatial-padding` | `e428a844f29c5c67490ff437013a9347417f5a26` |
| `review/pin-lesionlocator-stage-report-final` | `bcfab620b42eaadd0f63e66d999d91617938b4b1` |
| `review/pin-lesionlocator-terminal-report` | `4af15c5bbb4d3a17b2b0c472107a5c76637b6fe8` |
| `review/pin-longitudinal-cpu-recovery` | `33796fb1c4f6ff38c2353d0640fc268f7cfee12d` |
| `review/pin-longitudinal-geometry` | `e373b4b45cfe85b53ab367081e94ec21a6973e97` |
| `review/register-longitudinal-tracking` | `9e7251be9f4b149aac90accffcea6838babe9046` |
| `model/unet25d-v3` | `48d9ed986277e85debddd45e789afdb864964d4f` |

## Live handoff

The [Kaggle execution](https://www.kaggle.com/code/mathewzhou/novo-lesionlocator-bmets-46399876854) allocated two Tesla T4 devices. Both workers loaded official fold 0. The two real MRI smoke pairs independently passed R2 verification. The live worker reported the frozen plans SHA-256 `70be3284157a1122dd8c49b33ad1f852a970a2b6888f400b16b34b487d75fa93`, working spacing [1, 0.841796875, 0.841796875] mm, and a 60-work-voxel Z threshold. Kaggle private package version 1 matches digest `24d7739412c42dd3f711b3e74791802a8de0bd2d67823982d4f04f14abd76b47`.

The smoke archives contain 66 sampled GPU telemetry points. Independent readback measured 4.66 GiB peak PyTorch allocation, 8.19 GiB peak reservation and 4.65 GiB sampled RSS, with 158 s preprocessing, 10.93 s registration CUDA, 5.50 s U-Net CUDA, 35.74 s native export and 1.15 s image transfer across the two smoke cases.

The same session entered the formal queue. Its subsequent logs continued to emit actual lesion forwards across the initial observation window. At handoff the provider still reported RUNNING. The independent snapshot counted two smoke pairs and zero committed formal patients. Common-case scores and full-cohort findings remain pending. The inference session continues unattended under the approved current free quota, with a 43,200-second provider limit. The registered recovery path was tested against the live job and returned RUNNING without submitting a duplicate.

[Independent smoke readback](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46403983044) · [Running-job recovery validation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46402904631) · [Cloud bridge and eventual summary runs](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/workflows/kaggle-benchmark.yml)

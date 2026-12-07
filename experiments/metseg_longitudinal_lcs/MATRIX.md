# III-A / III-B / III-V and registration selection

| Block | Frozen comparison | Primary evidence |
| --- | --- | --- |
| III-A | Cached zero and fixed L0 histories. Proposed paired crossed input with historical MRI geometry and Mask geometry toggled independently in a 2×2. Reuse matching baseline and oracle caches. | L candidate recall and ROI coverage, C peak/AP and end-to-end FROC, S shared lesion contours, history FP and volume-change error. Record MRI/Mask inconsistency separately. |
| III-B | Cache-only zero, reviewed, predicted, strict position/shape controls and 1/2 mm support. Freeze candidate bank, score ties and component IDs. Measure tiny component strata at ≤10 and <27 mm³, including GT-negative visits. | C conditional recall versus FP rejection, FROC per visit, identity-linked history FP, L pool ceiling and search cost, S on common IDs. |
| III-V | Freeze MetSeg and Swin exports and map to a common native lattice. Reuse compatible model probability or prediction caches. Compare MetSeg, Swin and their candidate union on paired frozen visits. Review discordant true detections and tiny putative FP. | L unique supported targets and incremental coverage by model, C marginal FP and duplicate/merge cost, S on jointly localized targets. Distinct outputs are research controls within one deployment design. |

## Independent expansion

Propose 6 Train-only adjacent pairs for development and 12 pairs from 12 untouched Validation patients for independent assessment, subject to annotation availability. Use a fixed seed, grouped by patient. Stratify on size, reviewed temporal change and a residual-motion proxy defined without the candidate registration. Include empty targets. Freeze cohort IDs, evaluator and case exclusions before reading model scores. Keep the existing five Pilot visits out of the holdout. Begin with a candidate-only CPU read on several pairs and preserve a common cohort for all methods.

Two readers independently mark candidate lesion links while blinded to registration and model results, using chronological MRIs and original GT. Retain bilateral or similar lesions as ambiguous until adjudicated. Record lesion location, confidence, evidence source, disagreements, unresolved cases and survivals/disappearances separately. Reserve independent normal-anatomy landmarks for spatial validation and report TRE in mm. Report identity agreement; include only adjudicated links in longitudinal metrics. Coverage and distance-based visit-local metrics can use all confirmed GT lesions. Neither propagated overlap nor algorithm similarity supplies identity truth.

## Minimum GPU design and budget

R-E8 is triggered by a verified ceiling or independently useful localization/search gain. Reuse Phase II geometry checks and compare L0 plus spatial tolerance before provisioning any GPU. R-E9 then retains L0 and one independently screened candidate. On two independent follow-up pairs, the 2×2 exchange of historical MRI transformation and Mask transformation generates at most 8 Axial condition forwards. This is the shared first III-A sensitivity experiment. III-V uses the same exports and cache so it needs no additional forward while both frozen model outputs are available. A revised model, threshold search or sealed Test data is outside this design.

Phase 0–I measured approximately 12–16 minutes per conditioned Axial worker. Four paired dual-T4 waves imply 48–64 minutes of worker wall time. Budget estimate is 65–90 minutes with initialization, private readback and headroom, at most 3 nominal GPU-device-hours for a 90-minute dual-T4 allocation. Any missing independent Swin inference or additional Oracle forward is a distinct scoped request. No launch is scheduled. The next compute authorization requires an eligible alternative, a frozen pair roster and explicit GPU approval.

## Core literature

- Task-dependent object detection, candidate classification and segmentation metrics. [Metrics Reloaded](https://doi.org/10.1038/s41592-023-02151-z)
- Empty references, one-to-one matching and metric pitfalls. [Reinke et al.](https://www.nature.com/articles/s41592-023-02150-0)
- Tolerance and physical surface area in contour evaluation. [Nikolov et al.](https://www.jmir.org/2021/7/e26151/)
- Independent spatial accuracy and limitations of overlap surrogates. [Rohlfing](https://pubmed.ncbi.nlm.nih.gov/21827972/) · [Fitzpatrick et al.](https://ieeexplore.ieee.org/abstract/document/736021)
- Registration and model lineage. [Phase II core literature](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/e9782b499f5836f2891d4f33ae377996ae67226d/experiments/metseg_longitudinal_phase_ii/LITERATURE.md)

# Parallel III-B/V preparation

## III-B

The frozen 137-candidate bank and existing per-candidate feature ledgers remain the source for engineering checks. Keep candidate/GT lineage and comparator definitions from L/C/S v2. Use a shared candidate bank, patient folds and primary assignments for every feature contrast.

| Control | Feature increment |
| --- | --- |
| Probability-only | Peak, mean and P90, score calibration frozen on development patients |
| Probability+Shape | Add physical volume, surface area and compactness |
| +History | Add spatial prior distance, overlap, provenance and previous response |
| +Temporal | Add same-space local normalized MRI change |
| +Anatomy/Hessian | Add label, brain-surface proxy and frozen TUBE/BLOB |
| +Multi-view | Add per-view response, support and agreement |

Drop one entire block at a time from the full feature model. Test conditional recall and FP rejection at the B1 and B3 working points, plus dynamic FROC and independent patient-paired intervals. Freeze the fitted model and thresholds using patient-grouped Train development before independent Validation. The five replay visits supply feature acceptance and exploratory results. A 10 mm³ prediction filter removed one FP and retained 19 TP in this replay. Retain it as a candidate alongside continuous volume. Current GT lesion-size strata stay separate.

## III-V

V-I stays at the accepted cache replay. Axial-half has a single favorable operating-point comparison and awaits a common curve. V-II uses named input operators in [vii_inputs.json](vii_inputs.json), with A0 aliased only under the same full model identity. Frozen V3 uses 8 modalities and 5 neighboring planes per channel. Existing Kaile model families differ in stage, sampling or views. They supply provenance and rationale. Claims about the value of Anatomy initialization, hard negatives, tiny-lesion sampling, dropout or loss require matched training on the same cohort and schedule with independent seeds. [Frozen Kaile implementation](https://github.com/Strange-Noah/BrainSeg-Longitudinal/tree/1803705483c6ca4654c422dcce3935adfc2388c9/experiments/met_seg)

Swin complementarity is asset-dependent. The prior search found aggregate size-sweep evidence. A compatible native hard mask can support a single matched work point. A compatible probability archive supports a full curve. Require manifest, exact visit, native grid, checkpoint, threshold/filter state and evaluator identity. [Earlier asset audit](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/db4ac765c608dbdb2f85f26755c5c95aadb7af58/experiments/metseg_longitudinal_lcs_v2/ASSETS.md)

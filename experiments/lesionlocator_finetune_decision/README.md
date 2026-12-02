# LesionLocator pre-fine-tuning decision study

The study uses UCSD-BMETS Protocol v1, native T1c geometry and raw enhancing label 3. Strict references require reciprocal unique overlap on the same native grid. Extended references are separate identity proxies defined with Train-only calibration. Oracle outputs are diagnostic and use target labels. Formal Conditional U-Net inference uses current MRI and a propagated historical prompt.

E0 archives per-patient visit geometry, component masks and overlap counts. E1 uses those references to measure registration potential. E2 freezes the selected propagation method before E3 isolates the official Conditional U-Net. E4 combines the frozen-model findings with static weight, training-code and resource review.

The official tracking checkpoint and adapted plans identities are pinned in [CONFIG.json](CONFIG.json). This phase studies inference and feasibility. All patient-level records are private.

## Terminal recovery

The sole GPU execution reached Kaggle COMPLETE. Independent SHA-256 collection verified 45 patients, 159 examinations and 114 pairs, with the complete U0–U2 and 32 Strict + 16 Extended-only diagnostic inventory. The existing registered CPU export finished successfully. Remaining formal GPU queue: zero. No additional notebooks were submitted.

- [Terminal collector](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876077609)
- [CPU export and diagnostic coverage](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876795020)
- [Resource and figure index](RESOURCE_AND_FIGURE_INDEX.md)
- [Final scientific summary](FINAL_SUMMARY.md)

The terminal receipt prevents future submissions under this campaign. The registry still retains the scheduled recovery route and formal remains disabled. The paired historical bypass interval, final diagnostic plots and explicit full-prefix archive anomaly audit await the reviewed supplemental export.

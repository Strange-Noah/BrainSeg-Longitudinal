# LesionLocator pre-fine-tuning decision study

The study uses UCSD-BMETS Protocol v1, native T1c geometry and raw enhancing label 3. Strict references require reciprocal unique overlap on the same native grid. Extended references are separate identity proxies defined with Train-only calibration. Oracle outputs are diagnostic and use target labels. Formal Conditional U-Net inference uses current MRI and a propagated historical prompt.

E0 archives per-patient visit geometry, component masks and overlap counts. E1 uses those references to measure registration potential. E2 freezes the selected propagation method before E3 isolates the official Conditional U-Net. E4 combines the frozen-model findings with static weight, training-code and resource review.

The official tracking checkpoint and adapted plans identities are pinned in [CONFIG.json](CONFIG.json). This phase studies inference and feasibility. All patient-level records are private.

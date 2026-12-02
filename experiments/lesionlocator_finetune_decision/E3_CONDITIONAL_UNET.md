# E3 Conditional U-Net isolation

The formal condition uses frozen fold 0 with T1c, L0 as P*, teacher-forced historical prompts, no mirroring, and the official adapted native exporter. U0 is direct propagated history, U1 is the ROI/padding/export control, and U2 is the frozen official U-Net on the identical input path. The follow-up annotation is read in the scoring path after the formal forwards. U3–U6 use a separate frozen diagnostic subset and a fixed diagnostic ROI.

## Verified launch and equivalence

- [Exact inference source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/0d15c4738bba0c316f21244a11c099e40ec5d3f2)
- [Private input publication](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46821719334) recovered private version 1 with SHA-256 `f4faec570e13d9e8d3b382dcd788317d9266703ba377515b81418b9cd9c07b98`. The lease expires 2026-12-03 14:01:19 Asia/Shanghai. The free session cap is 33,058 seconds.
- [Provider execution](https://www.kaggle.com/code/mathewzhou/novo-lesionlocator-decision-46821719334) logged formal CUDA forwards on both T4 devices starting at 2026-12-02 14:12:45 Asia/Shanghai.
- The same-session equivalence test produced exact concatenated inputs, a maximum embedded-logit absolute difference of 0, and identical native binary masks. The private smoke archive SHA-256 is `48fa8e55df9b0624dee33391d80ceb88e02a70d82ce9a9336ddca517b5cef13b`. The [independent recovery job](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46822987488) verified the archive and emitted formal coverage.

## Initial GPU acceptance

The initial supervision covered 11 minutes 11 seconds from the first formal CUDA forward. Both T4 workers ran formal inference. The same-session smoke matched the official concatenated input exactly, had zero maximum embedded-logit difference, and produced identical native binary masks. The [independent smoke recovery](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46822987488) verified its SHA-256.

One patient and three follow-up pairs reached durable R2 storage during the initial window. The [independent formal readback](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46824284858) verified that archive. The sampled logs contained no numerical or OOM errors. Live log access had intermittent connection errors. The [scheduled private recovery](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/workflows/kaggle-benchmark.yml) handles subsequent archives and terminal coverage.

## Formal coverage and terminal export

The [independent R2 collection](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46861539855) recovered **44 of 45 patient archives** at 2026-12-02 18:30:06 Asia/Shanghai. Kaggle's logged upload and readback events cover **112 of 114 adjacent pairs**. The remaining two-pair case had a confirmed formal CUDA forward at 16:25:48 Asia/Shanghai. At the subsequent authenticated check Kaggle still reported RUNNING. The bounded log read found no computational error and ended with an intermittent connection error.

The active notebook remains the sole E3 execution. Full-cohort evaluation and E4 decision require the remaining archive, full coverage and the terminal provider receipt. The [registered CPU export](https://github.com/Strange-Noah/BrainSeg-Longitudinal/pull/75) operates on those completed receipts and archives the private diagnostic figures and aggregate resource findings.

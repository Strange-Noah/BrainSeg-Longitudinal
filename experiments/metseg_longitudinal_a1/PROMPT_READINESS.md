# Phase III condition admission and Prompt Utilization readiness

**CPU implementation verified. P01 scientific subset frozen. GPU execution awaits a separate owner lease and deployment through the trusted dispatcher.**

A0–A2 and P0–P2 require verified patient and visit order, native inputs, prior source, checkpoint, and preprocessing. Missing conditions are unavailable, and ambiguous longitudinal identities remain eligible for visit-local L/C/S. A3/A4 additionally require distinct readers, adjudication, one-to-one links, and exact approved mask bytes. The existing blinded review packets remain available. The Train prescreen is not classified as weak without a compatible baseline probability map.

## Actual P01 evidence

The matched FP32 Tri-view cache has eight current enhancing lesions. Five have peaks below 0.20 in each individual view, with a maximum Axial peak of approximately 0.0005294 across those five. Three are detected by the frozen Axial work point and serve as controls within the same visit. The five weak responses were present before view averaging.

One distinct legacy object is admitted to Prompt P0. Its original Phase 0–I receipt, independently read native result hash, prior semantics, same four current MRI inputs and historical T1c, epoch 04/06, TTA, FP32 and output space are preserved. The original Phase I slot-3 empty-reviewed proof remains available for A0/A2 and is outside the Prompt object count. Other legacy references carry no executable cache credit until exact forward admission.

P1 uses the union of fixed 2 mm physical spheres centered at current enhancement component centroids. P2 uses raw label 3 from the current visit. Both are diagnostic Oracle inputs, stored separately from observational output and excluded from deployment claims and operating-point selection. Current GT is only used for Oracle construction and offline scoring. The three-arm analysis flags weak and normal strata and reports common-support response, low-threshold candidate localization, classification curves and work point, common-target contours, retention and false-positive events. P1−P0 measures response to location; P2−P1 measures the additional response conditional on giving the true shape. These are diagnostic contrasts.

## Exact plan, launch, and recovery

The private R2 package contains independently read-back inputs and execution freeze. The freeze identifies original R2 objects, model and runtime digests, P0 cache origin, forward SHA for all three conditions, and the expected input layout. Materialize only those exact assets via the existing short-object-grant path. Package the plan with `package_prompt.py`, grant only the result, receipt and event objects, and pass the exact package through the registered trusted path. The launch guard requires separate exact authorization, private notebook metadata, bounded wall time and an immutable R2 submission claim. Deployment of the exact package and its provider-side GPU startup have not been executed.

The requested maximum is one dual-T4 session of **60 minutes / 2 nominal device-hours**. P0 is read from its admitted cache. P1 and P2 execute as one pair of independent new Axial units, each with two epochs and four TTAs per epoch (16 epoch/TTA evaluations in total). The Phase 0–I measured range was 716–954 s per full Axial worker unit and up to 108 s for R2 write/readback. Using 1,068 s for the parallel wave, 180 s for P0 and 600 s for setup/closure gives approximately 31 minutes before margin. Provider queue delay and first-time staging are excluded from the measured baseline.

The runtime checks two CUDA T4s, checks remaining wall time before starting a wave, verifies atomic result and receipt readbacks, and identifies fresh forward versus recovered cache in unit receipts. After GPU authorization, verify the first complete output before handing off. Owner authorization is still required. Future branching remains as specified: successful ideal prompting supports continuing A1; P2-only response motivates shape dependence; failure under ideal prompting prioritizes V-II. The B/V design continues independently using the existing candidate library; Swin remains cache-dependent.

- [A1 historical reader packages and readiness](READINESS.md)
- [B/V matrix and Swin asset dependency](PHASE_III_BV.md)
- [CPU acceptance](PROMPT_TEST_RESULTS.txt)

Private archive verification confirmed both checkpoint object sizes against the accepted source inventory. Full SHA-256 readbacks cover the Prompt masks, model runtime manifest, visit intake and execution freeze. The receipt for the execution freeze has SHA-256 `f4c495d6db812d47d070570c0ccb60f6bc3ef15d2ba6551f3494bbb7124e246d`. The package is not a new GPU execution receipt.

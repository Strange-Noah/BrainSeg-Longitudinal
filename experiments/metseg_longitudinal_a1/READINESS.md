# MetSeg III-A1 readiness

## Status

**CPU preparation complete. Scientific roster and GPU launch blocked.** Four adjacent pairs have private reader packets and a screened roster. Three reuse accepted Validation Pilot evidence from two patients. One is a bounded Train structural pre-screen from the canonical manifest. Its baseline probabilities and historical prediction have yet to be measured. No pair has two independent human reads or adjudication. The four pairs are a screening roster. Final case selection requires a confirmed persistent weak/missed lesion, plus normal detection, historical FP and independently reviewed incident-lesion controls. The current replay contains observable weak responses and prior FP evidence, with unconfirmed temporal identities. An unlinked lesion remains ambiguous.

| Screening slot | Basis | Reader status |
| --- | --- | --- |
| P01 | Cached five weak-response follow-up targets and two geometric linkage proposals | BLOCKED |
| P02 | Empty reviewed history and available cached control outputs, zero overlap proposals | BLOCKED |
| P03 | Cached follow-up, normal Axial detections and one low-scoring Tri-view candidate that crossed the METRO support threshold | BLOCKED |
| P04 | Train-only pre-screen, one positive overlap proposal from structural labels, no confirmed axial probability record | BLOCKED |

The verified Kaile validation CSV has 159 visit rows, one Dice and aggregate voxel/component counts per row. These fields help screen visits but cannot establish lesion-wise weak response. A compatible Train probability cache has not been confirmed. P04 requires a current axial A0 to measure weak response and one previous-visit Axial output for A1 if compatible caches remain absent. The current A0 can be reused within the 20 A1 outcomes if produced on the full frozen contract. A previous-visit auxiliary forward is outside the 20 current-visit A0–A4 outputs unless an amended scope explicitly counts it. It requires separate resource accounting. P02 can remain a control without A3/A4 when independent review confirms there is no valid target-to-history link.

## Reader handoff

Private index: `s3://novo-nordisk-pbl/novo-nordisk/experiments/metseg-longitudinal/phase-iii-a1/readiness-v1/private/SCREENED_ROSTER.json`. SHA-256 `dda18b8a640cff8cd93c87c482e3b255c8f424201c3e80cbe54f779fcf4ad5af`. Each packet includes chronological native T1c, raw GT, candidate-neutral component numbers, centroid coordinates, physical volumes and one blank form. The index contains original versioned modality/GT references, stable visit keys and the receipt for each archive. Use `export_reader.py` to distribute the blinded view through authorized private access. Keep the overlap-suggestion file with the adjudicator until the independent forms are locked.

Minimum return per pair is two independently prepared private CSVs with the pair key, reader IDs, prior and current component IDs, persistent/incident/resolved/ambiguous status, confidence and justification. The adjudicator returns the accepted one-to-one links and unresolved disagreements with both form fingerprints. The scientific owner then locks the final four pairs and verifies controls. Only the private approved receipt binds actual reader records to prepared mask digests. Any disputed link remains out of A3/A4. No reader was contacted or simulated.

## A1 freeze and runner

A0 zeros PRIOR_ET. A1/A2 use fixed L0 predicted/reviewed prior. A3 is nearest-neighbor rendering of a physical centroid shift with original component extent preserved. A4 substitutes the confirmed linked current raw label-3 instance. Both retain the unlinked historical masks and report rendering offsets. The all-current-GT prompt is out of scope. Fixed inputs are prior T1c, current four modalities, original Hessian, native restoration, FP32, axial V3 epochs 04 and 06, and four TTA orientations in each epoch. Each ensemble outcome represents eight model evaluations per slice window, combined in the original logit domain.

The private provisional manifest defines 20 condition slots, conditions, prior provenance, output/recovery key templates, source and model hashes. Final exact tasks stay blocked until approved identity and newly prepared input hashes exist. `freeze.py` binds materialized input files and an approved pair. `session.py` preflights two-worker wave plans, validates time and the exact approved package, and runs the existing worker through `runner.py`. Oracle output keys use `diagnostic-oracle`, while A0/A1/A2 use `observational`. The actual GPU adapter reuses the frozen worker and extends only the explicit mask-provenance enum with a derived-source hash. Native output validation checks reference geometry, sorted unique support, bounds and finite logits. Each object is conditionally written and independently read back before its task receipt is committed. Retries recover receipt-bound results. Orphan results without a receipt require byte verification against a recomputed result. The hosted entry requires the trusted dispatcher to bind the exact package after owner authorization. It has not been registered or exercised on a real T4 in this preparation.

Execution order is reader freeze → prepare A1/A2 and assemble A3/A4 → validate per-input SHA-256 → validate exact cache or queue the full Axial unit → two independent T4 workers → immutable output and checksum receipt → CPU L/C/S and FP/TP events. Unit metadata includes manifest and split, patient/visit IDs, prior source, both model and runtime identities, config and input digests, estimated time, and result/recovery keys. `score.py` computes per-lesion peak/mean/P90 changes on shared native support, localization, fixed working-point classification, conditional contours, TP changes and historic FP continuations. Keep diagnostic rows separate from deployment analyses.

The test fixture ran five conditions in three waves and recovered all five without model execution. It demonstrated malformed-input and corrupt-output rejection, separate Oracle keys, admission limits and deterministic orphan repair. A separate synthetic R2 PUT/readback and fresh-client recovery passed through presigned object grants. No GPU was allocated.

## Slot 3 cache proof

The prior reviewed raw GT has zero enhancing voxels. The frozen worker injects only the binary past mask into PRIOR_ET and retains the same historical T1c in the baseline and reviewed arms. The two independently accepted archives share SHA-256 `e063c2366905d2b22bc20f96b476136dfadcc6ecd2d47e628f9f51c7a6929336`. The contour evaluator now verifies upstream acceptance, empty label-3 data, equal archived digests and actual baseline bytes before using this fallback. The former slot-specific conditional is gone. Foundation scores remain backed by their accepted artifacts.

## Resource request after identity freeze

Up to four pairs, 20 current Axial ensembles, two T4×2 sessions of at most 90 minutes each, at most 6 nominal device-hours. The three replay pairs have **9 prior condition references, 8 distinct result objects**, pending exact input/condition admission for the final roster. A3/A4 have zero verified caches. P04 has zero admitted caches. Slot 3's empty-reviewed alias supplies two conditions from one result object. Historical references are not unconditional cache credit for changed cases.

Measured full FP32 Axial wall time, including both epochs and all TTA, was 716–954 s per worker in Phase 0–I. R2 write/readback reached 108 s per unit. Use 1,068 s per new unit and reserve 600 s/session for startup and finalization. Five waves then need about 99 minutes and exceed the per-session cap. Four waves fit conservatively in about 81 minutes, for at most eight cold units per session and 16 across two sessions. Completing 20 outcomes in the cap needs at least four exact reuses or a lower observed bound. Cache admission and complete condition groups govern whether both sessions can finish the roster. Preserve whole-pair groups and defer any that cannot finish. No new session starts under this document.

## Decisions preserved

The fixed METRO recovery is reproducible by ordinary threshold lowering. B3 gained three exploratory zero-FP detections. A 10 mm³ minimum-size filter preserved 19 TP and removed one FP in the Pilot. Axial-half still needs curve comparison. L0 is provisional. R-E9 remains conditional and III-A1 is independent. The observed A contour-fidelity reduction motivates measuring all L/C/S components. [III-B/V matrix](PHASE_III_BV.md)

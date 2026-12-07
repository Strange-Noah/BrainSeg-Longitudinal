# MetSeg-Longitudinal Phase II

The unified architecture uses Registration for shared spatial history, MetSeg V3 with optional pre-fusion (A), then candidate gating with optional post-fusion (B). Study evidence comes from the completed five-visit Phase 0–I Pilot and a paired CPU comparison on its three adjacent follow-ups. MetSeg probabilities, model weights and the evaluation split are frozen.

- [A+B and information fidelity protocol](PROTOCOL.md)
- [Registration and Pilot results](REPORT.md)
- [Core literature](LITERATURE.md)
- [Source and input identities](ASSETS.json)

The private R2 ledger binds per-lesion findings, native transforms, technical results and independently re-read SHA-256 fingerprints. Public artifacts contain aggregate research results and reproducibility metadata. Pilot visit slots and original medical assets are confined to the private archive.

## Reproduction

The evaluation uses the shared `research.evaluate` and the Phase 0–I candidate evaluator `candidates.py`. The candidate evaluator is reused byte-for-byte in this directory. Run with the team repository root on `PYTHONPATH`. The CPU scripts consume native input and cached probability files staged through existing private access. The Stage I asset anchor and project and external source revisions are recorded in `ASSETS.json`. Model inputs are historical and current MRI. Current annotation access is confined to coverage, oracle and final evaluation.

Run `test_rigid.py` for the synthetic coordinate contract. Run `compare.py` once per frozen pair with the verified private inputs. `synthmorph_cpu.py` requires the official version and two weight hashes from `ASSETS.json`. R3 consumes the frozen Anatomy checkpoint labels. The CPU runner `anatomy_cpu.py` uses Kaile's original four-modality preprocessing and restores the output to native T1c. `trace_pilot.py` and `trace_candidates.py` reproduce the private Phase 0–I evidence, and `summarize.py` produces aggregate-only metrics.

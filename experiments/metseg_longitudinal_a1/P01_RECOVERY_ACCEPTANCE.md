# P01 recovery engineering acceptance

## Prior run and retained result

The previous Notebook's Batch execution is `CANCEL_ACKNOWLEDGED`. Its separate Interactive compute recorded a failure. Interactive GPU release is unconfirmed through the supported status interface. The failed execution and its archived evidence remain intact. The original P0 object has a full verified SHA-256 and remains the baseline.

## Genuine CPU subprocess

The archived T4-compatible Phase I worker ran in the same `runtime/tools/met_seg/kit` layout as the Kaggle package with the explicit, content-verified project root as both Python search path and working directory. CPU P1 and P2 each loaded the frozen epoch 04 and 06 checkpoint state dicts with strict key and shape matching. Each ran the actual FP32 TTA4 forward and native export on synthetic MRI, historical T1c and binary priors. Both outputs had shape 48 × 48 × 7 and 16,128 finite logits at valid, sorted native support indices. Both affines matched the input.

The two forwards took approximately 4.1 s and 3.7 s on the compact CPU fixture. These timings do not estimate full-case CUDA throughput. The subprocess verified 14 project module files at import and 16 upstream module files after model loading. CPU versions were PyTorch 2.7.1, NumPy 2.4.6, SciPy 1.17.1, nibabel 5.4.2 and scikit-learn 1.7.2. On Kaggle, the worker records the actual dependency versions it loads. Phase I compatibility is preserved through the frozen FP32 worker, disabled CUDA autocast for FP32, unchanged epoch 04 and 06 checkpoints and the original BF16-only Ampere guard.

An actual subprocess with a deliberately absent synthetic historical input failed after `imports-ready`. Sanitization retained the exception type, exit code and traceback locations and removed the input path. Seven CPU unit tests passed, including required prior release evidence, immutable submission gating and log sanitization.

## Frozen recovery and scientific scope

Execution ID `p01-prompt-20261209-r1` has an exact verified recovery plan SHA-256 `3d15e74570713a8911a10d66c374a6209b6801c9229bdc6fa64805afe409bcc1`. The plan has one parallel P1/P2 wave and the independently verified P0 reference. Real current MRI, historical T1c, prompt masks, runtime, config and checkpoint bytes matched the frozen inputs. P1 and P2 retained their original scientific forward fingerprints. Execution code and readback receipts have a separate identity. The private staging specification includes 13 inputs and 25 exact result, diagnostic and control keys.

The new runtime records and reads back each worker's stages, sanitized failures and committed result. The dispatcher checks the new execution identity, an explicit owner lease, actual evidence of prior Interactive release and a conditional submission claim. The runtime also claims its execution before computing. The old one-session authorization has been exercised. A single replacement session requires explicit authorization. No replacement GPU job has been launched. P1/P2 results and both scientific contrasts remain pending.

[Prior execution source](https://github.com/Strange-Noah/BrainSeg-Longitudinal/commit/94edc4271a2b9cc8911f14bb8452cb5a524f395c) · [Old Kaggle Notebook](https://www.kaggle.com/code/mathewzhou/novo-metseg-p01-prompt-20261208)

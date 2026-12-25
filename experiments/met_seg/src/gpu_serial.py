"""Run a script with the GPU parts of the volume loader serialised (2026-12-01).

The training / inference loaders run in several threads (--load-workers) and each computes the Hessian tube/blob
features, the 3 mm guard dilation and the surface band ON THE GPU (hessian_prior.py), next to the training step.
With 4 threads at once the peak went over the 0.90 memory cap (CUDA OOM in hessian_prior._eigenvalues, V4 epoch 4).
This wrapper puts one lock around those three functions, so at most one loader uses GPU memory at a time, and
returns that memory to the allocator afterwards; the CPU parts of loading (reading, resampling) stay parallel.
Values are unchanged (same functions, same inputs); hessian_prior.py itself is not edited, so its recorded hash and
every run_config stay valid and runs resume from recovery.pth.

Usage: python gpu_serial.py SCRIPT [ARGS ...]   (e.g. via run_low_priority.py gpu_serial.py retrain_v4.py ...)
"""
from functools import wraps
import os
from pathlib import Path
import runpy
import sys
import threading

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import hessian_prior  # noqa: E402  must be patched before retrain_v3_combined does `from hessian_prior import ...`

LOCK = threading.RLock()  # re-entrant: surface_band may call dilate
# GPU_SERIAL_EMPTY_CACHE=0: keep PyTorch's cache after each loader call. The lock alone bounds the peak; emptying the
# cache every visit made the training step re-allocate its blocks (GPU idle, ~4.3 -> 5.6 s/visit in V4 epoch 5).
EMPTY_CACHE = os.environ.get("GPU_SERIAL_EMPTY_CACHE", "1") != "0"


def serialised(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        import torch
        with LOCK:
            try:
                return fn(*args, **kwargs)
            finally:
                if EMPTY_CACHE and torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
    return run


for name in ("shape_features", "dilate", "surface_band"):
    setattr(hessian_prior, name, serialised(getattr(hessian_prior, name)))

if __name__ == "__main__":
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    print(f"gpu_serial: GPU loader functions serialised for {script.name} (empty_cache {EMPTY_CACHE})",
          file=sys.stderr, flush=True)
    runpy.run_path(str(script), run_name="__main__")

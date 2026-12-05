"""Run a Met-Seg script on a GPU other than the RTX 4090 it was written for (reproduction kit, 2026-12-05).

The scripts pick the first CUDA device whose name contains "RTX 4090" and stop otherwise. This launcher leaves the
code untouched: it makes torch report the chosen device (default cuda:0, or METSEG_GPU_INDEX) under a name that
passes that check, then runs the script as __main__. Computation is unchanged. The scripts use bfloat16 autocast,
so the GPU must support bf16 (Ampere or newer: RTX 30/40, A10, A100, L4, H100; not T4, V100 or P100).

    python kit/any_gpu.py ensemble_views.py infer --member cor --run ... --epochs 8
    python kit/any_gpu.py tune_postprocess.py infer --v3-epochs 4 6 --no-v2

Use it for the GPU inference commands (they load data in threads). CPU steps (sweep, export, check) run directly.
"""
import os
from pathlib import Path
import runpy
import sys

import torch

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
if not torch.cuda.is_available():
    raise SystemExit("no CUDA device visible to PyTorch")
CHOSEN = int(os.environ.get("METSEG_GPU_INDEX", "0"))
if not torch.cuda.is_bf16_supported():
    raise SystemExit(f"{torch.cuda.get_device_name(CHOSEN)} has no bfloat16 support; the scripts need it")
_name = torch.cuda.get_device_name


def get_device_name(device=None):
    index = device.index if isinstance(device, torch.device) else device
    real = _name(device)
    return f"{real} (used as RTX 4090 by kit/any_gpu.py)" if (index or 0) == CHOSEN else real


torch.cuda.get_device_name = get_device_name
print(f"any_gpu: running on cuda:{CHOSEN} {_name(CHOSEN)}", flush=True)
script = Path(sys.argv[1]).resolve()
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")

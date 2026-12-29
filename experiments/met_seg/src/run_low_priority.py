"""Run a Python script at Windows BELOW_NORMAL priority so the desktop stays responsive.

Usage: python run_low_priority.py SCRIPT [ARGS ...]
"""
import ctypes
from pathlib import Path
import runpy
import sys

BELOW_NORMAL_PRIORITY_CLASS = 0x4000

if __name__ == "__main__":
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p  # pseudo-handle -1 must stay 64-bit
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS):
        print("warning: could not lower process priority", file=sys.stderr)
    # Optional GPU memory cap (env CUDA_MEMORY_FRACTION, e.g. 0.93). With a cap, PyTorch frees its
    # cached blocks and retries when it reaches the limit, instead of the Windows driver silently
    # spilling allocations into shared system memory (which slows training several-fold).
    fraction = float(__import__("os").environ.get("CUDA_MEMORY_FRACTION", "0") or 0)
    if fraction:
        import torch
        for index in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(fraction, index)
        print(f"GPU memory cap: {fraction:.2f} of each device", file=sys.stderr, flush=True)
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")

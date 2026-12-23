"""Check visibility, then constrain a fresh child to one already visible GPU."""
import os
import re


def single(env, count, gpu):
    if type(gpu) is not bool or type(count) is not int:
        raise ValueError("device request")
    if not gpu:
        if count != 0:
            raise ValueError("unexpected accelerator")
        return env.copy()
    if count not in (1, 2):
        raise ValueError("unsupported allocation")
    child = env.copy()
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        ids = visible.split(",")
        if len(ids) != count or len(set(ids)) != count or not all(
            re.fullmatch(r"(?:[0-9]+|GPU-[a-fA-F0-9-]{8,})", i) for i in ids
        ):
            raise ValueError("ambiguous device mask")
        child["CUDA_VISIBLE_DEVICES"] = ids[0]
    else:
        child["CUDA_VISIBLE_DEVICES"] = "0"
    return child


def device(gpu):
    import subprocess
    import sys
    step = "import"
    try:
        import torch
        step = "enumerate"
        count = torch.cuda.device_count()
        print("MET23_DEVICE visible", int(count), "expected", int(gpu), flush=True)
        step = "visibility"
        env = single(os.environ, count, gpu)
        if gpu:
            step = "child_cuda"
            code = ("import torch,sys; c=torch.cuda.device_count(); "
                    "sys.exit(2) if c!=1 or not torch.cuda.is_available() else None; "
                    "torch.ones(1,device='cuda:0').sum().item(); torch.cuda.synchronize()")
            subprocess.run([sys.executable, "-c", code], check=True, env=env,
                           timeout=45, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("MET23_DEVICE child 1 cuda_ok", flush=True)
        return env
    except Exception as exc:
        name = type(exc).__name__
        safe = ("ImportError","ModuleNotFoundError","RuntimeError","OSError","ValueError",
                "CalledProcessError","TimeoutExpired")
        print("MET23_DEVICE failure", step, name if name in safe else "other", flush=True)
        raise RuntimeError("device preflight failed") from None

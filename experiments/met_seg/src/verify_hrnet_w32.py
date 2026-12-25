from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
CHECKPOINT = ROOT / "checkpoints" / "2d_model.pth"
WEIGHT_HASH = CHECKPOINT.with_suffix(".pth.sha256")
REPORT = ROOT / "verify_hrnet_w32.json"
EXPECTED_SOURCE = "59e9fad69a8a250c682b0dcb8d390714fb7982a1"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_source_commit():
    source_commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if source_commit != EXPECTED_SOURCE:
        raise ValueError(f"Unexpected Met-Seg source commit: {source_commit}")
    return source_commit


def verified_checkpoint_sha256():
    expected_hash, expected_file = WEIGHT_HASH.read_text(encoding="ascii").split()
    checkpoint_hash = sha256(CHECKPOINT)
    if expected_file != CHECKPOINT.name or checkpoint_hash != expected_hash:
        raise ValueError("Checkpoint bytes do not match the recorded SHA-256")
    return checkpoint_hash


def build_hrnet_w32(attention_ratio=None):
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from m_seg.models.HRNet.config import hrnet_w32
    from m_seg.models.HRNet.hrnet import HighResolutionNet

    return HighResolutionNet(
        config=hrnet_w32,
        inp_classes=20,
        num_classes=1,
        ratio=attention_ratio,
        norm="batch_norm",
        activation=torch.nn.SiLU(inplace=True),
        momentum=0.1,
        bias=True,
        multi_scale_output=True,
        ocr=False,
        scale_factor=2.0,
    )


def main():
    source_commit = verified_source_commit()
    checkpoint_hash = verified_checkpoint_sha256()
    print(f"Checkpoint SHA-256: {checkpoint_hash}", flush=True)

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping) and isinstance(payload.get("state_dict"), Mapping):
        state = payload["state_dict"]
        checkpoint_layout = "state_dict entry"
    else:
        state = payload
        checkpoint_layout = "bare state_dict"
    if not isinstance(state, Mapping) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise TypeError("Checkpoint does not contain a tensor state_dict")
    source_tensor_count = len(state)
    stem_shape = list(state["stem.0.weight"].shape)
    state_keys = set(state)
    saved_config = payload.get("config") if checkpoint_layout == "state_dict entry" else None
    ratio_in_checkpoint = isinstance(saved_config, Mapping) and "ratio" in saved_config
    if ratio_in_checkpoint:
        print(f"Attention ratio recorded in the checkpoint: {saved_config['ratio']!r}", flush=True)

    original = build_hrnet_w32(1.0 / 8)
    original_state = original.state_dict()
    original_missing = sorted(set(original_state) - state_keys)
    original_unexpected = sorted(state_keys - set(original_state))
    original_shape_differences = sorted(
        key for key in state_keys & set(original_state)
        if state[key].shape != original_state[key].shape
    )
    print(
        f"Published script ratio=1/8: {len(original_missing)} missing, "
        f"{len(original_unexpected)} unexpected, "
        f"{len(original_shape_differences)} differing shapes.",
        flush=True,
    )
    if (not original_missing
            or any(".attention." not in key for key in original_missing)
            or original_unexpected or original_shape_differences):
        raise ValueError("Checkpoint differs from the script outside the optional attention tensors")
    del original_state, original

    model = build_hrnet_w32(None)
    model_state = model.state_dict()
    model_keys = set(model_state)
    missing = sorted(model_keys - state_keys)
    unexpected = sorted(state_keys - model_keys)
    wrong_shapes = sorted(
        key for key in model_keys & state_keys if state[key].shape != model_state[key].shape
    )
    if missing or unexpected or wrong_shapes:
        raise ValueError(
            f"Checkpoint-matching HRNet-W32 differs: missing={missing[:5]}, "
            f"unexpected={unexpected[:5]}, shape={wrong_shapes[:5]}"
        )
    key_match = model.load_state_dict(state, strict=True)
    if key_match.missing_keys or key_match.unexpected_keys:
        raise ValueError("Strict checkpoint load did not match the full model state")
    print(
        f"Strict load succeeded at ratio=None: {source_tensor_count} state tensors, "
        f"stem {stem_shape}.",
        flush=True,
    )
    del model_state, state, payload

    gpu_index = next(
        (i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)),
        None,
    )
    if gpu_index is None:
        raise RuntimeError("PyTorch cannot access the local RTX 4090")
    device = torch.device("cuda", gpu_index)
    model.to(device).eval()
    input_shape = (1, 20, 176, 176)
    generator = torch.Generator().manual_seed(42)
    inputs = torch.randn(input_shape, generator=generator, dtype=torch.float32).to(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with torch.inference_mode():
        logits, auxiliary = model(inputs)
    torch.cuda.synchronize(device)
    elapsed_seconds = perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated(device)

    expected_shape = (1, 1, 176, 176)
    if tuple(logits.shape) != expected_shape or logits.device != device:
        raise RuntimeError(f"Unexpected output shape or device: {tuple(logits.shape)}, {logits.device}")
    outputs = [logits, *auxiliary]
    if not all(output.device == device and torch.isfinite(output).all().item() for output in outputs):
        raise RuntimeError("Forward pass produced a non-finite or non-CUDA output")
    minimum, maximum = torch.aminmax(logits)

    report = {
        "status": "passed",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": str(CHECKPOINT.relative_to(ROOT)),
            "bytes": CHECKPOINT.stat().st_size,
            "sha256": checkpoint_hash,
            "layout": checkpoint_layout,
        },
        "source": {
            "repository": "https://github.com/JonOttesen/Met-Seg",
            "commit": source_commit,
            "compatibility_patch": "hrnet2d_runtime.patch",
        },
        "model": {
            "configuration": "Met-Seg HRNet-W32 with checkpoint-matching attention disabled",
            "attention_ratio": None,
            "activation": "SiLU",
            "normalization": "batch_norm",
            "scale_factor": 2.0,
            "script_ratio_default_audit": {
                "ratio": 0.125,
                "missing_state_count_including_bn_counters": len(original_missing),
                "all_missing_keys_are_optional_attention": True,
                "unexpected_state_count": len(original_unexpected),
                "shape_difference_count": len(original_shape_differences),
            },
            "checkpoint_records_attention_ratio": ratio_in_checkpoint,
            "checkpoint_attention_ratio": saved_config["ratio"] if ratio_in_checkpoint else None,
            "input_channels": 20,
            "output_channels": 1,
            "state_tensors": source_tensor_count,
            "stem_weight_shape": stem_shape,
            "strict_load": True,
            "weights_only": True,
            "missing_keys": [],
            "unexpected_keys": [],
        },
        "runtime": {
            "python_executable": sys.executable,
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "device": str(device),
        },
        "forward": {
            "input_kind": "synthetic normal tensor",
            "random_seed": 42,
            "input_shape": list(inputs.shape),
            "input_dtype": str(inputs.dtype),
            "logits_shape": list(logits.shape),
            "logits_dtype": str(logits.dtype),
            "auxiliary_shapes": [list(tensor.shape) for tensor in auxiliary],
            "all_outputs_finite": True,
            "logit_min": minimum.item(),
            "logit_max": maximum.item(),
            "elapsed_seconds_including_first_forward_setup": elapsed_seconds,
            "torch_peak_allocated_bytes": peak_bytes,
        },
    }
    serialized = json.dumps(report, indent=2) + "\n"
    REPORT.write_text(serialized, encoding="utf-8")
    print(serialized, flush=True)


if __name__ == "__main__":
    main()

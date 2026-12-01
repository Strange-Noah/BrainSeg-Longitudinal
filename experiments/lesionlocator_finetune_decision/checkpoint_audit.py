"""CPU-only inventory of the exact official checkpoint, isolated from cloud credentials."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cloud.storage import connect, verify
from experiments.lesionlocator_benchmark import assets, baseline
from .reference import CONFIG, CONFIG_SHA, prefix


def inspect(path):
    import torch
    import numpy as np
    from numpy._core.multiarray import scalar

    classes = [scalar, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(classes):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    sizes = defaultdict(Counter)
    schemas = {}
    for name, tensor in sorted(checkpoint["network_weights"].items()):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Non-tensor in official state dictionary")
        if name.startswith("reg_net."):
            part = "Registration"
        elif name.startswith(("unet.encoder.", "unet.decoder.encoder.")):
            part = "Conditional encoder"
        elif name.startswith("unet.decoder.seg_layers."):
            part = "Conditional segmentation heads"
        elif name.startswith("unet.decoder."):
            part = "Conditional decoder"
        elif name.startswith("unet."):
            part = "Conditional other"
        else:
            part = "TrackNet top-level"
        buffer = name == "unet_patch_size" or name.endswith(
            (".running_mean", ".running_var", ".num_batches_tracked", ".identity_map", ".spacing"))
        sizes[part].update(tensors=1, named_buffer_elements=tensor.numel() if buffer else 0,
                           named_buffer_bytes=tensor.nbytes if buffer else 0,
                           other_elements=0 if buffer else tensor.numel(),
                           other_bytes=0 if buffer else tensor.nbytes)
        schemas[name] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype), named_buffer=buffer)
    if not sizes["Registration"]["tensors"] or not sizes["Conditional encoder"]["tensors"]:
        raise ValueError("Unexpected TrackNet key layout")
    return {"trainer": checkpoint["trainer_name"], "configuration": checkpoint["init_args"]["configuration"],
            "stored_state_by_prefix": sizes, "state_schema": schemas,
            "torch": torch.__version__, "buffer_classification": "static key classification"}


def run():
    source = os.environ["NOVO_SOURCE_SHA"]
    key = prefix(source).removesuffix("/E0") + "/E4/checkpoint-schema.json"
    client, bucket = connect(output=True)
    if bucket != "novo-nordisk-pbl-outputs":
        raise ValueError("Expected private output bucket")
    with tempfile.TemporaryDirectory(prefix="lesion-decision-checkpoint-") as directory:
        path = Path(directory) / "checkpoint.pth"
        member = assets.MEMBERS[-1]
        with path.open("xb") as stream:
            verify(client, bucket, f"{assets.PREFIX}/{member}", CONFIG["checkpoint_sha256"], stream)
        # The child has no inherited service environment and never executes upstream code.
        child = {"PATH": os.defpath, "HOME": directory, "CUDA_VISIBLE_DEVICES": "",
                 "PYTHONNOUSERSITE": "1"}
        result = subprocess.check_output([sys.executable, "-I", "-S", "-c",
            "import sys;sys.path.extend(sys.argv[3:]);import importlib,json;"
            "m=importlib.import_module(sys.argv[1]);"
            "print(json.dumps(m.inspect(sys.argv[2])))", __name__.replace("__main__",
            "experiments.lesionlocator_finetune_decision.checkpoint_audit"),
            str(path), str(Path(__file__).resolve().parents[2]), *[entry for entry in sys.path if entry]], env=child, cwd=directory, timeout=240)
    payload = json.loads(result)
    payload.update(source_sha=source, config_sha256=CONFIG_SHA, checkpoint_sha256=CONFIG["checkpoint_sha256"])
    baseline.save_once(client, bucket, key, payload)
    print(json.dumps({field: value for field, value in payload.items() if field != "state_schema"}))


if __name__ == "__main__":
    run()

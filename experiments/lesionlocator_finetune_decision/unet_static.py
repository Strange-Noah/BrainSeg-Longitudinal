"""Verify independent Conditional U-Net loading and unique parameter counts on CPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from cloud.storage import connect, verify
from experiments.lesionlocator_benchmark import assets, baseline
from .geometry_stage import ADAPTED_INTENSITY, ASSET_ROOT
from .reference import CONFIG, CONFIG_SHA, prefix
from .unet_assets import DATASET_SHA, frozen_unet


def probe(root):
    net, _, config, _, _ = frozen_unet(root, "cpu")
    groups = {}
    for k, value in net.named_parameters():
        group = ("encoder" if k.startswith("encoder.") else
                 "segmentation_heads" if k.startswith("decoder.seg_layers.") else "decoder")
        row = groups.setdefault(group, {"parameters": 0, "bytes": 0, "trainable_fp32_adamw_bytes": 0})
        row["parameters"] += value.numel()
        row["bytes"] += value.nbytes
        row["trainable_fp32_adamw_bytes"] += 16 * value.numel()
    return {"conditional_unet": groups, "unique_buffer_bytes": sum(t.nbytes for t in net.buffers()),
            "official_patch": list(config.patch_size), "strict_load": True}


def run():
    source = os.environ["NOVO_SOURCE_SHA"]
    client, bucket = connect(output=True)
    if bucket != "novo-nordisk-pbl-outputs":
        raise ValueError("Expected private project outputs bucket")
    with tempfile.TemporaryDirectory(prefix="ll-unet-static-") as folder:
        root = Path(folder)
        plans = CONFIG["plans_sha256"]
        members = {"dataset.json": (f"{assets.PREFIX}/{assets.MEMBERS[0]}", DATASET_SHA),
                   "plans.json": (f"{ASSET_ROOT}/{ADAPTED_INTENSITY}/combined-{plans}.json", plans),
                   "fold_0/checkpoint_final.pth": (f"{assets.PREFIX}/{assets.MEMBERS[-1]}",
                                                   CONFIG["checkpoint_sha256"])}
        for member, (key, sha) in members.items():
            dest = root/member
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                verify(client, bucket, key, sha, stream)
        clean = {"PATH": os.defpath, "HOME": folder, "CUDA_VISIBLE_DEVICES": "",
                 "PYTHONNOUSERSITE": "1", "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
        result = subprocess.check_output([sys.executable, "-m", "experiments.lesionlocator_finetune_decision.unet_static",
                                          str(root)], env=clean, cwd=root, text=True, timeout=300)
    payload = json.loads(result)
    payload.update(source_sha=source, config_sha256=CONFIG_SHA, checkpoint_sha256=CONFIG["checkpoint_sha256"])
    baseline.save_once(client, bucket, prefix(source).removesuffix("/E0")+"/E4/strict-unet.json", payload)
    print(json.dumps(payload))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(probe(Path(sys.argv[1]))))
    else:
        run()

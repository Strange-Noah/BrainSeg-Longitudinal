"""Met-Seg V2 metastasis fine-tuning started from anatomy-pretrained weights.

Single-factor comparison with V2: retrain_v2_finetuned.py runs unchanged (data, sampler, loss,
0.70 mm grid, CROP 224, batch 8, 6 epochs, schedule, evaluation) except the initial weights:

  * every parameter except the final classifier comes from the anatomy checkpoint
    (pretrain_anatomy.py), including the stem kernels it learned for the T2 slot;
  * the binary classifier aux_head.3 comes from the original Met-Seg checkpoint
    (--head original, default) or is freshly initialised (--head random);
  * deep_supervision_layers are unused by V2 and stay as in the Met-Seg checkpoint.

Usage:
    python finetune_from_anatomy.py --anatomy-checkpoint PATH [--output DIR] [--head original|random]
    python finetune_from_anatomy.py --anatomy-checkpoint PATH --verify-transfer
All other arguments (--load-workers, --eval-workers, --smoke-check) go to retrain_v2_finetuned.main().
"""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

import retrain_v2_finetuned as v2  # noqa: E402  (sets up the remaining import paths)
import torch  # noqa: E402

from verify_hrnet_w32 import CHECKPOINT, build_hrnet_w32, sha256  # noqa: E402

HEAD = "aux_head.3."


def binary_state_from_anatomy(path, head="original"):
    anatomy = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    metseg = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    body = {k for k in metseg if not k.startswith(HEAD)}
    if body != {k for k in anatomy if not k.startswith(HEAD)}:
        raise ValueError("Anatomy checkpoint does not have the Met-Seg HRNet-W32 body")
    state = {}
    for key, tensor in metseg.items():
        if key.startswith(HEAD):
            state[key] = tensor.clone()
        else:
            if anatomy[key].shape != tensor.shape:
                raise ValueError(f"{key}: shape {tuple(anatomy[key].shape)} != {tuple(tensor.shape)}")
            state[key] = anatomy[key].clone()
    if head == "random":
        torch.manual_seed(v2.SEED)
        fresh = torch.nn.Conv2d(metseg[HEAD + "weight"].shape[1], 1, 1)
        state[HEAD + "weight"], state[HEAD + "bias"] = fresh.weight.detach(), fresh.bias.detach()
    return state


def state_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(f"{name}:{tensor.dtype}:{list(tensor.shape)}\n".encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def install(anatomy_path, head):
    """Patch retrain_v2_finetuned so main() starts from the anatomy weights and records it."""
    anatomy_path = Path(anatomy_path)
    anatomy_sha = sha256(anatomy_path)
    state = binary_state_from_anatomy(anatomy_path, head)
    initial_sha = state_digest(state)
    original_create, original_config = v2.create_model_and_opt, v2.build_config

    def create_model_and_opt(device, total_steps, warmup_steps):
        model, optimizer, scheduler, layers, metseg_sha, _ = original_create(device, total_steps, warmup_steps)
        load = model.load_state_dict(state, strict=True)  # copies in place: optimizer references stay valid
        if load.missing_keys or load.unexpected_keys:
            raise ValueError("Incomplete anatomy-initialised state")
        return model, optimizer, scheduler, layers, metseg_sha, initial_sha

    def build_config(device, source_sha, initial, train, validation):
        cfg = original_config(device, source_sha, initial, train, validation)
        cfg["initialization"].update({
            "anatomy_pretrained_file": str(Path(anatomy_path).resolve()),
            "anatomy_pretrained_sha256": anatomy_sha,
            "binary_head": "Met-Seg checkpoint aux_head.3" if head == "original" else f"fresh, seed {v2.SEED}",
            "t2_stem_kernels": "as learned during anatomy pretraining (not re-zeroed)",
        })
        cfg["code_sha256"]["finetune_from_anatomy.py"] = sha256(ROOT / "finetune_from_anatomy.py")
        cfg["code_sha256"]["pretrain_anatomy.py"] = sha256(ROOT / "pretrain_anatomy.py")
        return cfg

    v2.create_model_and_opt, v2.build_config = create_model_and_opt, build_config
    return state


def verify_transfer(anatomy_path, state):
    anatomy = torch.load(anatomy_path, map_location="cpu", weights_only=True)["state_dict"]
    metseg = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    model = build_hrnet_w32(attention_ratio=None)
    model.load_state_dict(state, strict=True)
    model.deep_supervision = False
    model.eval()
    from_anatomy = sum(torch.equal(state[k], anatomy[k]) for k in state if not k.startswith(HEAD))
    head_from_metseg = all(torch.equal(state[k], metseg[k]) for k in state if k.startswith(HEAD))
    changed = sum(not torch.equal(state[k], metseg[k]) for k in state if not k.startswith(HEAD))
    with torch.no_grad():
        out = model(torch.randn(1, 20, 64, 64))
    print({"body_tensors_from_anatomy": f"{from_anatomy}/{sum(not k.startswith(HEAD) for k in state)}",
           "body_tensors_differing_from_metseg": changed, "head_from_metseg": head_from_metseg,
           "output_shape": list(out.shape)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--anatomy-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=v2.PROJECT / "outputs/met_seg/v2_anatomy_init_070mm")
    parser.add_argument("--head", choices=("original", "random"), default="original")
    parser.add_argument("--verify-transfer", action="store_true")
    args, rest = parser.parse_known_args()
    state = install(args.anatomy_checkpoint, args.head)
    if args.verify_transfer:
        verify_transfer(args.anatomy_checkpoint, state)
        return
    sys.argv = [str(ROOT / "retrain_v2_finetuned.py"), "--output", str(args.output), *rest]
    v2.main()


if __name__ == "__main__":
    main()

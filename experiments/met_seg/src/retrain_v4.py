"""Met-Seg V4 (2026-12-01): the V3 recipe (retrain_v3_combined.py) with a configurable working slice spacing,
slice window, epoch count and initialisation, plus an office-hours GPU duty limiter. No hashed V2/V3 file is edited:
this script sets the module constants before importing them and swaps two V3 functions.

What can change relative to V3 (everything else is V3 unchanged, see that file's docstring):
    --z MM            working slice spacing (V3: 1.0 mm; in-plane stays 0.70 mm)
    --slices N        2.5D window, odd (V3: 5). Input = 8 "modalities" x N slices, modality-major.
    --epochs E        cosine schedule length (V3: 6); --eval-epochs: validation epochs (V3: 2 4 6)
    --init            anatomy: anatomy checkpoint as V3 (the pretrained 5-slice MR kernels go to the central 5 slices
                      of each MR modality, all other stem kernels start at zero);
                      v3: start from a V3 checkpoint (its 5-slice kernels go to the central 5 slices of every channel)
    --ea-repeat K     each extra-axial TRAINING scan appears K times per epoch (V3: 1). Extra-axial = the pre-specified
                      stratified_analysis.py rule (>= 90% of label-3 voxels within 3 mm of the brain surface, no label 2)
                      applied to the training labels only (outputs/met_seg/diagnostics_v4/extra_axial_train.json).
GPU limiter (gpu_throttle.DutyController): sleeps between optimizer steps / validation forward passes so the GPU is busy
only `duty` of the time: --office-duty on weekdays --office-hours START END (local time), full speed otherwise, unless
outputs/met_seg/gpu_duty.txt holds a number (live override; 0 pauses, 1 is full speed). It does not change any value.

Usage:
    python retrain_v4.py --epochs 10 --eval-epochs 4 6 8 10 --ea-repeat 3
    python retrain_v4.py --z 0.6 --slices 7 --epochs 10 --eval-epochs 4 6 8 10 --output DIR
    python retrain_v4.py --z 0.6 --slices 7 --self-test [--cpu]
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]
V3_RUN = ROOT.parents[1] / "outputs" / "met_seg" / "v3_combined_070mm"
EA_FILE = ROOT.parents[1] / "outputs" / "met_seg" / "diagnostics_v4" / "extra_axial_train.json"


def parse():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--z", type=float, default=1.0)
    parser.add_argument("--slices", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--eval-epochs", type=int, nargs="+")
    parser.add_argument("--init", choices=("anatomy", "v3"), default="anatomy")
    parser.add_argument("--v3-epoch", type=int, default=6, help="with --init v3")
    parser.add_argument("--ea-repeat", type=int, default=1, help="extra-axial training scans appear K times per epoch")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--office-duty", type=float, default=0.3)
    parser.add_argument("--office-hours", type=int, nargs=2, default=(8, 18), metavar=("START", "END"))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="with --self-test: run on CPU")
    parser.add_argument("--load-workers", type=int, default=4)
    parser.add_argument("--eval-workers", type=int, default=2)
    args = parser.parse_args()
    if args.slices < 3 or args.slices % 2 == 0:
        parser.error("--slices must be odd and >= 3")
    args.eval_epochs = tuple(sorted(set(args.eval_epochs or (args.epochs,))))
    if args.eval_epochs[-1] != args.epochs or args.eval_epochs[0] < 1:
        parser.error("--eval-epochs must lie in 1..EPOCHS and include EPOCHS")
    if args.output is None:
        args.output = V3_RUN.parent / (f"v4_z{round(args.z * 100):03d}_s{args.slices}_e{args.epochs}_{args.init}"
                                       + (f"_ea{args.ea_repeat}" if args.ea_repeat > 1 else ""))
    if args.ea_repeat < 1:
        parser.error("--ea-repeat must be >= 1")
    return args


def configure(args):
    """Set the constants before retrain_v2_finetuned / retrain_v3_combined bind them at import time."""
    import ucsd_bmets_metseg as base
    base.RADIUS = args.slices // 2
    base.SLICES = args.slices
    import retrain_v2_finetuned as v2
    assert v2.SLICES == args.slices and v2.RADIUS == args.slices // 2, "retrain_v2_finetuned was imported too early"
    v2.SPACING = (v2.SPACING[0], v2.SPACING[1], float(args.z))
    v2.EPOCHS = args.epochs
    v2.EVAL_EPOCHS = args.eval_epochs
    import retrain_v3_combined as v3
    assert v3.CHANNELS == len(v3.MODALITIES) * args.slices
    assert v3.SPACING_ZXY == (float(args.z), v2.SPACING[0], v2.SPACING[1])
    return v2, v3


def remap_stem(stem, modalities, old_slices, new_slices):
    """(out, modalities*old_slices, k, k) -> (out, modalities*new_slices, k, k), old kernels on the central slices."""
    import torch
    if stem.shape[1] != modalities * old_slices:
        raise ValueError(f"stem has {stem.shape[1]} input channels, expected {modalities} x {old_slices}")
    out = torch.zeros((stem.shape[0], modalities * new_slices, *stem.shape[2:]), dtype=stem.dtype)
    offset = (new_slices - old_slices) // 2
    for m in range(modalities):
        out[:, m * new_slices + offset: m * new_slices + offset + old_slices] = stem[:, m * old_slices:(m + 1) * old_slices]
    return out


def install_v4(args, v2, v3, device):
    import torch
    from finetune_from_anatomy import binary_state_from_anatomy
    from gpu_throttle import DutyController, install_duty
    from verify_hrnet_w32 import sha256

    run_cfg = json.loads((V3_RUN / "run_config.json").read_text(encoding="utf-8"))
    anatomy = run_cfg["initialization"]["anatomy_pretrained_file"]
    v3.install(anatomy, "original", "none", device)
    v3_ckpt = V3_RUN / f"epoch_{args.v3_epoch:02d}" / "checkpoint.pth"

    def initial_state():
        if args.init == "anatomy":
            state = binary_state_from_anatomy(v3.STATE["anatomy_ckpt"], v3.STATE["head"])
            mr = remap_stem(state["stem.0.weight"], len(v3.MODEL_ORDER), 5, args.slices)
            stem = torch.zeros((mr.shape[0], v3.CHANNELS, *mr.shape[2:]), dtype=mr.dtype)
            stem[:, : mr.shape[1]] = mr  # MR modalities come first (modality-major); TUBE/BLOB/PRIOR start at zero
        else:
            state = torch.load(v3_ckpt, map_location="cpu", weights_only=True)["state_dict"]
            stem = remap_stem(state["stem.0.weight"], len(v3.MODALITIES), 5, args.slices)
        state["stem.0.weight"] = stem
        return state

    v3.initial_state = initial_state  # v3.create_model_and_opt looks it up at call time
    controller = DutyController(args.office_duty, *args.office_hours)

    def create_model_and_opt(device, total_steps, warmup_steps):
        model, optimizer, scheduler, layers, source_sha, initial_sha = v3.create_model_and_opt(device, total_steps,
                                                                                               warmup_steps)
        if device.type == "cuda":
            install_duty(model, optimizer, controller)
        if args.init == "v3":
            source_sha = sha256(v3_ckpt)
        return model, optimizer, scheduler, layers, source_sha, initial_sha

    def build_config(device, source_sha, initial_sha, train, validation):
        cfg = v3.build_config(device, source_sha, initial_sha, train, validation)
        if args.init == "v3":
            cfg["initialization"] = {"v3_checkpoint_file": str(v3_ckpt.resolve()), "v3_checkpoint_sha256": source_sha,
                                     "shared_effective_state_sha256": initial_sha}
        cfg["v4"] = {
            "working_spacing_mm": list(v2.SPACING), "slices": args.slices, "channels": v3.CHANNELS,
            "epochs": args.epochs, "eval_epochs": list(args.eval_epochs), "init": args.init,
            "stem_init": "5-slice kernels on the central slices of each channel, other kernels zero",
            "gpu_limiter": "sleeps only (gpu_throttle.DutyController); computation unchanged",
            "extra_axial_oversampling": {
                "repeat_per_epoch": args.ea_repeat, "scans": sorted(args.ea_ids),
                "rule": "stratified_analysis.py rule on training labels only (>= 90% of label-3 voxels within 3 mm of "
                        "the brain-mask surface and no label 2)",
                "source": str(EA_FILE), "source_sha256": sha256(EA_FILE),
                "visits_per_epoch": len(train),
            },
        }
        for name in ("retrain_v4.py", "gpu_throttle.py"):
            cfg["code_sha256"][name] = sha256(ROOT / name)
        return cfg

    v2.create_model_and_opt = create_model_and_opt
    v2.build_config = build_config


def extra_axial_training_scans(train):
    data = json.loads(EA_FILE.read_text(encoding="utf-8"))
    if not data["report"]["validation_matches_stratified_v1"]:
        raise ValueError(f"{EA_FILE}: rule does not reproduce stratified_v1 on validation")
    ids = {r["exam_id"] for r in data["scans"] if r["partition"] == "train" and r["extra_axial"]}
    train_ids = {c.exam_id for c in train}
    if not ids <= train_ids or len({r["exam_id"] for r in data["scans"] if r["partition"] == "train"}) != len(train_ids):
        raise ValueError(f"{EA_FILE}: training scans do not match the protocol split")
    return ids


def main():
    args = parse()
    v2, v3 = configure(args)
    import torch
    gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("RTX 4090 not visible")
    device = torch.device("cpu") if args.self_test and args.cpu else torch.device("cuda", gpu)
    install_v4(args, v2, v3, device)
    train, validation = v2.protocol_cases()
    v3.build_lookups(train, validation)  # previous-visit lookup from the unique visit lists
    args.ea_ids = extra_axial_training_scans(train)
    if args.ea_repeat > 1:  # the V2 training loop takes its list from protocol_cases(); repeats are appended in order
        oversampled = [*train, *[c for c in train if c.exam_id in args.ea_ids] * (args.ea_repeat - 1)]
        v2.protocol_cases = lambda: (oversampled, validation)
        print(f"extra-axial oversampling: {len(args.ea_ids)} scans x{args.ea_repeat} -> {len(oversampled)} "
              f"training visits per epoch", flush=True)
    if args.self_test:
        torch.set_num_threads(4)
        print(json.dumps({"z": args.z, "slices": args.slices, "channels": v3.CHANNELS, "init": args.init,
                          "spacing_zxy": v3.SPACING_ZXY}), flush=True)
        v3.self_test(train, validation, device)
        return
    sys.argv = [str(ROOT / "retrain_v2_finetuned.py"), "--output", str(args.output),
                "--load-workers", str(args.load_workers), "--eval-workers", str(args.eval_workers)]
    v2.main()


if __name__ == "__main__":
    main()

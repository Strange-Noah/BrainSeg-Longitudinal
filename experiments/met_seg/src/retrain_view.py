"""Met-Seg V4 multi-view (2026-12-01): the V4 recipe (retrain_v4.py, unchanged) trained on coronal or sagittal
2.5D windows instead of axial ones, for a three-view ensemble with the axial V4 model.

Everything is built on the axial working grid exactly as in V4 (images, Hessian tube/blob, previous visit, labels,
ET centres, V2 and vessel/dural hard negatives), then the volume is transposed so that the first spatial axis -- the
axis the V2 pipeline slides its 2.5D window along -- is the chosen view's slice axis. Predictions are transposed back
to the axial working grid before the unchanged resampling to native T1c and export. No hashed file is edited.

Working grid (Z, X, Y) is LPS: Z inferior->superior, X right->left, Y anterior->posterior.
    axial     slices along Z, in-plane (X, Y)    transpose (0, 1, 2)
    coronal   slices along Y, in-plane (Z, X)    transpose (2, 0, 1)
    sagittal  slices along X, in-plane (Z, Y)    transpose (1, 0, 2)
Use an isotropic grid for the non-axial views (--z 0.7, in-plane is 0.70 mm) so every view sees square pixels.

Usage (all retrain_v4.py options are accepted):
    python retrain_view.py --view coronal --z 0.7 --epochs 10 --eval-epochs 4 6 8 10 --ea-repeat 3
    python retrain_view.py --view coronal --z 0.7 --ea-repeat 3 --view-self-test [--cpu]
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

import retrain_v4 as v4  # noqa: E402

PERMS = {"axial": (0, 1, 2), "coronal": (2, 0, 1), "sagittal": (1, 0, 2)}


def split_argv():
    """Take --view / --view-self-test out of sys.argv; the rest goes to retrain_v4.parse()."""
    argv, view, self_test, explicit_output = [sys.argv[0]], None, False, False
    it = iter(sys.argv[1:])
    for a in it:
        if a == "--view":
            view = next(it)
        elif a.startswith("--view="):
            view = a.split("=", 1)[1]
        elif a == "--view-self-test":
            self_test = True
        else:
            explicit_output |= a == "--output" or a.startswith("--output=")
            argv.append(a)
    if view not in PERMS:
        raise SystemExit(f"--view must be one of {sorted(PERMS)}")
    sys.argv = argv
    return view, self_test, explicit_output


def install_view(view, v2):
    import numpy as np
    import torch

    perm = PERMS[view]
    inverse = tuple(int(i) for i in np.argsort(perm))
    load = v2.load_volume_v2  # the V3 loader installed by retrain_v4.install_v4

    def load_view(case):
        volume = load(case)
        volume.images = np.ascontiguousarray(volume.images.transpose(0, *(p + 1 for p in perm)))
        if volume.target is not None:
            volume.target = np.ascontiguousarray(volume.target.transpose(perm))
        if volume.lesion_coords:
            volume.lesion_coords = [np.ascontiguousarray(c[:, perm]) for c in volume.lesion_coords]
        for name in ("hard_neg_coords", "vessel_dural_coords"):
            coords = getattr(volume, name, None)
            if coords is not None:
                setattr(volume, name, np.ascontiguousarray(coords[:, perm]))
        volume.view = view
        return volume

    @torch.inference_mode()
    def predict_view(volume, model, device, autocast_dtype, threshold, use_tta=False):
        """retrain_v2_finetuned.predict_original_v2 with the view transposed back before resampling."""
        if getattr(volume, "view", None) != view:
            raise ValueError(f"{volume.case.exam_id}: volume was not loaded for the {view} view")
        images = torch.from_numpy(volume.images).to(device)
        depth, width, height = images.shape[1:]
        inputs = torch.nn.functional.pad(images, (0, -height % 16, 0, -width % 16, v2.RADIUS, v2.RADIUS))
        windows = inputs.unfold(1, v2.SLICES, 1).permute(1, 0, 4, 2, 3)
        w, h = inputs.shape[-2:]
        batch_size = min(16, max(1, (12 * 176 * 176) // (w * h)))
        result = torch.empty((depth, width, height), dtype=torch.bool, device=device)
        logit_cutoff = float(np.log(threshold / (1.0 - threshold)))
        for start in range(0, depth, batch_size):
            end = min(start + batch_size, depth)
            x = windows[start:end].reshape(end - start, -1, w, h).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=autocast_dtype):
                logits = model(x).float()
                if use_tta:
                    l1 = torch.flip(model(torch.flip(x, [-1])).float(), [-1])
                    l2 = torch.flip(model(torch.flip(x, [-2])).float(), [-2])
                    l3 = torch.flip(model(torch.flip(x, [-2, -1])).float(), [-2, -1])
                    logits = 0.25 * (logits + l1 + l2 + l3)
            if logits.shape != (end - start, 1, w, h) or not torch.isfinite(logits).all().item():
                raise ValueError(f"{volume.case.exam_id}: invalid logits on slices {start}:{end}")
            result[start:end] = logits[:, 0, :width, :height] >= logit_cutoff
        axial = result.cpu().numpy().astype(np.uint8).transpose(inverse)  # (Z, X, Y) working grid
        interim = np.moveaxis(axial, 0, -1)
        return v2.resample_xyz(interim, volume.working_affine, volume.reference.shape,
                               volume.reference.affine, order=0), depth

    v2.load_volume_v2 = load_view
    v2.predict_original_v2 = predict_view
    config = v2.build_config

    def build_config(device, source_sha, initial_sha, train, validation):
        cfg = config(device, source_sha, initial_sha, train, validation)
        cfg["view"] = {"view": view, "transpose_from_axial_zxy": list(perm),
                       "note": "volume built on the axial working grid, transposed so the 2.5D window slides along "
                               "the view's slice axis; predictions transposed back before resampling to native"}
        from verify_hrnet_w32 import sha256
        cfg["code_sha256"]["retrain_view.py"] = sha256(ROOT / "retrain_view.py")
        return cfg

    v2.build_config = build_config
    return load_view, predict_view


def view_self_test(view, args, v2, v3, device, train, validation, load_view, predict_view):
    """Transpose consistency + patch sampling + one forward/backward + exact round trip of the prediction path."""
    from time import perf_counter
    import numpy as np
    import torch

    perm = PERMS[view]
    case = next(c for c in train if c.exam_id == "<train-exam-4>")
    started = perf_counter()
    axial = v3.load_volume_v3(case)
    t_axial = perf_counter() - started
    vol = load_view(case)
    assert vol.images.shape == (axial.images.shape[0], *(axial.images.shape[1:][p] for p in perm))
    assert np.array_equal(vol.images, axial.images.transpose(0, *(p + 1 for p in perm)))
    assert np.array_equal(vol.target, axial.target.transpose(perm))
    for c in vol.lesion_coords:
        assert vol.target[tuple(c.T)].all(), "lesion centres do not land on the target"
    for name in ("hard_neg_coords", "vessel_dural_coords"):
        a, b = getattr(axial, name), getattr(vol, name)
        assert (a is None) == (b is None)
        if b is not None:
            assert (b < np.array(vol.target.shape)).all() and np.array_equal(b, a[:, perm])
            assert not vol.target[tuple(b.T)].any(), f"{name} land on the target"
    x, y = v2.sample_training_patches_v2(vol, v2.PATCHES, np.random.default_rng(0))
    assert x.shape == (v2.PATCHES, v3.CHANNELS, v2.CROP, v2.CROP) and y.shape == (v2.PATCHES, 1, v2.CROP, v2.CROP)

    # one optimisation step's forward/backward on 2 patches with the real initial state
    model, optimizer, scheduler, layers, _, _ = v2.create_model_and_opt(device, 10, 1)
    xb = torch.from_numpy(x[:2]).to(device, memory_format=torch.channels_last)
    yb = torch.from_numpy(y[:2]).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(xb)
    loss = v2.SymmetricBatchDiceLoss(smooth=1.0)(logits.float(), yb) + torch.nn.BCEWithLogitsLoss()(logits.float(), yb)
    loss.backward()

    # prediction round trip: a point-wise "model" must give the same native mask from every view
    centre = v3.MODALITIES.index("T1c") * v2.SLICES + v2.RADIUS

    class Pointwise(torch.nn.Module):
        def forward(self, x):
            return x[:, centre:centre + 1] - 1.5

    val_case = next(c for c in validation if c.exam_id.endswith("_02"))
    vol_val = load_view(val_case)
    assert vol_val.target is None
    view_mask, depth = predict_view(vol_val, Pointwise(), device, torch.bfloat16, 0.5)
    ax_val = v3.load_volume_v3(val_case)
    ax_val.view = "axial"
    axial_mask, _ = v2._ORIGINAL_PREDICT(ax_val, Pointwise(), device, torch.bfloat16, 0.5)
    report = {
        "view_self_test": "passed", "view": view, "z_mm": args.z, "spacing_zxy": list(v3.SPACING_ZXY),
        "train_exam": case.exam_id, "axial_shape": list(axial.images.shape), "view_shape": list(vol.images.shape),
        "load_seconds_axial_v3": round(t_axial, 1), "lesions": len(vol.lesion_coords),
        "patch_positive_fraction": float((y.reshape(len(y), -1).max(1) > 0).mean()),
        "loss": round(loss.item(), 4),
        "stem_grad_nonzero": bool(model.stem[0].weight.grad.abs().sum().item() > 0),
        "validation_exam": val_case.exam_id, "view_slices_predicted": depth,
        "roundtrip_native_voxels": int(view_mask.sum()),
        "roundtrip_identical_to_axial": bool(np.array_equal(view_mask, axial_mask)),
    }
    print(json.dumps(report, indent=2), flush=True)
    if not report["roundtrip_identical_to_axial"] or not report["roundtrip_native_voxels"]:
        raise SystemExit("round trip FAILED")


def main():
    view, self_test, explicit_output = split_argv()
    args = v4.parse()
    if not explicit_output:
        args.output = args.output.with_name(f"{args.output.name}_{view}")
    v2, v3 = v4.configure(args)
    v2._ORIGINAL_PREDICT = v2.predict_original_v2
    import torch
    if self_test and args.cpu:  # no CUDA context at all, so a running training keeps its GPU memory
        device = torch.device("cpu")
    else:
        gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
        if gpu is None:
            raise RuntimeError("RTX 4090 not visible")
        device = torch.device("cuda", gpu)
    v4.install_v4(args, v2, v3, device)
    load_view, predict_view = install_view(view, v2)
    train, validation = v2.protocol_cases()
    v3.build_lookups(train, validation)
    args.ea_ids = v4.extra_axial_training_scans(train)
    if args.ea_repeat > 1:
        oversampled = [*train, *[c for c in train if c.exam_id in args.ea_ids] * (args.ea_repeat - 1)]
        v2.protocol_cases = lambda: (oversampled, validation)
        print(f"extra-axial oversampling: {len(args.ea_ids)} scans x{args.ea_repeat} -> {len(oversampled)} "
              f"training visits per epoch", flush=True)
    print(f"view {view}: output {args.output}", flush=True)
    if self_test:
        torch.set_num_threads(4)
        view_self_test(view, args, v2, v3, device, train, validation, load_view, predict_view)
        return
    train_main(args.output.resolve(), v2, device, args.load_workers, args.eval_workers)


def train_main(out, v2, device, load_workers, eval_workers):
    """retrain_v2_finetuned.main() without its final TTA4 re-evaluation of the best epoch: the TTA4 logits of the
    chosen epochs are computed once by ensemble_views.py infer (same 4-way flip TTA), which saves ~1.5 h per view.
    Training, schedule, recovery, checkpoints and the plain validation epochs are exactly as in v2.main()."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    torch.set_num_threads(4)
    torch.manual_seed(v2.SEED)
    train, validation = v2.protocol_cases()
    out.mkdir(parents=True, exist_ok=True)
    total_steps = v2.EPOCHS * len(train) * v2.BATCHES_PER_VISIT
    warmup_steps = int(0.5 * len(train) * v2.BATCHES_PER_VISIT)
    model, optimizer, scheduler, layers, source_sha, initial_sha = v2.create_model_and_opt(device, total_steps,
                                                                                         warmup_steps)
    cfg = v2.build_config(device, source_sha, initial_sha, train, validation)
    cfg["training"]["final_tta4_evaluation"] = "not run in training; TTA4 logits from ensemble_views.py infer"
    cfg_path = out / "run_config.json"
    if cfg_path.is_file():
        if json.loads(cfg_path.read_text(encoding="utf-8")) != cfg:
            raise ValueError("Existing directory has different run_config.json")
    else:
        v2.atomic_json(cfg_path, cfg)
    cfg_sha = v2.sha256(cfg_path)
    start_epoch, start_visit, steps, epochs = 1, 0, [], []
    rec_path = out / "recovery.pth"
    if rec_path.is_file():
        rec = torch.load(rec_path, map_location="cpu", weights_only=True)
        if rec["config_sha256"] != cfg_sha:
            raise ValueError("Recovery config mismatch")
        model.load_state_dict(rec["state_dict"], strict=True)
        optimizer.load_state_dict(rec["optimizer"])
        scheduler.load_state_dict(rec["scheduler"])
        start_epoch, start_visit, steps, epochs = rec["epoch"], rec["completed_visits"], rec["steps"], rec["epoch_summaries"]
    checks, results = {}, []
    with ThreadPoolExecutor(max_workers=eval_workers) as executor:
        for epoch in range(start_epoch, v2.EPOCHS + 1):
            visit = start_visit if epoch == start_epoch else 0
            v2.train_epoch(model, optimizer, scheduler, layers, train, device, load_workers,
                           epoch, visit, steps, epochs, out, cfg_sha)
            torch.cuda.empty_cache()
            if epoch in v2.EVAL_EPOCHS:
                checks[epoch], _ = v2.evaluate_epoch_v2(model, validation, out, epoch, cfg, cfg_sha, executor, device,
                                                        load_workers, use_tta=False)
        for epoch in v2.EVAL_EPOCHS:
            if epoch not in checks:
                checks[epoch] = v2.TeamEvaluation(executor, {"v2": out / f"epoch_{epoch:02d}"}, validation)
            report = checks[epoch].finish()["v2"]
            v2.validate_report(report, validation)
            macro = report["patient_macro"]
            results.append({"epoch": epoch, "tta4": False, **{k: macro[k] for k in v2.METRICS},
                            "matched_lesions": sum(v["matched_lesions"] for v in report["visits"]),
                            "truth_lesions": sum(v["truth_lesions"] for v in report["visits"]),
                            "checkpoint_sha256": v2.sha256(out / f"epoch_{epoch:02d}" / "checkpoint.pth")})
    summary = {"status": "complete", "run_id": out.name, "config_sha256": cfg_sha, "results": results,
               "note": "plain validation only; TTA4 via ensemble_views.py infer"}
    v2.atomic_json(out / "summary.json", summary)
    v2.write_csv(out / "comparison.csv", results)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

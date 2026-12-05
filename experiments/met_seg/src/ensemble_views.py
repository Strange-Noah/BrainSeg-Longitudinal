"""Multi-model / multi-view ensemble on the native T1c grid (2026-12-01; V4 axial + coronal + sagittal, optionally V3).

Every member has its own working grid (V4 axial 1.0 mm, the views 0.7 mm iso, view-transposed), so members are
combined on the native T1c grid, where the exporter and the evaluator work:

  infer   GPU, one process per member (module constants depend on the run). For each validation visit and each
          requested epoch: 4-way flip TTA logits on the member's own grid (tune_postprocess.infer_logits), transposed
          back to the axial working grid, mapped to native T1c with the exporter's nearest-neighbour map, stored where
          p >= FLOOR_P (default 0.01). Also the member's epoch ensemble (mean logit, as V3's v3ens46).
          Check: plain logits at 0.5 must reproduce the masks the training run saved for that epoch, voxel for voxel
          (validates the whole view / grid path against the run's own export).
          Output: outputs/met_seg/ensemble_v1/<member>/visits/<exam>.npz, infer_meta.json, infer_checks.json
  sweep   CPU. Sources = every non-empty subset of the members, combined by the mean probability (a member's
          missing values, p < its floor, count as floor/2). Each source is stored as logits with floor 0.2 and
          scored with tune_postprocess.score_visit over the same grid as V3 (low x high x min size). Reports per
          source and over all sources: in-sample best and repeated 2-fold patient cross-tuning (the honest number).
          Member "v3" reads the existing V3 postprocess_v1 logits (key v3ens46_tta4, floor 0.2); the v3-only source
          must reproduce V3's in-sample best (0.5513) exactly.
  export  official masks + evaluator (HD95 included) for one SOURCE:LOW:HIGH:MINMM3.

Usage:
  python ensemble_views.py infer --member v4 --run outputs/met_seg/v4_z100_s5_e10_anatomy_ea3 --epochs 8 10
  python ensemble_views.py infer --member cor --run outputs/met_seg/v4_z070_s5_e10_anatomy_ea3_coronal --epochs 8 10
  python ensemble_views.py infer --member v5acor --run outputs/met_seg/v5a_z070_s5_e6_anatomy_triview --epochs 4 6 --view coronal
  python ensemble_views.py sweep --members v3 v4 cor sag [--name NAME] [--workers 6] [--repeats 50]
  python ensemble_views.py export --name NAME --config v4+cor+sag:0.3:0.99:15
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

import tune_postprocess as tp  # noqa: E402  (sets up .deps / team paths)
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

ENS = tp.RUNS / "ensemble_v1"
FLOOR_P = 0.01
V3_MEMBER = {"folder": tp.V3_DIR / "postprocess_v1" / "visits", "key": "v3ens46_tta4", "floor": tp.FLOOR_P}


# ============================================================================ infer

def run_settings(run):
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    spacing = cfg["preprocessing"]["working_spacing_mm"]
    return {"z": float(spacing[2]), "slices": int(cfg.get("v4", {}).get("slices", 5)),
            "view": cfg.get("view", {}).get("view", "axial"), "anatomy": cfg["initialization"].get(
                "anatomy_pretrained_file"), "config": cfg}


def infer(args):
    import torch
    import retrain_v4 as v4
    import retrain_view as rv
    from verify_hrnet_w32 import sha256

    run = args.run.resolve()
    s = run_settings(run)
    trained_view = s["view"]
    if args.view:  # shared-weight tri-view runs (V5-a/b): apply the one network along another view
        s["view"] = args.view
    v2, v3 = v4.configure(SimpleNamespace(z=s["z"], slices=s["slices"], epochs=max(args.epochs),
                                          eval_epochs=tuple(sorted(set(args.epochs)))))
    if args.cpu:
        device = torch.device("cpu")
    else:
        gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
        if gpu is None:
            raise RuntimeError("RTX 4090 not visible")
        device = torch.device("cuda", gpu)
    anatomy = s["anatomy"] or json.loads((tp.V3_DIR / "run_config.json").read_text(encoding="utf-8"))[
        "initialization"]["anatomy_pretrained_file"]
    v3.install(anatomy, "original", "none", device)  # validation: prior mask channel zero, as in training-run export
    perm = rv.PERMS[s["view"]]
    inverse = tuple(int(i) for i in np.argsort(perm))
    if s["view"] != "axial":
        rv.install_view(s["view"], v2)
    train, validation = v2.protocol_cases()
    v3.build_lookups(train, validation)

    models, shas = {}, {}
    for epoch in args.epochs:
        path = run / f"epoch_{epoch:02d}" / "checkpoint.pth"
        model = v3.build_v3_model()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"], strict=True)
        model.deep_supervision = False
        models[f"{args.member}e{epoch}"] = (model.to(device, memory_format=torch.channels_last).eval(), None)
        shas[f"{args.member}e{epoch}"] = sha256(path)
    if device.type == "cuda":
        from gpu_throttle import DutyController
        controller = DutyController(1.0, 8, 18)  # duty from outputs/met_seg/gpu_duty.txt if present, else full speed
        for model, _ in models.values():
            model.register_forward_hook(lambda *_: controller.pace())

    out = ENS / args.member
    visits = out / "visits"
    visits.mkdir(parents=True, exist_ok=True)
    meta = {"member": args.member, "run": str(run), "view": s["view"], "working_z_mm": s["z"], "slices": s["slices"],
            "epochs": list(args.epochs), "checkpoints_sha256": shas, "floor_probability": FLOOR_P,
            "run_config_sha256": sha256(run / "run_config.json"), "prior_mask": "none",
            "ensemble_sha256": sha256(Path(__file__))}
    if args.split == "train":  # key only on training-split members, so older validation metas still match
        meta["split"] = "train"
    meta_path = out / "infer_meta.json"
    if meta_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "ensemble_sha256"} != {k: v for k, v in meta.items()
                                                                          if k != "ensemble_sha256"}:
            raise ValueError(f"{meta_path} was written for other checkpoints/settings; use another --member name")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    split = train if args.split == "train" else validation
    cases = split[: args.limit] if args.limit else split
    todo = [c for c in cases if not (visits / f"{c.exam_id}.npz").is_file()]
    check_epochs = [e for e in args.epochs if (run / f"epoch_{e:02d}" / "predictions").is_dir()
                    and s["view"] == trained_view and args.split == "validation"]  # saved masks: validation only
    checks_path = out / "infer_checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.is_file() else {}
    print(f"infer {args.member} ({s['view']}, z {s['z']} mm, {s['slices']} slices): {len(todo)} of {len(cases)} "
          f"visits to do; epochs {list(args.epochs)}; 0.5 checks against saved epochs {check_epochs}", flush=True)

    def store(volume, logits):
        case = volume.case
        axial = {k: v.transpose(inverse) for k, v in logits.items()}  # view grid -> axial working grid (Z, X, Y)
        shape_zxy = next(iter(axial.values())).shape
        index = np.arange(1, int(np.prod(shape_zxy)) + 1, dtype=np.float64).reshape(shape_zxy)
        native = np.rint(tp.resample_xyz(np.moveaxis(index, 0, -1), volume.working_affine, volume.reference.shape,
                                         volume.reference.affine, order=0)).astype(np.int64)
        inside = np.flatnonzero(native)
        source = native.ravel()[inside] - 1
        floor = tp.cutoff(FLOOR_P)
        tta = [k for k in axial if k.endswith("_tta4")]
        if len(tta) > 1:
            axial[f"{args.member}ens_tta4"] = np.mean([axial[k] for k in tta], axis=0, dtype=np.float32)
        arrays, result = {}, {}
        for name, values in axial.items():
            v = values.ravel()[source]
            if name.endswith("_notta"):  # only for the reproduction check, not stored
                epoch = int(name[len(args.member) + 1:-6])
                if epoch in check_epochs:
                    saved = nib.load(run / f"epoch_{epoch:02d}" / "predictions" / case.exam_id / "seg.nii.gz")
                    ours = np.zeros(int(np.prod(native.shape)), dtype=bool)
                    ours[inside[v >= tp.cutoff(0.5)]] = True
                    result[epoch] = int(np.count_nonzero(ours != (np.asarray(saved.dataobj) > 0).ravel()))
                continue
            keep = v >= floor
            arrays[f"{name}__pos"] = inside[keep].astype(np.int32)
            arrays[f"{name}__val"] = v[keep].astype(np.float32)
        temp = visits / f".{case.exam_id}-{uuid4().hex[:8]}.npz"
        np.savez(temp, shape=np.array(native.shape), **arrays)
        temp.replace(visits / f"{case.exam_id}.npz")
        return case.exam_id, result

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        for done, volume in enumerate(v2.parallel_volumes_v2(todo, args.load_workers), 1):
            logits = tp.infer_logits(volume, models, device, tta_on=True)
            pending.append(pool.submit(store, volume, logits))
            del volume, logits
            while len(pending) > 2:
                exam, result = pending.pop(0).result()
                checks[exam] = result
            if done == 1 or done % 10 == 0 or done == len(todo):
                print(f"inferred {done}/{len(todo)} ({(perf_counter() - started) / 60:.1f} min)", flush=True)
                checks_path.write_text(json.dumps(checks, indent=1), encoding="utf-8")
        for future in pending:
            exam, result = future.result()
            checks[exam] = result
    checks_path.write_text(json.dumps(checks, indent=1), encoding="utf-8")
    bad = {e: c for e, c in checks.items() if any(c.values())}
    print(f"0.5 reproduction vs the run's saved masks: {len(checks) - len(bad)}/{len(checks)} visits identical",
          flush=True)
    for exam, c in list(bad.items())[:10]:
        print(f"  {exam}: differing voxels {c}", flush=True)


# ============================================================================ sweep

def member_source(name, key=None):
    if name == "v3" or (name.startswith("v3e") and not (ENS / name).is_dir()):  # existing V3 logits (v3e4, v3e6)
        return V3_MEMBER["folder"], key or (V3_MEMBER["key"] if name == "v3" else f"{name}_tta4"), V3_MEMBER["floor"]
    meta = json.loads((ENS / name / "infer_meta.json").read_text(encoding="utf-8"))
    default = f"{name}ens_tta4" if len(meta["epochs"]) > 1 else f"{name}e{meta['epochs'][0]}_tta4"
    return ENS / name / "visits", key or default, meta["floor_probability"]


def combine_visit(job):
    """Write the per-visit source file: every member subset as logit(mean probability), floor tune_postprocess.FLOOR_P."""
    exam, members, destination = job
    probs, shape = {}, None
    for name, (folder, key, floor) in members.items():
        with np.load(folder / f"{exam}.npz") as data:
            s = tuple(int(v) for v in data["shape"])
            if shape is not None and s != shape:
                raise ValueError(f"{exam}: member {name} has grid {s}, expected {shape}")
            shape = s
            p = np.full(int(np.prod(s)), floor / 2, dtype=np.float32)
            p[data[f"{key}__pos"]] = 1.0 / (1.0 + np.exp(-data[f"{key}__val"].astype(np.float64)))
            probs[name] = p
    names = list(members)
    arrays = {}
    floor = tp.cutoff(tp.FLOOR_P)
    for r in range(1, len(names) + 1):
        for subset in combinations(names, r):
            mean = np.mean([probs[n] for n in subset], axis=0)
            logit = np.log(np.clip(mean, 1e-7, 1 - 1e-7) / np.clip(1 - mean, 1e-7, None)).astype(np.float32)
            keep = np.flatnonzero(logit >= floor)
            tag = "+".join(subset)
            arrays[f"{tag}__pos"] = keep.astype(np.int32)
            arrays[f"{tag}__val"] = logit[keep]
    temp = destination / f".{exam}-{uuid4().hex[:8]}.npz"
    np.savez(temp, shape=np.array(shape), **arrays)
    temp.replace(destination / f"{exam}.npz")
    return exam


def parse_members(specs):
    members = {}
    for spec in specs:
        name, _, key = spec.partition(":")
        members[name] = member_source(name, key or None)
    return members


def sweep(args):
    members = parse_members(args.members)
    name = args.name or "_".join(members)
    out = ENS / f"sweep_{name}"
    visits = out / "visits"
    visits.mkdir(parents=True, exist_ok=True)
    _, validation = tp.protocol_cases()
    missing = {n: [c.exam_id for c in validation if not (f / f"{c.exam_id}.npz").is_file()]
               for n, (f, _, _) in members.items()}
    if any(missing.values()):
        raise SystemExit(f"members not inferred for every visit: { {n: len(m) for n, m in missing.items() if m} }")
    spec = {n: {"folder": str(f), "key": k, "floor": fl} for n, (f, k, fl) in members.items()}
    spec_path = out / "members.json"
    if spec_path.is_file() and json.loads(spec_path.read_text(encoding="utf-8")) != spec:
        raise SystemExit(f"{out} was built from other members; use --name")
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    started = perf_counter()
    todo = [(c.exam_id, members, visits) for c in validation if not (visits / f"{c.exam_id}.npz").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(combine_visit, todo, chunksize=2), 1):
            if done % 40 == 0 or done == len(todo):
                print(f"combined {done}/{len(todo)} ({(perf_counter() - started) / 60:.1f} min)", flush=True)
    with np.load(visits / f"{validation[0].exam_id}.npz") as sample:
        sources = sorted({k.split("__")[0] for k in sample.files if "__" in k}, key=lambda t: (t.count("+"), t))
    configs = tp.grid(sources)
    print(f"sweep {name}: {len(validation)} visits x {len(configs)} configurations ({len(sources)} sources)",
          flush=True)
    jobs = [(c.exam_id, str(c.verified_path("seg")), str(c.verified_path("T1c")), str(visits / f"{c.exam_id}.npz"),
             configs) for c in validation]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (exam, n_truth, scores) in enumerate(pool.map(tp.score_visit, jobs, chunksize=2), 1):
            results[exam] = (n_truth, scores)
            if done % 20 == 0 or done == len(jobs):
                print(f"scored {done}/{len(jobs)} visits ({(perf_counter() - started) / 60:.1f} min)", flush=True)

    exams = [c.exam_id for c in validation]
    patients = [c.patient_id for c in validation]
    order = sorted(set(patients))
    dice = np.stack([results[e][1][:, 0] for e in exams], axis=1)
    fp = np.stack([results[e][1][:, 1] for e in exams], axis=1)
    matched = np.stack([results[e][1][:, 2] for e in exams], axis=1)
    n_truth = np.array([results[e][0] for e in exams])
    dice_pp, fp_pp = tp.patient_matrix(dice, patients, order), tp.patient_matrix(fp, patients, order)
    sens = tp.sensitivity_macro(matched, n_truth, patients, order)
    np.savez_compressed(out / "sweep_matrices.npz", dice=dice, fp=fp, matched=matched, n_truth=n_truth,
                        exams=np.array(exams), patients=np.array(patients),
                        configs=np.array([":".join(map(str, c)) for c in configs]))

    def key(i):
        s, lo, hi, mn = configs[i]
        return f"{s}:{lo}:{hi}:{mn}"

    def row(i):
        return {"config": key(i), "dice": round(float(dice_pp[i].mean()), 4), "fp_per_scan": round(float(fp_pp[i].mean()), 2),
                "lesion_sensitivity": round(float(sens[i]), 4)}

    def family(cand):
        cand = np.array(cand)
        best = cand[np.lexsort((fp_pp[cand].mean(axis=1), -dice_pp[cand].mean(axis=1)))[0]]
        oof_d, oof_f, chosen = tp.cross_tune(dice_pp, fp_pp, cand, args.repeats, seed=2026)
        plain = [i for i in cand if configs[i][1] == configs[i][2] == 0.5 and configs[i][3] == 0]
        return {"candidates": int(len(cand)), "plain_0.5": row(plain[0]) if plain else None,
                "in_sample_best": row(best), "cross_tuned_dice_mean": round(float(oof_d.mean()), 4),
                "cross_tuned_dice_p05_p95": [round(float(v), 4) for v in np.percentile(oof_d, [5, 95])],
                "cross_tuned_fp_mean": round(float(oof_f.mean()), 2),
                "most_chosen": [(key(i), n) for i, n in chosen.most_common(5)]}

    report = {"members": spec, "visits": len(exams), "configurations": len(configs), "sources": {}}
    for source in sources:
        report["sources"][source] = family([i for i, c in enumerate(configs) if c[0] == source])
    report["all_sources"] = family(list(range(len(configs))))
    if "v3" in members and members["v3"][1] == V3_MEMBER["key"]:
        best = report["sources"]["v3"]["in_sample_best"]
        report["check_v3_reproduces_0.5513"] = {"in_sample_best": best,
                                                "ok": best["config"] == "v3:0.3:0.99:15" and best["dice"] == 0.5513}
    (out / "sweep_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{'source':28s} {'plain0.5':>8s} {'in-sample':>9s} {'cross-tuned [p5,p95]':>24s}  FP")
    for source, r in report["sources"].items():
        p = r["plain_0.5"]["dice"] if r["plain_0.5"] else float("nan")
        lo, hi = r["cross_tuned_dice_p05_p95"]
        print(f"{source:28s} {p:8.4f} {r['in_sample_best']['dice']:9.4f} {r['cross_tuned_dice_mean']:9.4f} "
              f"[{lo:.4f},{hi:.4f}]  {r['cross_tuned_fp_mean']:.2f}   best {r['in_sample_best']['config']}")
    r = report["all_sources"]
    print(f"{'ALL (source also tuned)':28s} {'':8s} {r['in_sample_best']['dice']:9.4f} {r['cross_tuned_dice_mean']:9.4f} "
          f"[{r['cross_tuned_dice_p05_p95'][0]:.4f},{r['cross_tuned_dice_p05_p95'][1]:.4f}]  "
          f"{r['cross_tuned_fp_mean']:.2f}   best {r['in_sample_best']['config']}")
    if "check_v3_reproduces_0.5513" in report:
        print(f"check v3 alone reproduces V3 best 0.5513: {report['check_v3_reproduces_0.5513']['ok']}")


# ============================================================================ export

def export_config(args):
    from verify_hrnet_w32 import sha256
    out = ENS / f"sweep_{args.name}"
    source, low, high, min_mm3 = args.config.rsplit(":", 3)
    low, high, min_mm3 = float(low), float(high), float(min_mm3)
    folder = out / f"export_{source.replace('+', '-')}_{low:g}_{high:g}_{min_mm3:g}"
    predictions = folder / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    _, validation = tp.protocol_cases()
    team_commit = json.loads((tp.V3_DIR / "run_config.json").read_text(encoding="utf-8"))["team_commit"]
    rows = []
    for done, case in enumerate(validation, 1):
        truth, reference = tp.load_truth(case)
        voxel_mm3 = abs(float(np.linalg.det(reference.affine[:3, :3])))
        data = np.load(out / "visits" / f"{case.exam_id}.npz")
        logits = np.full(reference.shape, -np.inf, dtype=np.float32)
        logits[np.unravel_index(data[f"{source}__pos"], reference.shape)] = data[f"{source}__val"]
        labels, n = ndimage.label(logits >= tp.cutoff(low), structure=tp.STRUCTURE)
        mask = np.zeros(reference.shape, dtype=np.uint8)
        if n:
            size = np.bincount(labels.ravel(), minlength=n + 1)[1:]
            peak = np.asarray(ndimage.maximum(logits, labels, np.arange(1, n + 1)), dtype=np.float32)
            keep = np.concatenate([[False], (peak >= tp.cutoff(high)) & (size * voxel_mm3 >= min_mm3)])
            mask = keep[labels].astype(np.uint8)
        destination = predictions / case.exam_id
        if not destination.is_dir():
            temp = predictions / f".{case.exam_id}-{uuid4().hex[:8]}"
            tp.export(mask, reference, temp, {
                "schema_version": 1, "run_id": f"ensemble_v1/sweep_{args.name}/{folder.name}",
                "patient_id": case.patient_id, "exam_id": case.exam_id,
                "split_sha256": tp.SPLIT_HASH, "manifest_sha256": tp.MANIFEST_HASH, "task": "enhancing",
                "git_sha": team_commit, "members": json.loads((out / "members.json").read_text(encoding="utf-8")),
                "model_version": f"ensemble_v1:{source}",
                "partition": "validation",
                "postprocess": {"source": source, "low_threshold": low, "high_threshold": high,
                                "min_component_mm3": min_mm3, "prior_mask": "none"},
                "input_sha256": {k: case.sha256_by_input[k] for k in tp.TEAM_ORDER},
            })
            temp.replace(destination)
        saved = np.asanyarray(nib.load(destination / "seg.nii.gz").dataobj) > 0
        if not np.array_equal(saved, mask > 0):
            raise ValueError(f"{case.exam_id}: an existing export differs from this configuration")
        rows.append({"patient_id": case.patient_id, "exam_id": case.exam_id, "geometry_warnings": [],
                     **tp.evaluate(saved, truth, reference.affine)})
        if done % 20 == 0 or done == len(validation):
            print(f"exported and scored {done}/{len(validation)}", flush=True)
    patients = tp.patient_aggregates(rows)
    macro = {m: float(np.mean([p[m] for p in patients if p[m] is not None]))
             for m in ("dice", "hd95_mm", "lesion_sensitivity", "false_positives", "absolute_volume_error_mm3")}
    (folder / "evaluation_parts").mkdir(exist_ok=True)
    (folder / "evaluation_parts" / "part_00.json").write_text(json.dumps(
        {"task": "enhancing", "visits": rows, "patients": patients, "patient_macro": macro}, indent=1), encoding="utf-8")
    (folder / "export_summary.json").write_text(json.dumps(
        {"config": args.config, "patient_macro": macro, "ensemble_sha256": sha256(Path(__file__))}, indent=2),
        encoding="utf-8")
    print(json.dumps(macro, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("infer")
    p.add_argument("--member", required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--epochs", type=int, nargs="+", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--load-workers", type=int, default=3)
    p.add_argument("--view", choices=("axial", "coronal", "sagittal"),
                   help="apply the run's network along this view (default: the run's own view)")
    p.add_argument("--cpu", action="store_true", help="smoke test only (CPU float32 differs slightly from GPU bf16)")
    p.add_argument("--split", choices=("validation", "train"), default="validation",
                   help="train: training visits (second-stage candidates; the models saw these, so expect overconfidence)")
    p = sub.add_parser("sweep")
    p.add_argument("--members", nargs="+", required=True, help="NAME or NAME:KEY; 'v3' = existing V3 logits")
    p.add_argument("--name")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--repeats", type=int, default=50)
    p = sub.add_parser("export")
    p.add_argument("--name", required=True)
    p.add_argument("--config", required=True)
    args = parser.parse_args()
    {"infer": infer, "sweep": sweep, "export": export_config}[args.command](args)


if __name__ == "__main__":
    main()

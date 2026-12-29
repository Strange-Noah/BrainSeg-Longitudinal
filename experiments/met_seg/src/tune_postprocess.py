"""Post-processing selection for V3, with V2 put through exactly the same procedure (no retraining).

Steps (each can be rerun; infer resumes per visit):

  infer   GPU, one pass over the 159 validation visits. Each visit is loaded once (V3 inputs; V2 uses
          the first 4 modalities, i.e. its own 20 channels). For every requested checkpoint it stores
          plain and 4-way axial-flip TTA logits, plus the mean TTA logit of the V3 epochs (ensemble),
          on the native T1c grid: every voxel whose logit >= logit(FLOOR_P). Native values come from
          the same nearest-neighbour map the exporter uses, so thresholding them is identical to
          thresholding on the working grid and resampling the mask.
          Check: each V3 epoch's plain logits at 0.5 must reproduce that epoch's saved masks.
  sweep   CPU. Grid: source x low threshold (sets the extent) x high threshold (a component is kept only
          if its peak reaches it; low == high is a plain threshold) x minimum component volume (mm3).
          Metrics follow research.evaluate exactly (26-connectivity, one-to-one matching, empty-vs-empty
          Dice = 1) except HD95, which is left to export. Reports:
            - the frozen final-V2 recipe (TTA4, threshold 0.95) applied unchanged;
            - in-sample best (optimistic: chosen and scored on the same visits);
            - repeated 2-fold patient cross-tuning (choose on half the patients, score on the other
              half, then swap), the honest estimate, for nested families of knobs.
          Checks: V2 epoch-6 TTA4 at 0.95 must reproduce the recorded final-V2 per-visit metrics, and
          V3 plain logits at 0.5 the evaluator outputs of the saved epochs.
  export  writes native masks for one configuration through research.evaluate.export and scores them
          with the official evaluator (HD95 included) into evaluation_parts/part_00.json, which
          compare_v2_v3.py (--v3 SUBDIR) and stratified_analysis.py (--version NAME=SUBDIR) read.

Usage:
  python tune_postprocess.py infer  [--v3-epochs 4 6] [--prior-mask none|gt] [--limit N]
  python tune_postprocess.py sweep  [--repeats 50] [--workers 6]
  python tune_postprocess.py export --config SOURCE:LOW:HIGH:MINMM3 --name NAME
"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
TEAM = PROJECT / "BrainTumour-CNNViT-Segmentation"
sys.path[:0] = [str(ROOT), str(ROOT / ".deps"), str(TEAM)]

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from research.evaluate import STRUCTURE, evaluate, export, patient_aggregates, target  # noqa: E402
from research.geometry import mask_geometry, require_mm, same_grid  # noqa: E402
from ucsd_bmets_metseg import MANIFEST_HASH, SPLIT_HASH, TEAM_ORDER, protocol_cases, resample_xyz  # noqa: E402

RUNS = PROJECT / "outputs" / "met_seg"
V2_DIR = RUNS / "v2_finetuned_070mm"
V3_DIR = RUNS / "v3_combined_070mm"
V2_CHECKPOINT = V2_DIR / "epoch_06" / "checkpoint.pth"
V2_SHA = "6d4d8b66e707271ff3081e6ab1768830e1ec9d9dd88eff267f4d602644d29877"
V2_RECORD = V2_DIR / "epoch_06_tta_sweep_high" / "tta_threshold_visits.csv"
EXTRA_AXIAL = RUNS / "stratified_v1" / "summary.json"
FLOOR_P = 0.2
LOWS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
HIGHS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99)
MIN_MM3 = (0, 3, 5, 10, 15, 20, 30)
FROZEN_THRESHOLD = 0.95


def cutoff(p):
    """Logit cut-off in float32, as torch compares float32 logits with a Python float."""
    return np.float32(np.log(p / (1.0 - p)))


def out_dir(prior_mask):
    return V3_DIR / ("postprocess_v1" if prior_mask == "none" else f"postprocess_v1_prior{prior_mask}")


# ============================================================================ infer

def native_map(volume):
    """For every native T1c voxel: 1 + flat index of the working-grid voxel the exporter samples (0 = outside)."""
    depth, width, height = volume.images.shape[1:]
    index = np.arange(1, depth * width * height + 1, dtype=np.float64).reshape(depth, width, height)
    native = resample_xyz(np.moveaxis(index, 0, -1), volume.working_affine, volume.reference.shape,
                          volume.reference.affine, order=0)
    return np.rint(native).astype(np.int64)


def infer_logits(volume, models, device, tta_on=True):
    import torch
    import retrain_v2_finetuned as v2
    with torch.inference_mode():
        images = torch.from_numpy(volume.images).to(device)
        depth, width, height = images.shape[1:]
        inputs = torch.nn.functional.pad(images, (0, -height % 16, 0, -width % 16, v2.RADIUS, v2.RADIUS))
        windows = inputs.unfold(1, v2.SLICES, 1).permute(1, 0, 4, 2, 3)
        w, h = inputs.shape[-2:]
        batch = min(16, max(1, (12 * 176 * 176) // (w * h)))  # same batching as predict_original_v2
        out = {}
        for name, (model, modalities) in models.items():
            plain = torch.empty((depth, width, height), dtype=torch.float32, device=device)
            tta_out = torch.empty_like(plain)
            for start in range(0, depth, batch):
                end = min(start + batch, depth)
                chunk = windows[start:end] if modalities is None else windows[start:end, :modalities]
                x = chunk.reshape(end - start, -1, w, h).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    l0 = model(x).float()
                    if tta_on:
                        l1 = torch.flip(model(torch.flip(x, [-1])).float(), [-1])
                        l2 = torch.flip(model(torch.flip(x, [-2])).float(), [-2])
                        l3 = torch.flip(model(torch.flip(x, [-2, -1])).float(), [-2, -1])
                        mean = 0.25 * (l0 + l1 + l2 + l3)
                    else:  # plain logits only (diagnostics; 5x fewer forward passes)
                        mean = l0
                if l0.shape != (end - start, 1, w, h) or not torch.isfinite(mean).all().item():
                    raise ValueError(f"{volume.case.exam_id} {name}: invalid logits on slices {start}:{end}")
                plain[start:end] = l0[:, 0, :width, :height]
                tta_out[start:end] = mean[:, 0, :width, :height]
            out[f"{name}_notta"] = plain.cpu().numpy()
            if tta_on:
                out[f"{name}_tta4"] = tta_out.cpu().numpy()
        v3_tta = [k for k in out if k.startswith("v3e") and k.endswith("_tta4")]
        if len(v3_tta) > 1:
            tag = "".join(k[3:-5] for k in v3_tta)
            out[f"v3ens{tag}_tta4"] = np.mean([out[k] for k in v3_tta], axis=0, dtype=np.float32)
    return out


def store_visit(volume, logits, destination, check_epochs):
    case = volume.case
    native = native_map(volume)
    inside = np.flatnonzero(native)
    source = native.ravel()[inside] - 1
    floor = cutoff(FLOOR_P)
    arrays, checks = {}, {}
    for name, values in logits.items():
        v = values.ravel()[source]
        keep = v >= floor
        arrays[f"{name}__pos"] = inside[keep].astype(np.int32)
        arrays[f"{name}__val"] = v[keep].astype(np.float32)
    for epoch in check_epochs:  # plain logits at 0.5 vs the mask the training run saved
        saved = nib.load(V3_DIR / f"epoch_{epoch:02d}" / "predictions" / case.exam_id / "seg.nii.gz")
        if not same_grid(saved, volume.reference):
            raise ValueError(f"{case.exam_id}: saved epoch {epoch} mask grid mismatch")
        ours = np.zeros(int(np.prod(native.shape)), dtype=bool)
        name = f"v3e{epoch}_notta"
        ours[arrays[f"{name}__pos"][arrays[f"{name}__val"] >= cutoff(0.5)]] = True
        checks[epoch] = int(np.count_nonzero(ours != (np.asarray(saved.dataobj) > 0).ravel()))
    temp = destination / f".{case.exam_id}-{uuid4().hex[:8]}.npz"
    np.savez(temp, shape=np.array(native.shape), **arrays)
    temp.replace(destination / f"{case.exam_id}.npz")
    return case.exam_id, checks


def infer(args):
    import torch
    import retrain_v3_combined as v3
    from verify_hrnet_w32 import build_hrnet_w32, sha256

    out = out_dir(args.prior_mask)
    if args.no_tta:  # diagnostics: plain logits only, kept apart from the TTA4 folders
        out = out.with_name(out.name + "_notta")
    visits = out / "visits"
    visits.mkdir(parents=True, exist_ok=True)
    gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("RTX 4090 not visible")
    device = torch.device("cuda", gpu)
    cfg = json.loads((V3_DIR / "run_config.json").read_text(encoding="utf-8"))
    v3.install(cfg["initialization"]["anatomy_pretrained_file"], "original", args.prior_mask, device)
    train, validation = v3.v2.protocol_cases()
    v3.build_lookups(train, validation)

    models, shas = {}, {}
    for epoch in args.v3_epochs:
        path = V3_DIR / f"epoch_{epoch:02d}" / "checkpoint.pth"
        model = v3.build_v3_model()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"], strict=True)
        model.deep_supervision = False
        models[f"v3e{epoch}"] = (model.to(device, memory_format=torch.channels_last).eval(), None)
        shas[f"v3e{epoch}"] = sha256(path)
    if not args.no_v2:
        if sha256(V2_CHECKPOINT) != V2_SHA:
            raise ValueError("V2 epoch-6 checkpoint differs from the frozen final-V2 record")
        model = build_hrnet_w32(attention_ratio=None)
        model.load_state_dict(torch.load(V2_CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"], strict=True)
        model.deep_supervision = False
        models["v2e6"] = (model.to(device, memory_format=torch.channels_last).eval(), len(TEAM_ORDER))
        shas["v2e6"] = V2_SHA

    if args.duty < 1:  # office-hours GPU limiter; does not change any computed value
        from gpu_throttle import Throttled
        models = {k: (Throttled(m, args.duty), mods) for k, (m, mods) in models.items()}
    meta = {"models": shas, "prior_mask": args.prior_mask, "floor_probability": FLOOR_P,
            "v3_config_sha256": sha256(V3_DIR / "run_config.json"), **({"tta": False} if args.no_tta else {})}
    meta_path = out / "infer_meta.json"
    if meta_path.is_file() and json.loads(meta_path.read_text(encoding="utf-8")) != meta:
        raise ValueError(f"{meta_path} was written with other models/settings; use a new output folder")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    cases = validation[: args.limit] if args.limit else validation
    todo = [c for c in cases if not (visits / f"{c.exam_id}.npz").is_file()]
    check_epochs = [e for e in args.v3_epochs if args.prior_mask == "none"
                    and (V3_DIR / f"epoch_{e:02d}" / "predictions").is_dir()]
    checks_path = out / "infer_checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.is_file() else {}
    print(f"infer: {len(todo)} of {len(cases)} visits to do; models {list(models)}; "
          f"0.5 checks against saved epochs {check_epochs}", flush=True)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = []
        for done, volume in enumerate(v3.v2.parallel_volumes_v2(todo, args.load_workers), 1):
            logits = infer_logits(volume, models, device, tta_on=not args.no_tta)
            pending.append(pool.submit(store_visit, volume, logits, visits, check_epochs))
            del volume, logits
            while len(pending) > 2:
                exam, result = pending.pop(0).result()
                checks[exam] = result
            if done == 1 or done % 10 == 0 or done == len(todo):
                print(f"inferred {done}/{len(todo)} ({(perf_counter() - started) / 60:.1f} min)", flush=True)
        for future in pending:
            exam, result = future.result()
            checks[exam] = result
    checks_path.write_text(json.dumps(checks, indent=1), encoding="utf-8")
    bad = {e: c for e, c in checks.items() if any(v for v in c.values())}
    print(f"0.5 reproduction: {len(checks) - len(bad)}/{len(checks)} visits identical voxel for voxel", flush=True)
    for exam, c in list(bad.items())[:10]:
        print(f"  {exam}: differing voxels {c}", flush=True)


# ============================================================================ sweep

def grid(sources):
    configs = []
    for source in sources:
        for high in HIGHS:
            for low in sorted({lo for lo in LOWS if lo <= high} | {high}):  # low == high: plain threshold
                for min_mm3 in MIN_MM3:
                    configs.append((source, low, high, min_mm3))
    return configs


def load_truth(case):
    reference = nib.load(case.verified_path("T1c"))
    require_mm(reference, f"{case.exam_id} T1c")
    seg = nib.load(case.verified_path("seg"))
    mask_geometry(seg, reference, case.exam_id)
    return target(np.asanyarray(seg.dataobj), "enhancing"), reference


def score_components(keep, size, inter, overlap, t_size, n_truth):
    """Dice, false positives and matched lesions for the kept components (evaluator rules, no HD95)."""
    p_size = int(size[keep].sum())
    dice = 2.0 * float(inter[keep].sum()) / (p_size + t_size) if p_size + t_size else 1.0
    kept = int(keep.sum())
    matched = 0
    if kept and n_truth and overlap.size:
        sub = overlap[:, keep]
        if sub.any():
            rows, cols = linear_sum_assignment(-sub.astype(int))
            matched = int(sub[rows, cols].sum())
    return dice, kept - matched, matched


def score_visit(job):
    exam, seg_path, ref_path, npz_path, configs = job
    reference = nib.load(ref_path)
    truth = target(np.asanyarray(nib.load(seg_path).dataobj), "enhancing")
    voxel_mm3 = abs(float(np.linalg.det(reference.affine[:3, :3])))
    data = np.load(npz_path)
    shape = tuple(int(v) for v in data["shape"])
    if shape != truth.shape:
        raise ValueError(f"{exam}: stored grid {shape} differs from truth {truth.shape}")
    sources = sorted({c[0] for c in configs})
    points = [np.argwhere(truth)] + [np.column_stack(np.unravel_index(data[f"{s}__pos"], shape)) for s in sources]
    points = np.concatenate([p for p in points if len(p)]) if any(len(p) for p in points) else np.zeros((0, 3), int)
    if len(points):
        lo = np.maximum(points.min(axis=0) - 1, 0)
        hi = np.minimum(points.max(axis=0) + 2, shape)
    else:
        lo, hi = np.zeros(3, int), np.ones(3, int)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    t = truth[box]
    t_size = int(truth.sum())
    t_labels, n_truth = ndimage.label(t, structure=STRUCTURE)

    groups = {}
    for index, (source, low, high, min_mm3) in enumerate(configs):
        groups.setdefault((source, low), []).append((index, high, min_mm3))
    result = np.zeros((len(configs), 3), dtype=np.float64)
    for (source, low), members in groups.items():
        logits = np.full(t.shape, -np.inf, dtype=np.float32)
        coords = np.unravel_index(data[f"{source}__pos"], shape)
        local = tuple(c - int(o) for c, o in zip(coords, lo))
        logits[local] = data[f"{source}__val"]
        labels, n = ndimage.label(logits >= cutoff(low), structure=STRUCTURE)
        if n:
            size = np.bincount(labels.ravel(), minlength=n + 1)[1:]
            peak = np.asarray(ndimage.maximum(logits, labels, np.arange(1, n + 1)), dtype=np.float32)
            inter = np.bincount(labels[t], minlength=n + 1)[1:]
            overlap = np.zeros((n_truth, n), dtype=bool)
            both = t & (labels > 0)
            overlap[t_labels[both] - 1, labels[both] - 1] = True
        else:
            size = peak = inter = np.zeros(0)
            overlap = np.zeros((n_truth, 0), dtype=bool)
        for index, high, min_mm3 in members:
            keep = (peak >= cutoff(high)) & (size * voxel_mm3 >= min_mm3) if n else np.zeros(0, bool)
            result[index] = score_components(keep, size, inter, overlap, t_size, n_truth)
    return exam, n_truth, result


def patient_matrix(values, patients, order):
    """Rows: configs; columns: patients (mean over each patient's visits)."""
    columns = []
    for patient in order:
        idx = [i for i, p in enumerate(patients) if p == patient]
        columns.append(values[:, idx].mean(axis=1))
    return np.stack(columns, axis=1)


def sensitivity_macro(matched, n_truth, patients, order):
    per_patient = []
    for patient in order:
        idx = [i for i, p in enumerate(patients) if p == patient and n_truth[i] > 0]
        if idx:
            per_patient.append((matched[:, idx] / n_truth[idx]).mean(axis=1))
    return np.mean(per_patient, axis=0)


def cross_tune(dice_pp, fp_pp, candidates, repeats, seed):
    """Repeated 2-fold patient cross-tuning. Returns per-repeat out-of-fold Dice/FP and chosen configs."""
    rng = np.random.default_rng(seed)
    n = dice_pp.shape[1]
    oof_dice, oof_fp, chosen = [], [], Counter()
    for _ in range(repeats):
        perm = rng.permutation(n)
        folds = (perm[: n // 2], perm[n // 2:])
        dice_out = np.empty(n)
        fp_out = np.empty(n)
        for tune, test in (folds, folds[::-1]):
            score = dice_pp[np.ix_(candidates, tune)].mean(axis=1)
            fps = fp_pp[np.ix_(candidates, tune)].mean(axis=1)
            best = candidates[np.lexsort((fps, -score))[0]]  # highest Dice, then fewest FP
            chosen[int(best)] += 1
            dice_out[test] = dice_pp[best, test]
            fp_out[test] = fp_pp[best, test]
        oof_dice.append(dice_out.mean())
        oof_fp.append(fp_out.mean())
    return np.array(oof_dice), np.array(oof_fp), chosen


def sweep(args):
    out = out_dir(args.prior_mask)
    meta = json.loads((out / "infer_meta.json").read_text(encoding="utf-8"))
    _, validation = protocol_cases()
    missing = [c.exam_id for c in validation if not (out / "visits" / f"{c.exam_id}.npz").is_file()]
    if missing and not args.allow_partial:
        raise SystemExit(f"{len(missing)} visits not inferred yet (e.g. {missing[:3]}); run infer first")
    cases = [c for c in validation if c.exam_id not in missing]
    with np.load(out / "visits" / f"{cases[0].exam_id}.npz") as sample:
        sources = sorted({k.split("__")[0] for k in sample.files if "__" in k})
    configs = grid(sources)
    print(f"sweep: {len(cases)} visits x {len(configs)} configurations ({len(sources)} sources)", flush=True)

    jobs = [(c.exam_id, str(c.verified_path("seg")), str(c.verified_path("T1c")),
             str(out / "visits" / f"{c.exam_id}.npz"), configs) for c in cases]
    started = perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (exam, n_truth, scores) in enumerate(pool.map(score_visit, jobs, chunksize=2), 1):
            results[exam] = (n_truth, scores)
            if done % 20 == 0 or done == len(jobs):
                print(f"scored {done}/{len(jobs)} visits ({(perf_counter() - started) / 60:.1f} min)", flush=True)

    exams = [c.exam_id for c in cases]
    patients = [c.patient_id for c in cases]
    order = sorted(set(patients))
    dice = np.stack([results[e][1][:, 0] for e in exams], axis=1)
    fp = np.stack([results[e][1][:, 1] for e in exams], axis=1)
    matched = np.stack([results[e][1][:, 2] for e in exams], axis=1)
    n_truth = np.array([results[e][0] for e in exams])
    dice_pp, fp_pp = patient_matrix(dice, patients, order), patient_matrix(fp, patients, order)
    sens = sensitivity_macro(matched, n_truth, patients, order)
    extra = set()
    if EXTRA_AXIAL.is_file():
        extra = {s["exam_id"] for s in json.loads(EXTRA_AXIAL.read_text(encoding="utf-8"))["meta"]["per_scan"]
                 if s["extra_axial"]}
    paren = [i for i, e in enumerate(exams) if e not in extra]
    paren_pp = patient_matrix(dice[:, paren], [patients[i] for i in paren], sorted({patients[i] for i in paren}))

    def row(i):
        s, lo, hi, mn = configs[i]
        return {"source": s, "low": lo, "high": hi, "min_mm3": mn, "dice": round(float(dice_pp[i].mean()), 4),
                "fp_per_scan": round(float(fp_pp[i].mean()), 2), "lesion_sensitivity": round(float(sens[i]), 4),
                "dice_parenchymal": round(float(paren_pp[i].mean()), 4)}

    def key(i):
        s, lo, hi, mn = configs[i]
        return f"{s}:{lo}:{hi}:{mn}"

    with (out / "sweep_table.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row(0)))
        writer.writeheader()
        writer.writerows(row(i) for i in range(len(configs)))

    # ---- checks
    report = {"visits": len(cases), "configurations": len(configs), "sources": sources,
              "prior_mask": meta["prior_mask"], "checks": {}}
    index = {key(i): i for i in range(len(configs))}
    if f"v2e6_tta4:{FROZEN_THRESHOLD}:{FROZEN_THRESHOLD}:0" in index and V2_RECORD.is_file():
        i = index[f"v2e6_tta4:{FROZEN_THRESHOLD}:{FROZEN_THRESHOLD}:0"]
        with V2_RECORD.open(encoding="utf-8", newline="") as stream:
            rec = {r["exam_id"]: r for r in csv.DictReader(stream)
                   if r["mode"] == "tta4" and float(r["threshold"]) == FROZEN_THRESHOLD}
        bad = [e for j, e in enumerate(exams) if not (np.isclose(dice[i, j], float(rec[e]["dice"]), atol=1e-9)
               and fp[i, j] == int(rec[e]["false_positives"]) and matched[i, j] == int(rec[e]["matched_lesions"]))]
        report["checks"]["v2_final_recipe_reproduced"] = {"visits_differing": bad, "ok": not bad}
    for source in sources:
        if source.startswith("v3e") and source.endswith("_notta") and meta["prior_mask"] == "none":
            epoch = int(source[3:-6])
            parts = V3_DIR / f"epoch_{epoch:02d}" / "evaluation_parts"
            saved = {v["exam_id"]: v for f in sorted(parts.glob("part_*.json"))
                     for v in json.loads(f.read_text(encoding="utf-8"))["visits"]}
            if len(saved) == 159:
                i = index[f"{source}:0.5:0.5:0"]
                bad = [e for j, e in enumerate(exams) if not (np.isclose(dice[i, j], saved[e]["dice"], atol=1e-9)
                       and fp[i, j] == saved[e]["false_positives"] and matched[i, j] == saved[e]["matched_lesions"])]
                report["checks"][f"{source}_at_0.5_matches_saved_epoch"] = {"visits_differing": bad, "ok": not bad}

    # ---- frozen recipe, in-sample best and cross-tuning, per model family and nested knob family
    frozen_v3 = args.frozen_source or best_epoch_source()

    def candidates(prefix, family):
        """Nested knob families; all but the last keep the frozen source (selected epoch, TTA4)."""
        base = "v2e6_tta4" if prefix == "v2" else frozen_v3
        out_ = []
        for i, (s, lo, hi, mn) in enumerate(configs):
            if not s.startswith(prefix):
                continue
            if family == "threshold" and not (s == base and lo == hi and mn == 0):
                continue
            if family == "threshold+min_size" and not (s == base and lo == hi):
                continue
            if family == "threshold+min_size+hysteresis" and s != base:
                continue
            out_.append(i)
        return np.array(out_)

    report["frozen_recipe"] = {}
    for name, source in (("v2", "v2e6_tta4"), ("v3", frozen_v3)):
        k = f"{source}:{FROZEN_THRESHOLD}:{FROZEN_THRESHOLD}:0"
        if k in index:
            report["frozen_recipe"][name] = row(index[k])
    families = ("threshold", "threshold+min_size", "threshold+min_size+hysteresis",
                "all (also epoch / ensemble / no-TTA)")
    report["families"] = {}
    for prefix, label in (("v2", "v2"), ("v3", "v3")):
        for family in families:
            cand = candidates(prefix, family)
            if not len(cand):
                continue
            best = cand[np.lexsort((fp_pp[cand].mean(axis=1), -dice_pp[cand].mean(axis=1)))[0]]
            oof_d, oof_f, chosen = cross_tune(dice_pp, fp_pp, cand, args.repeats, seed=2026)
            report["families"][f"{label} | {family}"] = {
                "candidates": int(len(cand)),
                "in_sample_best": {"config": key(best), **row(best)},
                "cross_tuned_dice_mean": round(float(oof_d.mean()), 4),
                "cross_tuned_dice_p05_p95": [round(float(v), 4) for v in np.percentile(oof_d, [5, 95])],
                "cross_tuned_fp_mean": round(float(oof_f.mean()), 2),
                "most_chosen": [(key(i), n) for i, n in chosen.most_common(5)],
            }
    (out / "sweep_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def best_epoch_source():
    summary = V3_DIR / "summary.json"
    if summary.is_file():
        results = [r for r in json.loads(summary.read_text(encoding="utf-8"))["results"] if not r["tta4"]]
        return f"v3e{max(results, key=lambda r: r['dice'])['epoch']}_tta4"
    return "v3e6_tta4"


# ============================================================================ export

def export_config(args):
    from verify_hrnet_w32 import sha256
    source, low, high, min_mm3 = args.config.split(":")
    low, high, min_mm3 = float(low), float(high), float(min_mm3)
    out = out_dir(args.prior_mask)
    meta = json.loads((out / "infer_meta.json").read_text(encoding="utf-8"))
    cfg = json.loads((V3_DIR / "run_config.json").read_text(encoding="utf-8"))
    folder = out / f"export_{args.name}"
    predictions = folder / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    _, validation = protocol_cases()
    model_key = source.rsplit("_", 1)[0]
    model_version = meta["models"].get(model_key) or "+".join(v for k, v in meta["models"].items() if k.startswith("v3e"))
    rows = []
    for done, case in enumerate(validation, 1):
        truth, reference = load_truth(case)
        voxel_mm3 = abs(float(np.linalg.det(reference.affine[:3, :3])))
        data = np.load(out / "visits" / f"{case.exam_id}.npz")
        logits = np.full(reference.shape, -np.inf, dtype=np.float32)
        logits[np.unravel_index(data[f"{source}__pos"], reference.shape)] = data[f"{source}__val"]
        labels, n = ndimage.label(logits >= cutoff(low), structure=STRUCTURE)
        mask = np.zeros(reference.shape, dtype=np.uint8)
        if n:
            size = np.bincount(labels.ravel(), minlength=n + 1)[1:]
            peak = np.asarray(ndimage.maximum(logits, labels, np.arange(1, n + 1)), dtype=np.float32)
            keep = np.concatenate([[False], (peak >= cutoff(high)) & (size * voxel_mm3 >= min_mm3)])
            mask = keep[labels].astype(np.uint8)
        destination = predictions / case.exam_id
        if not destination.is_dir():
            temp = predictions / f".{case.exam_id}-{uuid4().hex[:8]}"
            export(mask, reference, temp, {
                "schema_version": 1, "run_id": f"{V3_DIR.name}/{out.name}/export_{args.name}",
                "patient_id": case.patient_id, "exam_id": case.exam_id,
                "split_sha256": SPLIT_HASH, "manifest_sha256": MANIFEST_HASH, "task": "enhancing",
                "git_sha": cfg["team_commit"], "model_version": model_version, "partition": "validation",
                "postprocess": {"source": source, "low_threshold": low, "high_threshold": high,
                                "min_component_mm3": min_mm3, "prior_mask": meta["prior_mask"]},
                "selection": args.selection,
                "input_sha256": {k: case.sha256_by_input[k] for k in TEAM_ORDER},
            })
            temp.replace(destination)
        saved = np.asanyarray(nib.load(destination / "seg.nii.gz").dataobj) > 0
        if not np.array_equal(saved, mask > 0):
            raise ValueError(f"{case.exam_id}: an existing export differs from this configuration")
        rows.append({"patient_id": case.patient_id, "exam_id": case.exam_id, "geometry_warnings": [],
                     **evaluate(saved, truth, reference.affine)})
        if done % 20 == 0 or done == len(validation):
            print(f"exported and scored {done}/{len(validation)}", flush=True)
    patients = patient_aggregates(rows)
    macro = {}
    for metric in ("dice", "hd95_mm", "lesion_sensitivity", "false_positives", "absolute_volume_error_mm3"):
        values = [p[metric] for p in patients if p[metric] is not None]
        macro[metric] = float(np.mean(values))
    (folder / "evaluation_parts").mkdir(exist_ok=True)
    (folder / "evaluation_parts" / "part_00.json").write_text(json.dumps(
        {"task": "enhancing", "visits": rows, "patients": patients, "patient_macro": macro}, indent=1), encoding="utf-8")
    (folder / "export_summary.json").write_text(json.dumps(
        {"config": args.config, "selection": args.selection, "prior_mask": meta["prior_mask"],
         "model_version": model_version, "visits": len(rows), "patient_macro": macro,
         "tune_postprocess_sha256": sha256(Path(__file__))}, indent=2), encoding="utf-8")
    print(json.dumps(macro, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("infer")
    p.add_argument("--v3-epochs", type=int, nargs="+", default=[4, 6])
    p.add_argument("--no-v2", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--load-workers", type=int, default=3)
    p.add_argument("--duty", type=float, default=1.0, help="GPU duty cycle (0.5 = busy half the time)")
    p.add_argument("--no-tta", action="store_true", help="plain logits only, into <folder>_notta (diagnostics)")
    p = sub.add_parser("sweep")
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--frozen-source", help="default: the epoch the V3 run selected, TTA4")
    p.add_argument("--allow-partial", action="store_true")
    p = sub.add_parser("export")
    p.add_argument("--config", required=True, help="SOURCE:LOW:HIGH:MINMM3, e.g. v3e6_tta4:0.95:0.95:0")
    p.add_argument("--name", required=True)
    p.add_argument("--selection", default="see sweep_summary.json", help="how the configuration was chosen")
    for p in sub.choices.values():
        p.add_argument("--prior-mask", choices=("none", "gt"), default="none")
    args = parser.parse_args()
    {"infer": infer, "sweep": sweep, "export": export_config}[args.step](args)


if __name__ == "__main__":
    main()

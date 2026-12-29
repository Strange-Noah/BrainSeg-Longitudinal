"""Stage-2 training patches from the 746 training visits (CPU; 2026-12-04, docs/stage2_refiner_design.md).

Per visit -> outputs/met_seg/stage2/patches/train/<exam>_x.npy (n, 7, 64, 64, 64) float16, <exam>_y.npy (n, 64, 64,
64) uint8, <exam>_meta.npz. Samples:
  kind 0  candidate (fused >= 0.3 component, tiled if large); cls = touches truth; channel 5 = this candidate
  kind 1  truth lesion (26-connected component of the enhancing label, tiled if large), centre jittered by up to
          +-JITTER_MM per axis (seeded by exam); cls = -1 (segmentation loss only); channel 5 = the stage-1
          candidates that overlap this lesion (empty if stage 1 missed it)
Resumable: visits whose meta file exists are skipped.

    python extract.py [--workers 2] [--limit N] [--split train]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

JITTER_MM = 6.0


def visit(job):
    case, split, dest = job
    if (dest / f"{case.exam_id}_meta.npz").exists():
        return case.exam_id, None
    t0 = perf_counter()
    v = c.load_visit(case, split)
    labels, n = c.candidates(v["fused"])
    xs, ys, rows = [], [], []
    for k, center, st in c.candidate_samples(v, labels, n):
        x, y = c.make_patch(v, center, labels, [k])
        xs.append(x)
        ys.append(y)
        rows.append([0, int(st["touch"]), k, st["peak"], st["vol_mm3"], *center])
    rng = np.random.default_rng(int(hashlib.sha256(case.exam_id.encode()).hexdigest()[:8], 16))
    tl, nt = ndimage.label(v["truth"], structure=c.tp.STRUCTURE)
    for j, sl in enumerate(ndimage.find_objects(tl), start=1):
        lesion = tl[sl] == j
        ks = sorted(set(np.unique(labels[sl][lesion])) - {0})
        lo = np.array([s.start for s in sl])
        hi = np.array([s.stop for s in sl])
        vol = float(lesion.sum() * v["voxel_mm3"])
        for center in c.tile_centers(lo, hi, v["spacing"]):
            center = center + rng.uniform(-JITTER_MM, JITTER_MM, 3) / v["spacing"]
            x, y = c.make_patch(v, center, labels, ks)
            xs.append(x)
            ys.append(y)
            rows.append([1, -1, j, 0.0, vol, *center])
    shape = (0, len(c.CHANNELS), c.PATCH, c.PATCH, c.PATCH)
    X = np.stack(xs) if xs else np.zeros(shape, np.float16)
    Y = np.stack(ys) if ys else np.zeros((0, c.PATCH, c.PATCH, c.PATCH), np.uint8)
    for name, arr in (("x", X), ("y", Y)):
        tmp = dest / f".{case.exam_id}_{name}.tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, dest / f"{case.exam_id}_{name}.npy")
    tmp = dest / f".{case.exam_id}_meta.tmp.npz"
    np.savez(tmp, rows=np.array(rows, dtype=np.float64).reshape(-1, 8), exam=case.exam_id, patient=case.patient_id,
             n_cand=n, n_truth=nt, T=int(v["truth"].sum()),
             columns=np.array(["kind", "cls", "id", "peak", "vol_mm3", "c0", "c1", "c2"]))
    os.replace(tmp, dest / f"{case.exam_id}_meta.npz")
    return case.exam_id, {"n_cand": n, "n_truth": nt, "samples": len(rows), "s": round(perf_counter() - t0, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--split", choices=("train", "validation"), default="train",
                   help="validation: self-test only (write to a scratch --dest; never train on it)")
    p.add_argument("--dest", default=str(c.OUT / "patches" / "train"))
    args = p.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    todo = c.cases(args.split)
    if args.limit:
        todo = todo[: args.limit]
    (dest / "extract_config.json").write_text(json.dumps({
        "patch": c.PATCH, "spacing_mm": c.SPACING, "channels": c.CHANNELS, "low": c.LOW, "jitter_mm": JITTER_MM,
        "tile_limit_mm": c.TILE_LIMIT_MM, "tile_step_mm": c.TILE_STEP_MM,
        "members": {k: [str(f), key, fl] for k, (f, key, fl) in c.TRAIN_MEMBERS.items()}}, indent=1),
        encoding="utf-8")
    t0, done = perf_counter(), 0
    with ProcessPoolExecutor(args.workers) as pool:
        for exam, info in pool.map(visit, [(cs, args.split, dest) for cs in todo], chunksize=1):
            done += 1
            if info is not None and (done % 10 == 0 or done == len(todo) or args.limit):
                print(f"{done}/{len(todo)} {exam} {info} ({(perf_counter() - t0) / 60:.1f} min)", flush=True)
    print(f"extract DONE {done} visits", flush=True)


if __name__ == "__main__":
    main()

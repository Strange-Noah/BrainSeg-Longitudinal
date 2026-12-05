"""Candidate table for a CPU second stage on the final V3 tri-view fusion (2026-12-03, validation labels only).

Candidates = 26-connected components of the fused probability (mean of V3 axial + coronal + sagittal, stored in
sweep_v3_cor_sag_rules/visits, floor 0.2) at >= LOW (0.3), with no peak rule. Per candidate:
  features  volume, fused peak/mean/p90/fractions, per-view peak and mean, views agreeing, shape (extent,
            elongation), T1c/T2/FLAIR z-scores inside and in a ~3 mm shell, contrast, distance to the brain surface,
            per-scan context (number of candidates, rank of the peak);
  outcome   P_<rule>, I_<rule>: predicted and true-positive voxels if the candidate is kept and cut by a boundary rule
            (abs t: fused >= t inside the candidate; rel r: fused >= max(LOW, r * peak)).
Visit Dice for any keep/boundary choice = 2 sum I / (sum P + T) (empty-empty = 1); the baseline (keep peak >= 0.85,
rule abs0.3) must reproduce the recorded baseline.

    python diag_candidates_v3tri.py [--workers 6]   ->  sweep_v3_cor_sag_rules/candidates_v3tri.npz
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

import tune_postprocess as tp
import nibabel as nib
from diag_fusion_loss import SWEEP

LOW = 0.3
ABS = (0.3, 0.4, 0.5, 0.6, 0.7)
REL = (0.3, 0.4, 0.5, 0.6)
RULES = [f"abs{t}" for t in ABS] + [f"rel{r}" for r in REL]
VIEWS = ("v3", "cor", "sag")
FEATURES = ["log_vol", "peak", "mean", "p90", "frac50", "frac85", "frac95",
            "v3_peak", "cor_peak", "sag_peak", "v3_mean", "cor_mean", "sag_mean", "views50", "views85", "view_min_peak",
            "extent", "elong", "t1c_in", "t1c_shell", "t1c_contrast", "t2_shell", "flair_shell", "flair_in",
            "dist_surface", "n_cand_scan", "peak_rank", "log_vol_rank"]


def dense(data, key, shape):
    p = np.full(int(np.prod(shape)), 0.1, dtype=np.float32)  # below the 0.2 floor: floor/2, as diag_fusion_loss
    p[data[f"{key}__pos"]] = 1.0 / (1.0 + np.exp(-data[f"{key}__val"]))
    return p.reshape(shape)


def zimg(case, name, brain):
    try:
        x = np.asanyarray(nib.load(str(case.paths[name])).dataobj).astype(np.float32)
    except Exception:
        return None
    if x.shape != brain.shape or not x[brain].std() > 0:
        return None
    v = x[brain]
    return (x - v.mean()) / v.std()


def visit(case):
    ref = nib.load(str(case.verified_path("T1c")))
    spacing = np.array(ref.header.get_zooms()[:3], dtype=float)
    vox = float(np.prod(spacing))
    truth = tp.target(np.asanyarray(nib.load(str(case.verified_path("seg"))).dataobj), "enhancing").astype(bool)
    shape = truth.shape
    with np.load(SWEEP / "visits" / f"{case.exam_id}.npz") as data:
        fused = dense(data, "v3+cor+sag", shape)
        views = {v: dense(data, v, shape) for v in VIEWS}
    t1c_raw = np.asanyarray(ref.dataobj).astype(np.float32)
    brain = t1c_raw > 0
    imgs = {"t1c": zimg(case, "T1c", brain), "t2": zimg(case, "T2", brain), "flair": zimg(case, "FLAIR", brain)}
    dist = ndimage.distance_transform_edt(brain, sampling=spacing)
    labels, n = ndimage.label(fused >= LOW, structure=tp.STRUCTURE)
    shell_it = max(1, int(round(3.0 / spacing.min())))
    rows, outs = [], []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        m = 2 + shell_it
        box = tuple(slice(max(s.start - m, 0), min(s.stop + m, d)) for s, d in zip(sl, shape))
        comp = labels[box] == k
        f = fused[box][comp]
        t = truth[box][comp]
        peak = float(f.max())
        shell = ndimage.binary_dilation(comp, iterations=shell_it) & ~(labels[box] > 0)
        coords = np.argwhere(comp) * spacing
        ev = np.sort(np.linalg.eigvalsh(np.cov(coords.T))) if len(coords) > 3 else np.array([0.0, 0.0, 1.0])
        ext = np.ptp(coords, axis=0) + spacing if len(coords) else spacing

        def mean_of(name, region):
            im = imgs[name]
            return float(im[box][region].mean()) if im is not None and region.any() else 0.0

        vp = [float(views[v][box][comp].max()) for v in VIEWS]
        vm = [float(views[v][box][comp].mean()) for v in VIEWS]
        t1_in, t1_sh = mean_of("t1c", comp), mean_of("t1c", shell)
        rows.append([np.log(comp.sum() * vox), peak, float(f.mean()), float(np.percentile(f, 90)),
                     float((f >= 0.5).mean()), float((f >= 0.85).mean()), float((f >= 0.95).mean()),
                     *vp, *vm, sum(x >= 0.5 for x in vp), sum(x >= 0.85 for x in vp), min(vp),
                     float(np.prod(ext)) / max(comp.sum() * vox, 1e-6), float(np.sqrt(ev[-1] / max(ev[0], 1e-3))),
                     t1_in, t1_sh, t1_in - t1_sh, mean_of("t2", shell), mean_of("flair", shell), mean_of("flair", comp),
                     float(dist[box][comp].mean()), 0.0, 0.0, 0.0])
        o = []
        for rule in RULES:
            thr = float(rule[3:]) if rule.startswith("abs") else max(LOW, float(rule[3:]) * peak)
            keep = f >= thr
            o += [int(keep.sum()), int((keep & t).sum())]
        outs.append(o)
    rows = np.array(rows, dtype=np.float32).reshape(-1, len(FEATURES))
    if len(rows):
        rows[:, FEATURES.index("n_cand_scan")] = np.log1p(len(rows))
        rows[:, FEATURES.index("peak_rank")] = np.argsort(np.argsort(-rows[:, 1])) / len(rows)
        rows[:, FEATURES.index("log_vol_rank")] = np.argsort(np.argsort(-rows[:, 0])) / len(rows)
    touch = np.zeros(len(rows), bool)
    if n:
        touch = np.bincount(labels[truth], minlength=n + 1)[1:] > 0
    return {"exam": case.exam_id, "patient": case.patient_id, "T": int(truth.sum()), "X": rows,
            "O": np.array(outs, dtype=np.int64).reshape(-1, 2 * len(RULES)), "touch": touch}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    _, validation = tp.protocol_cases()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        res = list(pool.map(visit, validation, chunksize=2))
    vidx = np.concatenate([np.full(len(r["X"]), i) for i, r in enumerate(res)])
    np.savez_compressed(SWEEP / "candidates_v3tri.npz", X=np.concatenate([r["X"] for r in res]),
                        O=np.concatenate([r["O"] for r in res]), touch=np.concatenate([r["touch"] for r in res]),
                        visit=vidx, T=np.array([r["T"] for r in res]), exam=np.array([r["exam"] for r in res]),
                        patient=np.array([r["patient"] for r in res]), features=np.array(FEATURES),
                        rules=np.array(RULES))
    X = np.concatenate([r["X"] for r in res])
    touch = np.concatenate([r["touch"] for r in res])
    print(f"{len(X)} candidates, {touch.sum()} touch truth; peak>=0.85: {(X[:, 1] >= 0.85).sum()} "
          f"({touch[X[:, 1] >= 0.85].sum()} touch)")


if __name__ == "__main__":
    main()

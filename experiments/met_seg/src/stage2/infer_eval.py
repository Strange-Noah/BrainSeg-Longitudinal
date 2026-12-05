"""Stage-2 refiner: per-candidate tables on a visit set, then patient cross-tuned Dice (2026-12-04).

  tables  For every visit: stage-1 candidates (fused >= 0.3), each candidate's region = native voxels within DILATE_MM
          of it, nearest candidate wins (disjoint, so counts add up). Per candidate: scores (stage-1 peak; refiner cls
          probability = mean over its tiles) and, per boundary rule, predicted / true-positive voxel counts:
            f<t>  stage-1 boundary: fused >= t inside the candidate component (t = 0.3 ... 0.7)
            r<t>  refined boundary: refiner seg probability >= t inside the candidate's region (t = 0.3 ... 0.7)
          --baseline: no model, f-rules only (CPU self-test; must reproduce the recorded baseline for peak >= 0.85, f0.3).
          Output: <out>/visits/<exam>.npz
  score   Patient-macro Dice for keep(score >= t) x rule. Honest estimate = the team cross-tuning used for every
          headline number: R seeds x 2-fold patient halves, choose (score threshold, rule) on one half, apply to the
          other; reported = mean over seeds of the patient-macro Dice (min size 0, thresholds only). Methods:
            base   peak + f-rules     (must match cascade_cpu_v3tri base_cv with the same seeds)
            cls_f  cls  + f-rules     (classification only)
            peak_r peak + r-rules     (boundary only)
            cls_r  cls  + r-rules     (both)
          Paired per-patient comparison vs base (Wilcoxon signed-rank on the seed-averaged patient Dice).

    python infer_eval.py tables --baseline --split validation --out NAME [--workers 2]
    python infer_eval.py tables --run r1_f0 --epoch 29 --split train --fold 0 --out NAME
    python infer_eval.py tables --run r1_all --epoch 29 --split validation --out NAME
    python infer_eval.py score --out NAME [--seeds 20]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import common as c  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

F_RULES = (0.3, 0.4, 0.5, 0.6, 0.7)
R_RULES = (0.3, 0.4, 0.5, 0.6, 0.7)
EVAL = c.OUT / "eval"


def regions(labels, n, spacing):
    """Native region of every candidate: voxels within DILATE_MM of a candidate, assigned to the nearest one."""
    if n == 0:
        return np.zeros_like(labels), None
    pts = np.argwhere(labels > 0)
    m = np.ceil(c.DILATE_MM / spacing).astype(int) + 1
    lo = np.maximum(pts.min(0) - m, 0)
    hi = np.minimum(pts.max(0) + m + 1, labels.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    sub = labels[box]
    dist, idx = ndimage.distance_transform_edt(sub == 0, sampling=spacing, return_indices=True)
    near = sub[tuple(idx)]
    near[dist > c.DILATE_MM] = 0
    out = np.zeros_like(labels)
    out[box] = near
    return out, box


def refined_region(seg_tiles, centers, vox, spacing):
    """Refined probability at native voxel coordinates vox (N, 3): mean over the tiles that contain them."""
    acc = np.zeros(len(vox), np.float64)
    cnt = np.zeros(len(vox), np.float64)
    for seg, ctr in zip(seg_tiles, centers):
        pc = (vox - ctr) * spacing / c.SPACING + (c.PATCH - 1) / 2.0
        inside = np.all((pc >= 0) & (pc <= c.PATCH - 1), axis=1)
        if inside.any():
            acc[inside] += ndimage.map_coordinates(seg, pc[inside].T, order=1, mode="nearest", prefilter=False)
            cnt[inside] += 1
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)


class Predictor:
    def __init__(self, run, epoch, batch=8):
        import torch
        from gpu_throttle import DutyController
        from model import Refiner
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # cpu: smoke test only
        frac = os.environ.get("CUDA_MEMORY_FRACTION")
        if frac and self.dev.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(float(frac))
        self.model = Refiner().to(self.dev).eval()
        self.model.load_state_dict(torch.load(c.OUT / "runs" / run / f"epoch_{epoch:02d}.pt", map_location=self.dev))
        self.duty = DutyController(1.0, 8, 18)
        self.batch = batch

    def __call__(self, X):
        torch = self.torch
        segs, cls = [], []
        with torch.no_grad():
            for i in range(0, len(X), self.batch):
                x = torch.from_numpy(X[i:i + self.batch].astype(np.float32)).to(self.dev)
                with torch.autocast(self.dev.type, dtype=torch.float16 if self.dev.type == "cuda" else torch.bfloat16,
                                    enabled=self.dev.type == "cuda"):
                    s, lg = self.model(x)
                segs.append(torch.sigmoid(s.float())[:, 0].cpu().numpy())
                cls.append(torch.sigmoid(lg.float()).cpu().numpy())
                if self.dev.type == "cuda":
                    self.duty.pace()
        return np.concatenate(segs), np.concatenate(cls)


def prepare(case, split, with_patches):
    v = c.load_visit(case, split)
    labels, n = c.candidates(v["fused"])
    samples = c.candidate_samples(v, labels, n)
    X = None
    if with_patches and samples:
        X = np.stack([c.make_patch(v, ctr, labels, [k])[0] for k, ctr, _ in samples])
    return case, v, labels, n, samples, X


def table(prep, predictor):
    case, v, labels, n, samples, X = prep
    truth, fused, spacing = v["truth"], v["fused"], v["spacing"]
    nr = len(R_RULES) if predictor else 0
    rows = np.zeros((n, 3), np.float64)  # peak, cls, touch
    P = np.zeros((n, len(F_RULES) + nr), np.int64)
    I = np.zeros_like(P)
    if n:
        seg = cls = None
        if predictor:
            seg, cls = predictor(X)
        reg, _ = regions(labels, n, spacing)
        by_k = {}
        for t, (k, ctr, st) in enumerate(samples):
            by_k.setdefault(k, []).append(t)
        objs = ndimage.find_objects(labels)
        robjs = ndimage.find_objects(reg, max_label=n)
        for k in range(1, n + 1):
            sl = objs[k - 1]
            comp = labels[sl] == k
            f, tt = fused[sl][comp], truth[sl][comp]
            rows[k - 1, 0] = f.max()
            rows[k - 1, 2] = tt.any()
            for j, thr in enumerate(F_RULES):
                keep = f >= thr
                P[k - 1, j], I[k - 1, j] = keep.sum(), (keep & tt).sum()
            if predictor:
                ts = by_k[k]
                rows[k - 1, 1] = float(np.mean(cls[ts]))
                rsl = robjs[k - 1]
                rmask = reg[rsl] == k
                vox = np.argwhere(rmask) + np.array([s.start for s in rsl])
                q = refined_region([seg[t] for t in ts], [samples[t][1] for t in ts], vox, spacing)
                rt = truth[rsl][rmask]
                for j, thr in enumerate(R_RULES):
                    keep = q >= thr
                    P[k - 1, len(F_RULES) + j], I[k - 1, len(F_RULES) + j] = keep.sum(), (keep & rt).sum()
        rows[:, 2] = np.bincount(labels[truth], minlength=n + 1)[1:] > 0
    return {"exam": case.exam_id, "patient": case.patient_id, "T": int(truth.sum()), "rows": rows, "P": P, "I": I}


def tables(args):
    split_cases = c.cases(args.split)
    if args.fold is not None:
        from train import holdout_exams
        keep = holdout_exams(args.fold)
        split_cases = [cs for cs in split_cases if cs.exam_id in keep]
    if args.limit:
        split_cases = split_cases[: args.limit]
    out = EVAL / args.out / "visits"
    out.mkdir(parents=True, exist_ok=True)
    rules = [f"f{t}" for t in F_RULES] + ([] if args.baseline else [f"r{t}" for t in R_RULES])
    (EVAL / args.out / "config.json").write_text(json.dumps(dict(vars(args), rules=rules, dilate_mm=c.DILATE_MM),
                                                         indent=1, default=str), encoding="utf-8")
    predictor = None if args.baseline else Predictor(args.run, args.epoch)
    todo = [cs for cs in split_cases if not (out / f"{cs.exam_id}.npz").exists()]
    t0 = perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:  # bounded prefetch: at most `workers` visits loaded ahead
        pending = [pool.submit(prepare, cs, args.split, not args.baseline) for cs in todo[: args.workers]]
        for i in range(1, len(todo) + 1):
            prep = pending.pop(0).result()
            nxt = i - 1 + args.workers
            if nxt < len(todo):
                pending.append(pool.submit(prepare, todo[nxt], args.split, not args.baseline))
            r = table(prep, predictor)
            del prep
            tmp = out / f".{r['exam']}.tmp.npz"
            np.savez(tmp, **{k: np.asarray(v) for k, v in r.items()}, rules=np.array(rules))
            os.replace(tmp, out / f"{r['exam']}.npz")
            if i % 10 == 0 or i == len(todo):
                print(f"tables {i}/{len(todo)} ({(perf_counter() - t0) / 60:.1f} min)", flush=True)
    print("tables DONE", flush=True)


# ============================================================================ score

def load_tables(name):
    files = sorted((EVAL / name / "visits").glob("*.npz"))
    vis, R, P, I, V = [], [], [], [], []
    for i, f in enumerate(files):
        with np.load(f) as d:
            vis.append((str(d["exam"]), str(d["patient"]), int(d["T"])))
            R.append(d["rows"])
            P.append(d["P"])
            I.append(d["I"])
            V.append(np.full(len(d["rows"]), i))
            rules = list(d["rules"])
    return vis, np.concatenate(R), np.concatenate(P).astype(float), np.concatenate(I).astype(float), \
        np.concatenate(V).astype(int), rules


def main_score(args):
    vis, R, P, I, V, rules = load_tables(args.out)
    nv = len(vis)
    T = np.array([t for _, _, t in vis], float)
    vpat = np.array([p for _, p, _ in vis])
    patients = sorted(set(vpat))

    def pdice(keep, col, visits):
        p = np.bincount(V, weights=P[:, col] * keep, minlength=nv)
        i = np.bincount(V, weights=I[:, col] * keep, minlength=nv)
        d = np.where(p + T == 0, 1.0, 2 * i / np.maximum(p + T, 1))
        out = {}
        for v in visits:
            out.setdefault(vpat[v], []).append(d[v])
        return {k: float(np.mean(x)) for k, x in out.items()}

    def macro(pd):
        return float(np.mean(list(pd.values())))

    fcols = [j for j, r in enumerate(rules) if r.startswith("f")]
    rcols = [j for j, r in enumerate(rules) if r.startswith("r")]
    peak, cls = R[:, 0], R[:, 1]
    peak_grid = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99])
    prob_grid = np.round(np.arange(0.05, 0.96, 0.025), 3)
    methods = {"base": (peak, peak_grid, fcols)}
    if rcols:
        methods.update(cls_f=(cls, prob_grid, fcols), peak_r=(peak, peak_grid, rcols), cls_r=(cls, prob_grid, rcols))
    allv = np.arange(nv)
    res = {"n_visits": nv, "n_patients": len(patients), "n_candidates": int(len(R)),
           "base_fixed_peak085_f0.3": macro(pdice(peak >= 0.85, rules.index("f0.3"), allv))}
    insample = {}
    for name, (score, grid, cols) in methods.items():
        insample[name] = max((macro(pdice(score >= t, j, allv)), float(t), rules[j]) for j in cols for t in grid)
    res["in_sample_best"] = insample
    runs = {k: [] for k in methods}
    per_patient = {k: {p: [] for p in patients} for k in methods}
    picks = {k: [] for k in methods}
    for seed in range(args.seeds):
        rng = np.random.default_rng(2026 + seed)  # same halves as cascade_cpu_v3tri.py
        pats = np.array(patients)
        rng.shuffle(pats)
        halves = [set(pats[: len(pats) // 2]), set(pats[len(pats) // 2:])]
        scored = {k: {} for k in methods}
        for a, b in ((0, 1), (1, 0)):
            va = np.array([v for v in allv if vpat[v] in halves[a]])
            vb = np.array([v for v in allv if vpat[v] in halves[b]])
            ca, cb = np.isin(V, va), np.isin(V, vb)
            for name, (score, grid, cols) in methods.items():
                best = max((macro(pdice(ca & (score >= t), j, va)), float(t), j) for j in cols for t in grid)
                scored[name].update(pdice(cb & (score >= best[1]), best[2], vb))
                picks[name].append(f"{best[1]}:{rules[best[2]]}")
        for name in methods:
            runs[name].append(macro(scored[name]))
            for p, d in scored[name].items():
                per_patient[name][p].append(d)
        print(seed, {k: round(v[-1], 4) for k, v in runs.items()}, flush=True)
    res["cross_tuned"] = {k: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4),
                              "top_picks": sorted({p: picks[k].count(p) for p in picks[k]}.items(),
                                                  key=lambda x: -x[1])[:5]} for k, v in runs.items()}
    if len(methods) > 1:
        from scipy.stats import wilcoxon
        base = np.array([np.mean(per_patient["base"][p]) for p in patients])
        res["paired_vs_base"] = {}
        for k in methods:
            if k == "base":
                continue
            m = np.array([np.mean(per_patient[k][p]) for p in patients])
            diff = m - base
            res["paired_vs_base"][k] = {"mean_diff": round(float(diff.mean()), 4), "better": int((diff > 0).sum()),
                                        "worse": int((diff < 0).sum()),
                                        "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0}
    (EVAL / args.out / "score.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables")
    t.add_argument("--out", required=True)
    t.add_argument("--split", choices=("train", "validation"), required=True)
    t.add_argument("--fold", type=int, default=None, help="train split: only this fold's held-out visits")
    t.add_argument("--baseline", action="store_true")
    t.add_argument("--run")
    t.add_argument("--epoch", type=int)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    if args.cmd == "tables":
        if not args.baseline and (args.run is None or args.epoch is None):
            raise SystemExit("--run and --epoch required unless --baseline")
        tables(args)
    else:
        main_score(args)


if __name__ == "__main__":
    main()

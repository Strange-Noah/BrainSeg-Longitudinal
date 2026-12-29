"""V5 step 0 (2026-12-03, no training): where do the lesions lost by tri-view fusion go?

The final pipeline averages the V3 axial, coronal and sagittal probabilities on the native T1c grid and keeps
components of mean >= 0.3 whose peak mean >= 0.85 (no size filter). It finds 566 lesions vs 633 for V3 alone.
On the 159 validation visits, using the members' stored probabilities (same imputation as ensemble_views:
missing values = floor/2) and evaluator rules (26-connectivity, one-to-one matching, empty-vs-empty Dice 1):

  A. per truth lesion: detected by the fused pipeline? by each view at its own stage-1 best (low, high), min 0
     (v3 0.5/0.99, cor 0.8/0.99, sag 0.8/0.99)? by each view at plain 0.5? peak probability of every view and of
     the mean inside the lesion. Lost lesions are split by how many views find them and by why fusion drops them
     (no candidate at 0.3 / candidate whose peak mean < 0.85 / kept component matched to another lesion).
  B. seed rules on the mean map: candidates = mean >= L, keep a component if peak mean >= H OR at least k views
     have their own peak >= S inside it. Patient-macro Dice, FP/scan, macro sensitivity; repeated 2-fold patient
     cross-tuning (tune_postprocess.cross_tune, 50 x seed 2026, identical splits) of the mean-only family vs the
     family with view seeds, paired per repeat.

Self-check: rule L0.3/H0.85 must reproduce the sweep's v3+cor+sag:0.3:0.85:0 and v3 own config, visit by visit.

    python diag_fusion_loss.py [--workers 10] [--json OUT]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

import tune_postprocess as tp
import ensemble_views as ev
import nibabel as nib

VIEWS = ("v3", "cor", "sag")
OWN = {"v3": (0.5, 0.99), "cor": (0.8, 0.99), "sag": (0.8, 0.99)}
BASE = (0.3, 0.85)
LOWS = (0.15, 0.2, 0.25, 0.3)
HIGHS = (0.85, 0.9, 0.95, None)
SEEDS = (None, 0.95, 0.98, 0.99, 0.995)
VOTES = (1, 2)
BINS = [(0, 3), (3, 5), (5, 10), (10, 20), (20, 1e9)]
SWEEP = ev.ENS / "sweep_v3_cor_sag_rules"


def rule_keys():
    keys = []
    for low in LOWS:
        for high in HIGHS:
            for seed in SEEDS:
                for k in VOTES:
                    if (high is None and seed is None) or (seed is None and k != 1):
                        continue
                    keys.append((low, high, seed, k))
    return keys


def key_name(rule):
    low, high, seed, k = rule
    return f"L{low}_H{high}_S{seed}_k{k}"


def candidates(mask, t, t_labels, n_truth, maps):
    labels, n = ndimage.label(mask, structure=tp.STRUCTURE)
    if not n:
        return None
    idx = np.arange(1, n + 1)
    size = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    inter = np.bincount(labels[t], minlength=n + 1)[1:]
    overlap = np.zeros((n_truth, n), dtype=bool)
    both = t & (labels > 0)
    overlap[t_labels[both] - 1, labels[both] - 1] = True
    peaks = {name: np.asarray(ndimage.maximum(v, labels, idx), dtype=np.float32) for name, v in maps.items()}
    return size, inter, overlap, peaks


def evaluate(keep, cand, t_size, n_truth):
    matched = np.zeros(n_truth, dtype=bool)
    if cand is None or not keep.any():
        return (1.0 if t_size == 0 else 0.0), 0, matched
    size, inter, overlap, _ = cand
    p_size = int(size[keep].sum())
    dice = 2.0 * float(inter[keep].sum()) / (p_size + t_size) if p_size + t_size else 1.0
    if n_truth:
        sub = overlap[:, keep]
        if sub.any():
            rows, cols = linear_sum_assignment(-sub.astype(int))
            ok = sub[rows, cols]
            matched[rows[ok]] = True
    return dice, int(keep.sum()) - int(matched.sum()), matched


def visit(job):
    exam, seg_path, ref_path, members, rules = job
    reference = nib.load(ref_path)
    vox = abs(float(np.linalg.det(reference.affine[:3, :3])))
    truth = tp.target(np.asanyarray(nib.load(seg_path).dataobj), "enhancing")
    shape = truth.shape
    probs = {}
    for name in VIEWS:
        folder, key, floor = members[name]
        with np.load(Path(folder) / f"{exam}.npz") as data:
            if tuple(int(v) for v in data["shape"]) != shape:
                raise ValueError(f"{exam}: {name} grid differs from truth")
            p = np.full(int(np.prod(shape)), floor / 2, dtype=np.float32)
            p[data[f"{key}__pos"]] = 1.0 / (1.0 + np.exp(-data[f"{key}__val"].astype(np.float64)))
            probs[name] = p.reshape(shape)
    mean = np.mean([probs[n] for n in VIEWS], axis=0)  # same order and dtype as ensemble_views.combine_visit
    fused = np.log(np.clip(mean, 1e-7, 1 - 1e-7) / np.clip(1 - mean, 1e-7, None)).astype(np.float32)

    region = truth.astype(bool) | (fused >= tp.cutoff(min(LOWS)))
    for name in VIEWS:
        region |= probs[name] >= 0.5
    pts = np.argwhere(region)
    if len(pts):
        lo, hi = np.maximum(pts.min(0) - 1, 0), np.minimum(pts.max(0) + 2, shape)
    else:
        lo, hi = np.zeros(3, int), np.ones(3, int)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    t = truth[box].astype(bool)
    t_size = int(truth.sum())
    t_labels, n_truth = ndimage.label(t, structure=tp.STRUCTURE)
    idx = np.arange(1, n_truth + 1)
    t_vol = np.bincount(t_labels.ravel(), minlength=n_truth + 1)[1:] * vox
    crop = {n: probs[n][box] for n in VIEWS}
    fz = fused[box]
    out = {"exam": exam, "n_truth": int(n_truth), "diam": ((6.0 * t_vol / np.pi) ** (1 / 3)).tolist(),
           "lesion_peak": {}, "own": {}, "plain": {}, "rules": {}}
    if n_truth:
        for n in VIEWS:
            out["lesion_peak"][n] = np.asarray(ndimage.maximum(crop[n], t_labels, idx), dtype=float).tolist()
        out["lesion_peak"]["mean"] = np.asarray(ndimage.maximum(mean[box], t_labels, idx), dtype=float).tolist()

    for n in VIEWS:
        for tag, (low, high) in (("own", OWN[n]), ("plain", (0.5, 0.5))):
            cand = candidates(crop[n] >= low, t, t_labels, n_truth, {"p": crop[n]})
            keep = cand[3]["p"] >= high if cand else np.zeros(0, bool)
            dice, fp, matched = evaluate(keep, cand, t_size, n_truth)
            out[tag][n] = {"dice": dice, "fp": fp, "matched": matched.tolist()}

    maps = {"mean": fz, **crop}
    by_low = {}
    for rule in rules:
        low, high, seed, k = rule
        if low not in by_low:
            by_low[low] = candidates(fz >= tp.cutoff(low), t, t_labels, n_truth, maps)
        cand = by_low[low]
        if cand is None:
            keep = np.zeros(0, bool)
        else:
            peaks = cand[3]
            keep = np.zeros(len(cand[0]), bool)
            if high is not None:
                keep |= peaks["mean"] >= tp.cutoff(high)
            if seed is not None:
                keep |= sum((peaks[n] >= seed).astype(int) for n in VIEWS) >= k
        dice, fp, matched = evaluate(keep, cand, t_size, n_truth)
        out["rules"][key_name(rule)] = {"dice": dice, "fp": fp, "matched": matched.tolist()}
    base = by_low[BASE[0]]  # why the base rule misses a lesion: no candidate / low peak / matched elsewhere
    reason = []
    if n_truth:
        base_match = np.array(out["rules"][key_name((*BASE, None, 1))]["matched"])
        for j in range(n_truth):
            if base_match[j]:
                reason.append("found")
            elif base is None or not base[2][j].any():
                reason.append("no_candidate")
            elif (base[3]["mean"][base[2][j]] >= tp.cutoff(BASE[1])).any():
                reason.append("matched_elsewhere")
            else:
                reason.append("peak_below_high")
    out["base_reason"] = reason
    return out


def size_bin(d):
    for lo, hi in BINS:
        if lo <= d < hi:
            return f"{lo}-{hi if hi < 1e8 else 'inf'}mm"
    return "?"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--json", type=Path, default=SWEEP / "diag_fusion_loss.json")
    args = p.parse_args()
    members = {n: tuple(str(x) if i == 0 else x for i, x in enumerate(ev.member_source(n))) for n in VIEWS}
    rules = rule_keys()
    _, validation = tp.protocol_cases()
    if args.limit:
        validation = validation[: args.limit]
    jobs = [(c.exam_id, str(c.verified_path("seg")), str(c.verified_path("T1c")), members, rules) for c in validation]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(visit, jobs, chunksize=2))
    exams = [r["exam"] for r in results]
    patients = [c.patient_id for c in validation]
    order = sorted(set(patients))

    # self-check against the sweep (visit by visit)
    m = np.load(SWEEP / "sweep_matrices.npz")
    cfg = [str(c) for c in m["configs"]]
    col = {e: i for i, e in enumerate(str(x) for x in m["exams"])}
    checks = {}
    for ours, theirs in ((lambda r: r["rules"][key_name((*BASE, None, 1))], "v3+cor+sag:0.3:0.85:0"),
                         (lambda r: r["own"]["v3"], "v3:0.5:0.99:0"),
                         (lambda r: r["own"]["cor"], "cor:0.8:0.99:0"),
                         (lambda r: r["own"]["sag"], "sag:0.8:0.99:0")):
        i = cfg.index(theirs)
        dd = max(abs(ours(r)["dice"] - m["dice"][i, col[r["exam"]]]) for r in results)
        df = sum(ours(r)["fp"] != m["fp"][i, col[r["exam"]]] for r in results)
        dm = sum(sum(ours(r)["matched"]) != m["matched"][i, col[r["exam"]]] for r in results)
        checks[theirs] = {"max_dice_diff": float(dd), "visits_fp_differ": int(df), "visits_matched_differ": int(dm)}
    print("self-check vs sweep:", json.dumps(checks), flush=True)

    # A. lesion accounting
    diam = np.concatenate([r["diam"] for r in results])
    bins = np.array([size_bin(d) for d in diam])
    base_key = key_name((*BASE, None, 1))
    fused = np.concatenate([np.array(r["rules"][base_key]["matched"], bool) for r in results])
    own = {n: np.concatenate([np.array(r["own"][n]["matched"], bool) for r in results]) for n in VIEWS}
    plain = {n: np.concatenate([np.array(r["plain"][n]["matched"], bool) for r in results]) for n in VIEWS}
    peak = {n: np.concatenate([r["lesion_peak"].get(n, []) for r in results]) for n in (*VIEWS, "mean")}
    reason = np.concatenate([r["base_reason"] for r in results]) if len(diam) else np.array([])
    n_own = sum(own[n].astype(int) for n in VIEWS)
    n_plain = sum(plain[n].astype(int) for n in VIEWS)
    labels = [f"{lo}-{hi if hi < 1e8 else 'inf'}mm" for lo, hi in BINS]

    def by_size(mask):
        return {b: int((mask & (bins == b)).sum()) for b in labels}

    lost = ~fused
    accounting = {
        "lesions": int(len(diam)), "by_size_total": by_size(np.ones(len(diam), bool)),
        "fused_found": int(fused.sum()), "own_found": {n: int(own[n].sum()) for n in VIEWS},
        "union_own_found": int((n_own > 0).sum()), "union_plain_found": int((n_plain > 0).sum()),
        "v3_found_fused_lost": int((own["v3"] & lost).sum()),
        "v3_found_fused_lost_by_views": {str(k): int((own["v3"] & lost & (n_own == k)).sum()) for k in (1, 2, 3)},
        "v3_found_fused_lost_by_size": by_size(own["v3"] & lost),
        "fused_found_v3_missed": int((fused & ~own["v3"]).sum()),
        "lost_by_own_views": {str(k): int((lost & (n_own == k)).sum()) for k in (0, 1, 2, 3)},
        "lost_by_own_views_by_size": {str(k): by_size(lost & (n_own == k)) for k in (0, 1, 2, 3)},
        "lost_by_plain_views": {str(k): int((lost & (n_plain == k)).sum()) for k in (0, 1, 2, 3)},
        "lost_single_view_which": {n: int((lost & (n_own == 1) & own[n]).sum()) for n in VIEWS},
        "lost_reason": {k: int((lost & (reason == k)).sum()) for k in ("no_candidate", "peak_below_high",
                                                                        "matched_elsewhere")},
        "lost_reason_by_size": {k: by_size(lost & (reason == k)) for k in ("no_candidate", "peak_below_high",
                                                                            "matched_elsewhere")},
        # V3 is stored only from p 0.2 (missing = 0.1), coronal/sagittal from 0.01: use cor/sag for the peak spread
        "lost_none_view_cor_sag_peak_quantiles": (np.percentile(np.maximum(peak["cor"], peak["sag"])[lost & (n_plain == 0)],
                                                                [25, 50, 75, 90]).round(3).tolist()
                                                  if (lost & (n_plain == 0)).any() else None),
        "lost_none_view_any_peak_ge_0.3": int((lost & (n_plain == 0)
                                               & (np.max([peak[n] for n in VIEWS], axis=0) >= 0.3)).sum()),
        "lost_mean_peak_quantiles": np.percentile(peak["mean"][lost], [25, 50, 75, 90]).round(3).tolist() if lost.any() else None,
    }

    # B. seed rules
    names = [key_name(r) for r in rules]
    dice = np.array([[r["rules"][k]["dice"] for r in results] for k in names])
    fp = np.array([[r["rules"][k]["fp"] for r in results] for k in names], dtype=float)
    matched = np.array([[sum(r["rules"][k]["matched"]) for r in results] for k in names], dtype=float)
    n_truth = np.array([r["n_truth"] for r in results])
    dice_pp, fp_pp = tp.patient_matrix(dice, patients, order), tp.patient_matrix(fp, patients, order)
    sens = tp.sensitivity_macro(matched, n_truth, patients, order)
    rows = {}
    for i, (k, r) in enumerate(zip(names, rules)):
        found = np.concatenate([np.array(x["rules"][k]["matched"], bool) for x in results])
        rows[k] = {"dice": round(float(dice_pp[i].mean()), 4), "fp_per_scan": round(float(fp_pp[i].mean()), 2),
                   "sensitivity": round(float(sens[i]), 4), "found": int(found.sum()),
                   "recovered_vs_base": int((found & ~fused).sum()), "dropped_vs_base": int((~found & fused).sum()),
                   "recovered_by_size": by_size(found & ~fused)}
    mean_only = np.array([i for i, r in enumerate(rules) if r[2] is None])
    with_seed = np.arange(len(rules))
    seed_only_family = np.array([i for i, r in enumerate(rules) if r[2] is not None])
    cv = {}
    for tag, cands in (("mean_only", mean_only), ("with_view_seeds", with_seed), ("seed_rules_only", seed_only_family)):
        d, f, chosen = tp.cross_tune(dice_pp, fp_pp, cands, args.repeats, 2026)
        cv[tag] = {"dice": d, "fp": f, "chosen": chosen}
    cross = {tag: {"dice_mean": round(float(v["dice"].mean()), 4),
                   "dice_p05_p95": np.percentile(v["dice"], [5, 95]).round(4).tolist(),
                   "fp_mean": round(float(v["fp"].mean()), 2),
                   "most_chosen": [[names[i], c] for i, c in v["chosen"].most_common(3)]} for tag, v in cv.items()}
    for tag in ("with_view_seeds", "seed_rules_only"):
        delta = cv[tag]["dice"] - cv["mean_only"]["dice"]
        cross[tag]["vs_mean_only"] = {"mean": round(float(delta.mean()), 4),
                                      "p05_p95": np.percentile(delta, [5, 95]).round(4).tolist(),
                                      "repeats_better": int((delta > 0).sum()), "repeats_worse": int((delta < 0).sum())}

    report = {"visits": len(results), "patients": len(order), "self_check": checks, "accounting": accounting,
              "rules": rows, "cross_tuned": cross}
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    a = accounting
    print(f"\nlesions {a['lesions']}  fused found {a['fused_found']}  own: {a['own_found']}  "
          f"union(own) {a['union_own_found']}  union(plain 0.5) {a['union_plain_found']}")
    print(f"V3 found but fusion lost: {a['v3_found_fused_lost']}  by #views(own) {a['v3_found_fused_lost_by_views']}  "
          f"by size {a['v3_found_fused_lost_by_size']}  | fusion found, V3 missed: {a['fused_found_v3_missed']}")
    print(f"all lesions fusion misses, by #views finding them (own cfg): {a['lost_by_own_views']}  (plain 0.5): {a['lost_by_plain_views']}")
    for k, v in a["lost_by_own_views_by_size"].items():
        print(f"   {k} views: {v}")
    print(f"single-view lost, which view: {a['lost_single_view_which']}")
    print(f"why fusion drops them: {a['lost_reason']}")
    for k, v in a["lost_reason_by_size"].items():
        print(f"   {k}: {v}")
    print(f"lost lesions, peak mean quantiles 25/50/75/90: {a['lost_mean_peak_quantiles']}; "
          f"lost & no view at 0.5: max cor/sag peak {a['lost_none_view_cor_sag_peak_quantiles']}, "
          f"any view peak >= 0.3: {a['lost_none_view_any_peak_ge_0.3']}")
    print(f"\n{'rule':32s} {'Dice':>6s} {'FP':>5s} {'sens':>6s} {'found':>5s} {'+rec':>5s} {'-drop':>5s}")
    top = sorted(rows.items(), key=lambda kv: -kv[1]["dice"])[:12]
    base_row = rows[base_key]
    for k, r in [(base_key, base_row)] + [kv for kv in top if kv[0] != base_key]:
        print(f"{k:32s} {r['dice']:6.4f} {r['fp_per_scan']:5.2f} {r['sensitivity']:6.4f} {r['found']:5d} "
              f"{r['recovered_vs_base']:5d} {r['dropped_vs_base']:5d}")
    print("\ncross-tuned (2-fold x %d, seed 2026):" % args.repeats)
    for tag, v in cross.items():
        print(f"  {tag:16s} Dice {v['dice_mean']:.4f} {v['dice_p05_p95']} FP {v['fp_mean']:.2f}  chosen {v['most_chosen']}"
              + (f"  vs mean-only {v['vs_mean_only']}" if "vs_mean_only" in v else ""))


if __name__ == "__main__":
    main()

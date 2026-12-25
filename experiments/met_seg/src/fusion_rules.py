"""Fusion-rule comparison for two ensemble members (2026-12-02, user: arithmetic vs geometric mean vs logit mean).

Runs ensemble_views.py's sweep unchanged (same grid, scoring, patient cross-tuning, summary) with one difference:
the per-visit source file holds, besides each member alone,
    A+B      arithmetic mean of probabilities   (identical to ensemble_views; must reproduce sweep_v3_cor exactly)
    A+B_gm   geometric mean of probabilities    sqrt(pA * pB)         ("multiply them", n-th root keeps the scale)
    A+B_lg   mean of logits                     sigmoid((lA + lB)/2)  (= geometric mean of the odds)
Values a member did not store (p below its floor) count as floor/2, as in ensemble_views. For V3 the floor is 0.2, so
"V3 says no" is imputed as p = 0.1 (the true value is often far lower): this makes _gm/_lg LESS strict than a true
product, never more.

    python fusion_rules.py --members v3 cor [--name v3_cor_rules] [--workers 4]
then compare_sweep_sources.py on the sweep directory.
"""
import argparse
from itertools import combinations
from uuid import uuid4

import numpy as np

import ensemble_views as ev
from ensemble_views import tp


def to_logit(p):
    return np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, None))


def combine_rules(job):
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
    floor = tp.cutoff(tp.FLOOR_P)
    arrays = {}

    def put(tag, logit):
        logit = logit.astype(np.float32)
        keep = np.flatnonzero(logit >= floor)
        arrays[f"{tag}__pos"] = keep.astype(np.int32)
        arrays[f"{tag}__val"] = logit[keep]

    for r in range(1, len(names) + 1):
        for subset in combinations(names, r):
            stack = [probs[n] for n in subset]
            tag = "+".join(subset)
            put(tag, to_logit(np.mean(stack, axis=0)))  # exactly as ensemble_views.combine_visit
            if r > 1:
                logs = np.mean([np.log(np.clip(p, 1e-7, 1.0)) for p in stack], axis=0)
                put(tag + "_gm", to_logit(np.exp(logs)))
                put(tag + "_lg", np.mean([to_logit(p) for p in stack], axis=0))
    temp = destination / f".{exam}-{uuid4().hex[:8]}.npz"
    np.savez(temp, shape=np.array(shape), **arrays)
    temp.replace(destination / f"{exam}.npz")
    return exam


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--members", nargs="+", required=True)
    p.add_argument("--name")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repeats", type=int, default=50)
    args = p.parse_args()
    args.name = args.name or "_".join(m.partition(":")[0] for m in args.members) + "_rules"
    ev.combine_visit = combine_rules  # the sweep's only change; everything else is ensemble_views.sweep
    ev.sweep(args)


if __name__ == "__main__":
    main()

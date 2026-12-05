"""CPU second stage on the V3 tri-view fusion: learned candidate rejection + boundary rule (2026-12-03).

Reads sweep_v3_cor_sag_rules/candidates_v3tri.npz (diag_candidates_v3tri.py). Honest estimate by patient-level
cross-fitting, as the team cross-tuning: for each of R seeds the 45 validation patients are split 2-fold; on the tuning
half a classifier is fitted (inner 3-fold by patient gives out-of-fold scores), and the keep threshold and boundary
rule are chosen to maximise that half's patient-macro Dice; the frozen choice is applied to the other half. Every
patient is scored once per seed; reported Dice = mean over seeds of the patient-macro Dice.

Methods
  base_fixed   peak >= 0.85, abs0.3 (must give the recorded baseline, not cross-fitted)
  base_cv      peak threshold and boundary rule cross-tuned (thresholds only)
  clf_<model>  classifier score threshold and boundary rule cross-tuned (logistic, gbm)

    python cascade_cpu_v3tri.py [--seeds 20]
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from diag_fusion_loss import SWEEP

D = np.load(SWEEP / "candidates_v3tri.npz")
X, O, Y, V, T = D["X"], D["O"], D["touch"], D["visit"], D["T"]
PAT = D["patient"]
RULES = list(D["rules"])
FEATS = list(D["features"])
P_ALL, I_ALL = O[:, 0::2].astype(float), O[:, 1::2].astype(float)
NV = len(T)
VPAT = np.array([p for p in PAT])
PATIENTS = sorted(set(VPAT))


def patient_dice(keep, rule, visits):
    """keep: bool per candidate; rule: column index; visits: visit indices to score -> {patient: mean visit Dice}."""
    p = np.bincount(V, weights=P_ALL[:, rule] * keep, minlength=NV)
    i = np.bincount(V, weights=I_ALL[:, rule] * keep, minlength=NV)
    d = np.where(p + T == 0, 1.0, 2 * i / np.maximum(p + T, 1))
    out = {}
    for v in visits:
        out.setdefault(VPAT[v], []).append(d[v])
    return {k: float(np.mean(x)) for k, x in out.items()}


def macro(pd):
    return float(np.mean(list(pd.values())))


def tune(score, cand_mask, visits, grid):
    best = (-1, None, None)
    for r in range(len(RULES)):
        for t in grid:
            m = macro(patient_dice(cand_mask & (score >= t), r, visits))
            if m > best[0]:
                best = (m, t, r)
    return best


def model(kind):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                          l2_regularization=1.0)


def fit_predict(kind, train_c, test_c):
    m = model(kind)
    m.fit(X[train_c], Y[train_c])
    return m.predict_proba(X[test_c])[:, 1]


def oof_scores(kind, pats, rng):
    """Out-of-fold scores on the candidates of `pats` (inner 3-fold by patient)."""
    pats = np.array(sorted(pats))
    rng.shuffle(pats)
    folds = np.array_split(pats, 3)
    s = np.full(len(X), np.nan)
    for f in folds:
        te = np.isin(PAT[V], f)
        tr = np.isin(PAT[V], pats) & ~te
        s[te] = fit_predict(kind, tr, te)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    peak = X[:, FEATS.index("peak")]
    allv = np.arange(NV)
    res = {"base_fixed": macro(patient_dice(peak >= 0.85, RULES.index("abs0.3"), allv))}
    print("base_fixed", round(res["base_fixed"], 4), flush=True)
    peak_grid = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99])
    prob_grid = np.round(np.arange(0.05, 0.96, 0.025), 3)
    runs = {"base_cv": [], "clf_logistic": [], "clf_gbm": []}
    picks = {k: [] for k in runs}
    for seed in range(args.seeds):
        rng = np.random.default_rng(2026 + seed)
        pats = np.array(PATIENTS)
        rng.shuffle(pats)
        halves = [set(pats[: len(pats) // 2]), set(pats[len(pats) // 2:])]
        scored = {k: {} for k in runs}
        for a, b in ((0, 1), (1, 0)):
            va = np.array([v for v in allv if VPAT[v] in halves[a]])
            vb = np.array([v for v in allv if VPAT[v] in halves[b]])
            ca, cb = np.isin(V, va), np.isin(V, vb)
            _, t, r = tune(peak, ca, va, peak_grid)
            scored["base_cv"].update(patient_dice(cb & (peak >= t), r, vb))
            picks["base_cv"].append((float(t), RULES[r]))
            for kind in ("logistic", "gbm"):
                s_a = oof_scores(kind, halves[a], rng)
                _, t, r = tune(s_a, ca, va, prob_grid)
                s_b = np.zeros(len(X))
                s_b[cb] = fit_predict(kind, ca, cb)
                scored[f"clf_{kind}"].update(patient_dice(cb & (s_b >= t), r, vb))
                picks[f"clf_{kind}"].append((float(t), RULES[r]))
        for k in runs:
            runs[k].append(macro(scored[k]))
        print(seed, {k: round(v[-1], 4) for k, v in runs.items()}, flush=True)
    for k, v in runs.items():
        res[k] = {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4),
                  "picks_top": sorted({str(p): picks[k].count(p) for p in picks[k]}.items(), key=lambda x: -x[1])[:5]}
    gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                         l2_regularization=1.0)
    lr = model("logistic").fit(X, Y)
    coef = lr[-1].coef_[0]
    res["logistic_coef_full"] = dict(sorted(zip(FEATS, map(lambda c: round(float(c), 3), coef)),
                                            key=lambda x: -abs(x[1])))
    res["n_candidates"], res["n_touch"] = int(len(X)), int(Y.sum())
    (SWEEP / "cascade_cpu_v3tri.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

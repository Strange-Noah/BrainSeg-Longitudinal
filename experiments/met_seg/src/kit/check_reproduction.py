"""Check a Met-Seg reproduction against the reference per-visit table (reproduction kit, 2026-12-05).

Rebuilds the stage-1 tri-view fusion from the three member outputs exactly as the reported results did:
  member probabilities, each densified with p < floor -> floor/2 (axial V3 floor 0.2, coronal/sagittal 0.01);
  mean of the three; fused p < 0.2 -> 0.1; connected components (research.evaluate.STRUCTURE) of p >= 0.3 kept
  when their peak >= 0.85; no minimum size. Voxel Dice against label 3 on the native T1c grid (empty vs empty = 1),
  patient-macro over the visits present.

    # compare your member outputs with the reference table (from the private weights folder)
    python kit/check_reproduction.py --reference <drive>/reference/validation_fixed_config.csv
    # members from ensemble_views.py only (e.g. V3 run through ensemble_views --member v3ax)
    python kit/check_reproduction.py --v3 ensemble_v1/v3ax/visits:v3axens_tta4 --reference ...
    # (owner) write the reference table
    python kit/check_reproduction.py --write-reference OUT.csv

Over all 159 validation visits the patient-macro Dice is the fixed-configuration row of RESULTS.md (0.552).
GPU (bf16) reruns should match per visit to ~1e-4; CPU float32 reruns differ slightly (|dDice| ~ 1e-3).
"""
import argparse
import re
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]  # tools/met_seg
sys.path[:0] = [str(ROOT)]
import tune_postprocess as tp  # noqa: E402  (sets up the team-repo and data paths)
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

ENS = tp.RUNS / "ensemble_v1"
LOW, HIGH, FUSED_FLOOR = 0.3, 0.85, 0.2
DEFAULTS = {"v3": (tp.V3_DIR / "postprocess_v1" / "visits", "v3ens46_tta4", 0.2),
            "cor": (ENS / "cor" / "visits", "core8_tta4", 0.01),
            "sag": (ENS / "sag" / "visits", "sage6_tta4", 0.01)}


def dense(path, key, floor):
    with np.load(path) as d:
        shape = tuple(int(v) for v in d["shape"])
        p = np.full(int(np.prod(shape)), floor / 2, dtype=np.float32)
        p[d[f"{key}__pos"]] = 1.0 / (1.0 + np.exp(-d[f"{key}__val"].astype(np.float64)))
    p[p < floor] = floor / 2
    return p.reshape(shape)


def score(case, members):
    probs = [dense(folder / f"{case.exam_id}.npz", key, floor) for folder, key, floor in members.values()]
    fused = np.mean(probs, axis=0, dtype=np.float64).astype(np.float32)
    fused[fused < FUSED_FLOOR] = FUSED_FLOOR / 2
    labels, n = ndimage.label(fused >= LOW, structure=tp.STRUCTURE)
    keep = np.zeros(n + 1, dtype=bool)
    if n:
        keep[1:] = np.asarray(ndimage.maximum(fused, labels, np.arange(1, n + 1))) >= HIGH
    pred = keep[labels]
    truth = tp.target(np.asanyarray(nib.load(str(case.verified_path("seg"))).dataobj), "enhancing").astype(bool)
    if pred.shape != truth.shape:
        raise ValueError(f"{case.exam_id}: prediction grid {pred.shape} != label grid {truth.shape}")
    p, t, i = int(pred.sum()), int(truth.sum()), int(np.logical_and(pred, truth).sum())
    dice = 1.0 if p + t == 0 else 2 * i / (p + t)
    return {"exam_id": case.exam_id, "patient_id": case.patient_id, "dice": round(dice, 6), "pred_voxels": p,
            "true_voxels": t, "kept_components": int(keep.sum())}


def macro(rows):
    by = {}
    for r in rows:
        by.setdefault(r["patient_id"], []).append(float(r["dice"]))
    return float(np.mean([np.mean(v) for v in by.values()])), len(by)


def parse_member(text, floor):
    folder, sep, key = text.rpartition(":")
    if not sep or not folder or not key or "/" in key or "\\" in key or re.fullmatch(r"[A-Za-z]", folder):
        raise SystemExit(f"expected FOLDER:KEY (e.g. ensemble_v1/v3ax/visits:v3axens_tta4), got {text!r}")
    folder = Path(folder)
    folder = folder if folder.is_absolute() else tp.RUNS / folder
    if not folder.is_dir():
        raise SystemExit(f"member folder not found: {folder}")
    return folder, key, floor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v3", help="FOLDER:KEY of the axial member (default V3 postprocess_v1 logits)")
    ap.add_argument("--cor", help="FOLDER:KEY of the coronal member (default ensemble_v1/cor, core8_tta4)")
    ap.add_argument("--sag", help="FOLDER:KEY of the sagittal member (default ensemble_v1/sag, sage6_tta4)")
    ap.add_argument("--reference", type=Path, help="reference per-visit CSV to compare with")
    ap.add_argument("--write-reference", type=Path, help="write the per-visit table for all available visits")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    members = dict(DEFAULTS)
    for name, floor in (("v3", 0.2), ("cor", 0.01), ("sag", 0.01)):
        if getattr(a, name):
            members[name] = parse_member(getattr(a, name), floor)
    _, validation = tp.protocol_cases()
    cases = [c for c in validation if all((f / f"{c.exam_id}.npz").is_file() for f, _, _ in members.values())]
    print(f"{len(cases)} of {len(validation)} validation visits have all three member outputs", flush=True)
    if not cases:
        raise SystemExit("nothing to check: run the member inference first")
    with ThreadPoolExecutor(a.workers) as pool:
        rows = list(pool.map(lambda c: score(c, members), cases))
    m, n = macro(rows)
    print(f"patient-macro Dice over {len(rows)} visits / {n} patients: {m:.4f}")
    if a.write_reference:
        with a.write_reference.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.write_reference}")
    if a.reference:
        with a.reference.open(encoding="utf-8", newline="") as f:
            ref = {r["exam_id"]: r for r in csv.DictReader(f)}
        diffs = []
        for r in rows:
            q = ref[r["exam_id"]]
            d = abs(float(r["dice"]) - float(q["dice"]))
            diffs.append(d)
            print(f"  {r['exam_id']}: Dice {float(r['dice']):.4f} vs reference {float(q['dice']):.4f}  "
                  f"(pred voxels {r['pred_voxels']} vs {q['pred_voxels']})")
        sub = [ref[r["exam_id"]] for r in rows]
        print(f"reference patient-macro on the same visits: {macro(sub)[0]:.4f}; max |dDice| per visit {max(diffs):.4g}")
        verdict = "MATCH" if max(diffs) <= 1e-3 else ("CLOSE (expected for CPU float32)" if max(diffs) <= 0.02
                                                     else "DIFFERENT")
        print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()

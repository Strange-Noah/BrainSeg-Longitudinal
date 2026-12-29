"""Finish a retrain_view.py run whose training and validation predictions are complete but whose final summary
step failed (2026-12-02, coronal): after a resume, retrain_view.train_main() rebuilds TeamEvaluation for an epoch
validated by an earlier process without re-enqueuing its shards, so finish() raises "incomplete sharded validation
queue" although every part_XX.json receipt is on disk.

This script does exactly the tail of train_main() with the shards enqueued: run_team_shard() reuses each existing
receipt (and re-scores a missing one with the team evaluator), the part CSVs must equal the expected inputs, and
summary.json / comparison.csv are written in the same format. CPU only; no model is loaded; no hashed file is edited.

    python finish_view_run.py --view coronal --z 0.7 --epochs 8 --eval-epochs 4 8 --ea-repeat 1 --office-duty 1.0
(the same arguments as the training run, so the output directory and run_config are the same.)
"""
from concurrent.futures import ThreadPoolExecutor
import json
import sys

import retrain_view as rv


def main():
    view, _, explicit_output = rv.split_argv()
    args = rv.v4.parse()
    if not explicit_output:
        args.output = args.output.with_name(f"{args.output.name}_{view}")
    out = args.output.resolve()
    v2, _ = rv.v4.configure(args)
    _, validation = v2.protocol_cases()
    progress = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    if not (progress["epoch"] == v2.EPOCHS and progress["stage"] == "validation"
            and progress["completed_visits"] == progress["total_visits"]):
        raise SystemExit(f"run not at the end of its last validation: {progress}")
    cfg_sha = v2.sha256(out / "run_config.json")
    if (out / "summary.json").is_file():
        raise SystemExit("summary.json already exists")
    results = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for epoch in v2.EVAL_EPOCHS:
            check = v2.TeamEvaluation(executor, {"v2": out / f"epoch_{epoch:02d}"}, validation)
            for index in range(len(check.shards)):
                check.enqueue(index)
            report = check.finish()["v2"]
            v2.validate_report(report, validation)
            macro = report["patient_macro"]
            results.append({"epoch": epoch, "tta4": False, **{k: macro[k] for k in v2.METRICS},
                            "matched_lesions": sum(v["matched_lesions"] for v in report["visits"]),
                            "truth_lesions": sum(v["truth_lesions"] for v in report["visits"]),
                            "checkpoint_sha256": v2.sha256(out / f"epoch_{epoch:02d}" / "checkpoint.pth")})
    summary = {"status": "complete", "run_id": out.name, "config_sha256": cfg_sha, "results": results,
               "note": "plain validation only; TTA4 via ensemble_views.py infer; summary written by "
                       "finish_view_run.py after the resume bug in the final step"}
    v2.atomic_json(out / "summary.json", summary)
    v2.write_csv(out / "comparison.csv", results)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    sys.exit(main())

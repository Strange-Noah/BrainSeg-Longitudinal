"""Finish the V3 run's end-of-run bookkeeping after resumes (no training, no change to hashed code).

Why: retrain_v2_finetuned.main() keeps the validation queue of each epoch in memory. For epochs
validated by an earlier process (V3 was resumed twice, after epoch 2 and inside epoch 4), main() builds
an empty TeamEvaluation and finish() raises "incomplete sharded validation queue". V2 never resumed,
so it never hit this path. All checkpoints, predictions and evaluator shards are on disk.

This script does what the tail of main() would have done, with the trainer's own functions:
  1. rebuilds the run config from the current code and requires it to equal run_config.json
     (so the code that would finish the run is the code that trained it);
  2. for epochs 2/4/6 re-enqueues every shard (receipts on disk are read and re-validated, not
     recomputed) and writes team_validation_metrics.json;
  3. picks the best epoch by patient-macro Dice at threshold 0.5 and runs the trainer's TTA4
     validation on it (epoch_XX_tta4, resumable), or with --tta-export takes that entry from the
     identical computation already done by tune_postprocess (export_NAME, config vXeN_tta4:0.5:0.5:0);
  4. writes summary.json and comparison.csv in main()'s format, plus a "finalized_by" note.

Usage: python finalize_v3.py [--skip-tta | --tta-export NAME] [--load-workers 3]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]

import retrain_v3_combined as v3  # noqa: E402
import torch  # noqa: E402

v2 = v3.v2
OUT = v2.PROJECT / "outputs" / "met_seg" / "v3_combined_070mm"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-tta", action="store_true")
    parser.add_argument("--load-workers", type=int, default=3)
    parser.add_argument("--tta-export", metavar="NAME",
                        help="take the TTA4 entry from tune_postprocess export_NAME (config v3eN_tta4:0.5:0.5:0) "
                             "instead of re-running inference")
    args = parser.parse_args()

    gpu = next((i for i in range(torch.cuda.device_count()) if "RTX 4090" in torch.cuda.get_device_name(i)), None)
    if gpu is None:
        raise RuntimeError("RTX 4090 not visible")
    device = torch.device("cuda", gpu)
    cfg_path = OUT / "run_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    v3.install(cfg["initialization"]["anatomy_pretrained_file"], "original", "none", device)
    train, validation = v2.protocol_cases()
    v3.build_lookups(train, validation)

    total_steps = v2.EPOCHS * len(train) * v2.BATCHES_PER_VISIT
    warmup_steps = int(0.5 * len(train) * v2.BATCHES_PER_VISIT)
    model, _, _, _, source_sha, initial_sha = v2.create_model_and_opt(device, total_steps, warmup_steps)
    if v2.build_config(device, source_sha, initial_sha, train, validation) != cfg:
        raise ValueError("Current code/config differ from run_config.json; refusing to finalize")
    cfg_sha = v2.sha256(cfg_path)
    recovery = torch.load(OUT / "recovery.pth", map_location="cpu", weights_only=True)
    if recovery["config_sha256"] != cfg_sha or len(recovery["steps"]) != total_steps:
        raise ValueError(f"recovery.pth is not a finished run of this config ({len(recovery['steps'])}/{total_steps} steps)")
    print(f"config identical; training complete ({total_steps} steps)", flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = []
        for epoch in v2.EVAL_EPOCHS:
            epoch_dir = OUT / f"epoch_{epoch:02d}"
            check = v2.TeamEvaluation(executor, {"v2": epoch_dir}, validation)
            for index in range(len(check.shards)):
                check.enqueue(index)
            report = check.finish()["v2"]
            v2.validate_report(report, validation)
            macro = report["patient_macro"]
            results.append({
                "epoch": epoch, "tta4": False, **{k: macro[k] for k in v2.METRICS},
                "matched_lesions": sum(v["matched_lesions"] for v in report["visits"]),
                "truth_lesions": sum(v["truth_lesions"] for v in report["visits"]),
                "checkpoint_sha256": v2.sha256(epoch_dir / "checkpoint.pth"),
            })
            print(f"epoch {epoch}: patient-macro Dice {macro['dice']:.4f}, FP {macro['false_positives']:.2f}", flush=True)

        best = max(results, key=lambda r: r["dice"])
        tta_source = "evaluate_epoch_v2(use_tta=True) in this script"
        if args.tta_export:
            # Same computation as evaluate_epoch_v2(use_tta=True): tune_postprocess.infer_logits averages
            # the 4 flips exactly like predict_original_v2, and threshold 0.5 / no post-processing.
            folder = OUT / "postprocess_v1" / f"export_{args.tta_export}"
            info = json.loads((folder / "export_summary.json").read_text(encoding="utf-8"))
            want = f"v3e{best['epoch']}_tta4:0.5:0.5:0"
            if (info["config"] != want or info["prior_mask"] != "none"
                    or info["model_version"] != best["checkpoint_sha256"]):
                raise ValueError(f"{folder.name} is not {want} of the selected checkpoint (prior none)")
            tta_report = json.loads((folder / "evaluation_parts" / "part_00.json").read_text(encoding="utf-8"))
            v2.validate_report(tta_report, validation)
            tmacro = tta_report["patient_macro"]
            results.append({
                "epoch": best["epoch"], "tta4": True, **{k: tmacro[k] for k in v2.METRICS},
                "matched_lesions": sum(v["matched_lesions"] for v in tta_report["visits"]),
                "truth_lesions": sum(v["truth_lesions"] for v in tta_report["visits"]),
                "checkpoint_sha256": best["checkpoint_sha256"],
            })  # no extra keys: write_csv takes its columns from the first row
            tta_source = f"outputs/met_seg/{OUT.name}/postprocess_v1/{folder.name} (tune_postprocess export)"
            print(f"epoch {best['epoch']} TTA4 (from {folder.name}): patient-macro Dice {tmacro['dice']:.4f}, "
                  f"FP {tmacro['false_positives']:.2f}", flush=True)
        elif not args.skip_tta:
            best_epoch = best["epoch"]
            state = torch.load(OUT / f"epoch_{best_epoch:02d}" / "checkpoint.pth", map_location="cpu", weights_only=True)
            model.load_state_dict(state["state_dict"], strict=True)
            tta_check, _ = v2.evaluate_epoch_v2(model, validation, OUT, best_epoch, cfg, cfg_sha, executor, device,
                                                args.load_workers, use_tta=True, suffix="_tta4")
            tta_report = tta_check.finish()["v2"]
            v2.validate_report(tta_report, validation)
            tmacro = tta_report["patient_macro"]
            results.append({
                "epoch": best_epoch, "tta4": True, **{k: tmacro[k] for k in v2.METRICS},
                "matched_lesions": sum(v["matched_lesions"] for v in tta_report["visits"]),
                "truth_lesions": sum(v["truth_lesions"] for v in tta_report["visits"]),
                "checkpoint_sha256": best["checkpoint_sha256"],
            })
            print(f"epoch {best_epoch} TTA4: patient-macro Dice {tmacro['dice']:.4f}, FP {tmacro['false_positives']:.2f}",
                  flush=True)

    if args.skip_tta:
        print("TTA4 skipped; summary.json not written", flush=True)
        return
    summary = {"status": "complete", "run_id": OUT.name, "config_sha256": cfg_sha, "results": results,
               "finalized_by": "finalize_v3.py: end-of-run bookkeeping redone after resumes "
                               "(main() raised 'incomplete sharded validation queue'); training untouched",
               "tta4_source": tta_source}
    v2.atomic_json(OUT / "summary.json", summary)
    v2.write_csv(OUT / "comparison.csv", results)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
